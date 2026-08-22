import csv
import json

import numpy as np
import pytest
from PIL import Image

from eval_bank import (
    EvaluationError,
    evaluate_bank,
    load_bank_manifest,
    load_label_overrides,
    sha256_file,
    write_query_csv,
)
from hdc_det.hdc import Bank, normalize_mask


def _shape(kind):
    mask = np.zeros((28, 32), dtype=bool)
    if kind == "target":
        # Wide delta-like planform.
        for y in range(6, 22):
            half_width = y - 5
            mask[y, 16 - half_width : 17 + half_width] = True
        mask[6:24, 15:18] = True
    elif kind == "confuser":
        # Tall narrow body with a short cross-bar.
        mask[3:26, 13:19] = True
        mask[12:16, 6:26] = True
    else:
        raise AssertionError(kind)
    return mask


def _write_corpus(tmp_path, specs):
    corpus = tmp_path / "corpus"
    (corpus / "masks").mkdir(parents=True)
    rows = []
    for index, spec in enumerate(specs):
        clip_id, label, group, kind, suspect = spec
        relative = f"masks/{clip_id}_{index}.png"
        Image.fromarray(_shape(kind)).save(corpus / relative)
        rows.append(
            {
                "mask_path": relative,
                "clip_id": clip_id,
                "label": label,
                "domain": "synthetic",
                "group": group,
                "suspect": int(suspect),
                "row": index,
                "frame": index,
            }
        )
    manifest = corpus / "manifest.csv"
    with open(manifest, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return corpus, manifest


def _bank(*, groups=("",), families=("render",), kinds=("target",)):
    features = np.stack([normalize_mask(_shape(kind)) for kind in kinds])
    poses = np.zeros((len(kinds), 3), dtype=np.float32)
    sources = [f"{family}:fixture" for family in families]
    metadata = {
        "memory_id": np.asarray([f"mem-{i}" for i in range(len(kinds))]),
        "family": np.asarray(families),
        "source_group": np.asarray(groups),
    }
    return Bank(
        features,
        poses,
        encoder=None,
        sources=sources,
        representation="exact_cosine",
        metadata=metadata,
    )


def _save_bank(bank, tmp_path, name="bank.npz"):
    path = tmp_path / name
    bank.save(path)
    return path


def test_exact_eval_reports_auc_cosine_winner_and_quality(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive-source", "target", False),
            ("negative", "confuser", "negative-source", "confuser", False),
        ],
    )
    bank = _bank()

    report = evaluate_bank(bank, manifest, corpus_root=corpus)

    assert report["config"]["representation"] == "exact_cosine"
    assert report["auc"] == pytest.approx(1.0)
    assert report["counts"]["primary_label_counts"] == {
        "pos": 1,
        "confuser": 1,
    }
    positive = next(q for q in report["queries"] if q["label"] == "pos")
    assert positive["score"] == pytest.approx(1.0)
    assert positive["raw_cosine"] == pytest.approx(1.0)
    assert positive["winner_index"] == 0
    assert positive["winner_memory_id"] == "mem-0"
    assert positive["winner_family"] == "render"
    assert positive["quality"]["qualified"] is True
    assert "positive-source" in report["per_source_group"]
    assert report["macro"]["source_group"]["unit_count"] == 2
    assert report["negative_slice_metrics"] == {}
    assert report["artifacts"]["corpus_masks_sha256"]


def test_negative_metadata_is_propagated_and_reported_as_slices(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive-source", "target", False),
            ("bird", "confuser", "bird-source", "confuser", False),
            ("artifact", "confuser", "artifact-source", "confuser", False),
        ],
    )
    with open(manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metadata = [
        {},
        {
            "source_id": "pexels-6248337",
            "collection_group": "pexels-birds",
            "split": "test",
            "negative_kind": "object_confuser",
            "object_class": "bird",
            "junk_type": "",
            "review_status": "accepted",
        },
        {
            "source_id": "legacy-mi8-hunt",
            "collection_group": "legacy-stress",
            "split": "test",
            "negative_kind": "segmentation_junk",
            "object_class": "",
            "junk_type": "tracking_drift",
            "review_status": "accepted",
        },
    ]
    for row, extra in zip(rows, metadata):
        row.update(extra)
    fieldnames = list(rows[0]) + [
        field for field in metadata[1] if field not in rows[0]
    ]
    with open(manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    report = evaluate_bank(_bank(), manifest, corpus_root=corpus)

    bird = next(q for q in report["queries"] if q["clip_id"] == "bird")
    assert {
        field: bird[field]
        for field in (
            "source_id",
            "collection_group",
            "split",
            "negative_kind",
            "object_class",
            "junk_type",
            "review_status",
        )
    } == {
        "source_id": "pexels-6248337",
        "collection_group": "pexels-birds",
        "split": "test",
        "negative_kind": "object_confuser",
        "object_class": "bird",
        "junk_type": None,
        "review_status": "accepted",
    }

    slices = report["negative_slice_metrics"]
    assert set(slices) == {"negative_kind", "object_class", "junk_type"}
    assert set(slices["negative_kind"]) == {
        "object_confuser",
        "segmentation_junk",
    }
    assert set(slices["object_class"]) == {"bird"}
    assert set(slices["junk_type"]) == {"tracking_drift"}
    assert slices["object_class"]["bird"]["label_counts"] == {
        "pos": 0,
        "confuser": 1,
    }

    output = tmp_path / "queries-with-negative-metadata.csv"
    write_query_csv(report["queries"], output)
    with open(output, newline="", encoding="utf-8") as handle:
        csv_rows = {row["clip_id"]: row for row in csv.DictReader(handle)}
    assert csv_rows["bird"]["source_id"] == "pexels-6248337"
    assert csv_rows["bird"]["negative_kind"] == "object_confuser"
    assert csv_rows["bird"]["object_class"] == "bird"
    assert csv_rows["bird"]["junk_type"] == ""


def test_overlap_fails_closed_or_is_excluded_per_query(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "shared", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=("shared", ""),
        families=("real", "render"),
        kinds=("target", "confuser"),
    )

    with pytest.raises(EvaluationError, match="source_group overlap"):
        evaluate_bank(bank, manifest, corpus_root=corpus)

    report = evaluate_bank(
        bank, manifest, corpus_root=corpus, exclude_overlap=True
    )
    positive = next(q for q in report["queries"] if q["label"] == "pos")
    assert report["leakage"]["overlapping_source_groups"] == ["shared"]
    assert report["leakage"]["policy"] == "exclude_per_query"
    assert positive["overlap_memory_count"] == 1
    assert positive["overlap_excluded"] is True
    assert positive["winner_index"] == 1


def test_overlap_comparison_is_casefolded_for_fail_and_per_query_exclusion(
    tmp_path,
):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "event_a", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=(" Event_A ", ""),
        families=("real", "render"),
        kinds=("target", "confuser"),
    )

    with pytest.raises(EvaluationError, match="event_a"):
        evaluate_bank(bank, manifest, corpus_root=corpus)

    report = evaluate_bank(
        bank, manifest, corpus_root=corpus, exclude_overlap=True
    )
    positive = next(query for query in report["queries"] if query["label"] == "pos")
    assert report["leakage"]["overlapping_source_groups"] == ["event_a"]
    assert report["leakage"]["primary_evaluation_source_group_labels"] == [
        "event_a", "negative",
    ]
    assert "Event_A" in report["leakage"]["active_bank_source_group_labels"]
    assert positive["source_group"] == "event_a"
    assert positive["overlap_memory_count"] == 1
    assert positive["overlap_excluded"] is True
    assert positive["winner_index"] == 1


def test_family_filter_can_remove_leaking_family(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "shared", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=("shared", ""),
        families=("real", "render"),
        kinds=("target", "confuser"),
    )

    report = evaluate_bank(
        bank, manifest, corpus_root=corpus, include_families=["render"]
    )

    assert report["bank"]["active_memory_count"] == 1
    assert report["bank"]["active_family_counts"] == {"render": 1}
    assert {q["winner_index"] for q in report["queries"]} == {1}


def test_drawing_memory_requires_source_group_provenance(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive-source", "target", False),
            ("negative", "confuser", "negative-source", "confuser", False),
        ],
    )
    bank = _bank(groups=("",), families=("drawing",), kinds=("target",))

    with pytest.raises(EvaluationError, match="real/drawing.*source_group"):
        evaluate_bank(bank, manifest, corpus_root=corpus)


def test_missing_class_requires_explicit_positive_only(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [("positive", "pos", "positive-source", "target", False)],
    )
    bank = _bank()

    with pytest.raises(EvaluationError, match="no confusers"):
        evaluate_bank(bank, manifest, corpus_root=corpus)

    report = evaluate_bank(
        bank, manifest, corpus_root=corpus, positive_only=True
    )
    assert report["auc"] is None
    assert report["metrics"]["threshold_metrics"]["loose"][
        "false_positive_rate"
    ] is None
    assert any("positive-only" in warning for warning in report["warnings"])


def test_label_overrides_and_suspect_rows_are_auditable(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "p", "target", False),
            ("negative", "pos", "n", "confuser", False),
            ("suspect", "pos", "s", "target", True),
        ],
    )
    override_path = tmp_path / "overrides.csv"
    override_path.write_text(
        "clip_id,label,reason\nnegative,confuser,wrong airframe\n",
        encoding="utf-8",
    )

    report = evaluate_bank(
        _bank(),
        manifest,
        corpus_root=corpus,
        label_overrides_path=override_path,
    )

    assert report["counts"]["primary_queries"] == 2
    assert report["counts"]["suspect_excluded_from_primary"] == 1
    negative = next(q for q in report["queries"] if q["clip_id"] == "negative")
    suspect = next(q for q in report["queries"] if q["clip_id"] == "suspect")
    assert negative["original_label"] == "pos"
    assert negative["label"] == "confuser"
    assert negative["label_override_reason"] == "wrong airframe"
    assert suspect["primary"] is False
    assert suspect["primary_exclusion_reasons"] == ["suspect"]


def test_sidecar_alias_group_participates_in_leakage_check(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "alias-group", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank()
    bank_path = _save_bank(bank, tmp_path)
    sidecar = tmp_path / "bank.manifest.csv"
    with open(sidecar, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "index",
                "memory_id",
                "family",
                "source_group",
                "bank_sha256",
                "aliases_json",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "index": 0,
                "memory_id": "mem-0",
                "family": "render",
                "source_group": "",
                "bank_sha256": sha256_file(bank_path),
                "aliases_json": json.dumps(
                    [{"source_group": "Alias-Group", "memory_id": "alias"}]
                ),
            }
        )

    with pytest.raises(EvaluationError, match="alias-group"):
        evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_path=bank_path,
            bank_manifest_path=sidecar,
        )


def test_embedded_alias_source_groups_participate_in_leakage_check(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "alias-group", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank()
    bank.metadata["alias_source_groups"] = np.asarray(
        [json.dumps(["ALIAS-GROUP"])]
    )

    with pytest.raises(EvaluationError, match="alias-group"):
        evaluate_bank(bank, manifest, corpus_root=corpus)


def test_malformed_alias_provenance_fails_closed(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank()
    bank.metadata["aliases_json"] = np.asarray(["not-json"])

    with pytest.raises(EvaluationError, match="invalid aliases_json"):
        evaluate_bank(bank, manifest, corpus_root=corpus)


def test_primary_query_without_source_group_fails_closed(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )

    with pytest.raises(EvaluationError, match="missing source_group"):
        evaluate_bank(_bank(), manifest, corpus_root=corpus)


def test_unscored_primary_is_rejection_in_threshold_denominator(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    Image.fromarray(np.zeros((28, 32), dtype=np.uint8)).save(
        corpus / "masks" / "positive_0.png"
    )

    report = evaluate_bank(_bank(), manifest, corpus_root=corpus)
    loose = report["metrics"]["threshold_metrics"]["loose"]

    assert report["counts"]["primary_unscored_queries"] == 1
    assert report["auc"] is None
    assert report["metrics"]["auc_status"] == "unavailable_unscored_queries"
    assert loose["fn"] == 1
    assert loose["recall"] == 0.0
    assert any("threshold metrics count them" in w for w in report["warnings"])


def test_same_length_sidecar_with_wrong_bank_hash_is_rejected(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=("", ""),
        families=("render", "render"),
        kinds=("target", "confuser"),
    )
    bank_path = _save_bank(bank, tmp_path)
    sidecar = tmp_path / "wrong-hash.csv"
    with open(sidecar, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("index", "memory_id", "bank_sha256")
        )
        writer.writeheader()
        writer.writerows(
            [
                {"index": 0, "memory_id": "mem-0", "bank_sha256": "0" * 64},
                {"index": 1, "memory_id": "mem-1", "bank_sha256": "0" * 64},
            ]
        )

    with pytest.raises(EvaluationError, match="does not match the bank artifact"):
        evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_path=bank_path,
            bank_manifest_path=sidecar,
        )


def test_sidecar_reordered_memory_ids_are_rejected_even_with_right_hash(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=("", ""),
        families=("render", "render"),
        kinds=("target", "confuser"),
    )
    bank_path = _save_bank(bank, tmp_path)
    digest = sha256_file(bank_path)
    sidecar = tmp_path / "reordered.csv"
    with open(sidecar, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("index", "memory_id", "bank_sha256")
        )
        writer.writeheader()
        writer.writerows(
            [
                {"index": 0, "memory_id": "mem-1", "bank_sha256": digest},
                {"index": 1, "memory_id": "mem-0", "bank_sha256": digest},
            ]
        )

    with pytest.raises(EvaluationError, match="memory_id mismatch at index 0"):
        evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_path=bank_path,
            bank_manifest_path=sidecar,
        )


@pytest.mark.parametrize(
    "hashes,match",
    [
        (["", ""], "bank manifest is unbound"),
        (["a" * 64, ""], "missing bank_sha256"),
        (["a" * 64, "b" * 64], "inconsistent bank_sha256"),
    ],
)
def test_missing_partial_or_inconsistent_sidecar_hashes_fail_closed(
    tmp_path, hashes, match
):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank(
        groups=("", ""),
        families=("render", "render"),
        kinds=("target", "confuser"),
    )
    bank_path = _save_bank(bank, tmp_path)
    sidecar = tmp_path / "invalid-binding.csv"
    with open(sidecar, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("index", "memory_id", "bank_sha256")
        )
        writer.writeheader()
        for index, digest in enumerate(hashes):
            writer.writerow(
                {
                    "index": index,
                    "memory_id": f"mem-{index}",
                    "bank_sha256": digest,
                }
            )

    with pytest.raises(EvaluationError, match=match):
        evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_path=bank_path,
            bank_manifest_path=sidecar,
        )


def test_explicit_legacy_sidecar_escape_hatch_still_checks_memory_ids(tmp_path):
    corpus, manifest = _write_corpus(
        tmp_path,
        [
            ("positive", "pos", "positive", "target", False),
            ("negative", "confuser", "negative", "confuser", False),
        ],
    )
    bank = _bank()
    sidecar = tmp_path / "legacy.csv"
    sidecar.write_text("index,memory_id\n0,mem-0\n", encoding="utf-8")

    report = evaluate_bank(
        bank,
        manifest,
        corpus_root=corpus,
        bank_manifest_path=sidecar,
        allow_unbound_bank_manifest=True,
    )
    assert any("legacy bank manifest" in warning for warning in report["warnings"])

    sidecar.write_text("index,memory_id\n0,wrong\n", encoding="utf-8")
    with pytest.raises(EvaluationError, match="memory_id mismatch"):
        evaluate_bank(
            bank,
            manifest,
            corpus_root=corpus,
            bank_manifest_path=sidecar,
            allow_unbound_bank_manifest=True,
        )


def test_override_and_sidecar_validation_and_query_csv(tmp_path):
    bad_overrides = tmp_path / "bad.csv"
    bad_overrides.write_text(
        "clip_id,label\na,pos\na,confuser\n", encoding="utf-8"
    )
    with pytest.raises(EvaluationError, match="conflicting"):
        load_label_overrides(bad_overrides)

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps([{"index": 1}]), encoding="utf-8")
    with pytest.raises(EvaluationError, match="coverage mismatch"):
        load_bank_manifest(incomplete, expected_count=2)

    output = tmp_path / "queries.csv"
    write_query_csv(
        [
            {
                "mask_path": "x.png",
                "quality": {
                    "qualified": False,
                    "qualification_reasons": ["empty"],
                    "border_touches": {},
                },
            }
        ],
        output,
    )
    with open(output, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["mask_path"] == "x.png"
    assert rows[0]["quality_qualified"] == "False"
