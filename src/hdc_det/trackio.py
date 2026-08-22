"""Shared temporal output helpers.

Pure serializer code lives here so CLI and server video jobs emit identical
rows without importing server globals.
"""


def serialize_frame(record):
    """Leaned per-frame row: {index, segments:[seg]} (0 or 1 segment).

    `record` is a pipeline.segment_and_match row. When a mask matched the
    bank, the frame carries one segment {bbox, score, verdict, pose,
    memory_index?, polygon, match_polygon, match_source, part_points?}; a
    no-mask/blown/empty frame carries an empty segment list, so
    "no detection" stays distinguishable from a dropped frame.
    """
    seg = None
    if record.get("verdict") and record.get("bbox") is not None:
        seg = {
            "bbox": [int(v) for v in record["bbox"]],
            "score": record["score"],
            "verdict": record["verdict"],
            "pose": record["pose"],
            "polygon": record.get("polygon", []),
            "match_polygon": record.get(
                "match_polygon", record.get("polygon", [])
            ),
            "match_source": record.get(
                "match_source",
                "otsu_refined" if record.get("refined") else "sam_mask",
            ),
        }
        if record.get("memory_index") is not None:
            seg["memory_index"] = int(record["memory_index"])
        # Demo-only projected annotation. It is serialized after the verdict
        # and never becomes an identity or temporal-decision input. Explicit
        # abstention statuses are retained so the UI can explain an absence.
        if record.get("part_points") is not None:
            seg["part_points"] = record["part_points"]
    return {
        "index": int(record["index"]),
        "segments": [seg] if seg is not None else [],
    }
