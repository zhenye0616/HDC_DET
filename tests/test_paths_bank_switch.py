"""HDC_BANK selector resolution and the per-bank rule-path binding."""
import os

from hdc_det import paths


def test_default_bank_when_unset():
    assert paths.resolve_bank_path(None) == paths.DEFAULT_BANK_PATH
    assert paths.resolve_bank_path("") == paths.DEFAULT_BANK_PATH


def test_bare_name_resolves_into_banks_dir():
    assert paths.resolve_bank_path("tristram_v0") == os.path.join(
        paths.BANKS_DIR, "tristram_v0.npz")
    assert paths.resolve_bank_path("tristram_v0.npz") == os.path.join(
        paths.BANKS_DIR, "tristram_v0.npz")


def test_relative_path_is_root_relative():
    assert paths.resolve_bank_path(os.path.join("data", "bank_v1.npz")) == (
        os.path.abspath(os.path.join(paths.ROOT, "data", "bank_v1.npz")))


def test_absolute_path_used_as_is(tmp_path):
    p = str(tmp_path / "other.npz")
    assert paths.resolve_bank_path(p) == p


def test_default_bank_keeps_locked_video_rule():
    assert paths.video_rule_path_for_bank(paths.DEFAULT_BANK_PATH) == (
        os.path.join(paths.DATA_DIR, "video_rule.json"))


def test_switched_bank_uses_sibling_rule(tmp_path):
    bank = tmp_path / "tristram_v0.npz"
    assert paths.video_rule_path_for_bank(str(bank)) == (
        str(tmp_path / "tristram_v0.rule.json"))


def test_default_bank_stays_protected_when_switched(tmp_path, monkeypatch):
    from hdc_det import output_safety
    monkeypatch.setattr(paths, "BANK_PATH", str(tmp_path / "tristram_v0.npz"))
    protected = output_safety.known_immutable_artifacts()
    resolved = {str(p) for p in protected}
    assert str(
        output_safety._resolved(paths.DEFAULT_BANK_PATH)) in resolved
    assert str(
        output_safety._resolved(paths.BANK_PATH)) in resolved
