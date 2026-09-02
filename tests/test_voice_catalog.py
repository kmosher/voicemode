"""Tests for the voice registry catalog (voice_mode.voice_catalog).

Every test builds its own registry under tmp_path and points
VOICEMODE_VOICES_DIR at it, so nothing here can touch the real
~/.voicemode/voices — where a stray write would silently change which voices
Claude sessions land on.
"""
import json
import os

import pytest

from voice_mode import voice_catalog as vc


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A registry directory plus a helper to add voices to it."""
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path))

    def add(voice_id, ref_text="hello", no_hash=None, meta=None):
        d = tmp_path / voice_id
        d.mkdir()
        (d / "ref.wav").write_bytes(b"RIFF fake")
        (d / "ref.txt").write_text(ref_text)
        if no_hash is not None:
            (d / "no_hash").write_text(no_hash)
        if meta is not None:
            (d / "meta.json").write_text(json.dumps(meta))
        return d

    return tmp_path, add


def _by_id(voices):
    return {v["id"]: v for v in voices}


@pytest.mark.parametrize("voice_id,region", [
    ("adb_telugu_s01", "South Asia"),
    ("adb_bangla_s02", "South Asia"),
    ("vctk_indian_f", "South Asia"),
    ("l2_hi_m1", "South Asia"),
    ("cv25_filipino_f1", "Southeast Asia"),
    ("cv25_singapore_m1", "Southeast Asia"),
    ("l2_vi_f1", "Southeast Asia"),
    # East Asian ids must not be swept up by the Southeast Asian rules.
    ("cv25_hongkong_m1", "East Asia"),
    ("l2_zh_f1", "East Asia"),
    ("l2_ko_m1", "East Asia"),
    ("ed_welsh_f", "British Isles"),
    ("cv25_newzealand_f1", "Oceania"),
    ("vctk_za_m", "Africa"),
    ("adb_amer_s01", "Americas"),
    ("welles", "Unclassified"),
])
def test_region_inference(registry, voice_id, region):
    _, add = registry
    add(voice_id)
    assert _by_id(vc.list_voices())[voice_id]["region"] == region


@pytest.mark.parametrize("voice_id,gender", [
    ("ed_welsh_f", "female"),
    ("ed_welsh_m", "male"),
    ("l2_zh_f2", "female"),
    ("cv_england_u1", "unknown"),
    # adb_* number speakers without encoding gender; guessing would be worse
    # than admitting we don't know.
    ("adb_telugu_s01", "unknown"),
])
def test_gender_inference(registry, voice_id, gender):
    _, add = registry
    add(voice_id)
    assert _by_id(vc.list_voices())[voice_id]["gender"] == gender


def test_incomplete_voice_dirs_are_skipped(registry, tmp_path):
    _, add = registry
    add("good")
    (tmp_path / "no_wav").mkdir()
    (tmp_path / "no_wav" / "ref.txt").write_text("hi")
    add("empty_text", ref_text="   ")
    (tmp_path / "loose_file.txt").write_text("not a voice")

    # The audio server admits a voice only with a ref.wav and non-empty
    # ref.txt; offering anything else would mean previewing a voice that
    # cannot actually be synthesized.
    assert [v["id"] for v in vc.list_voices()] == ["good"]


def test_no_hash_marks_a_voice_out_of_pool_and_keeps_its_reason(registry):
    _, add = registry
    add("dropped", no_hash="2026-09-02: scratchy clone\n")
    voice = _by_id(vc.list_voices())["dropped"]
    assert voice["in_pool"] is False
    assert "scratchy clone" in voice["excluded_reason"]


def test_set_pool_membership_round_trip(registry, tmp_path):
    _, add = registry
    add("v1")
    marker = tmp_path / "v1" / "no_hash"

    vc.set_pool_membership("v1", False, "because reasons")
    assert marker.read_text().strip() == "because reasons"
    assert _by_id(vc.list_voices())["v1"]["in_pool"] is False

    vc.set_pool_membership("v1", True)
    assert not marker.exists()
    assert _by_id(vc.list_voices())["v1"]["in_pool"] is True


def test_readding_a_voice_already_in_pool_is_not_an_error(registry):
    _, add = registry
    add("v1")
    vc.set_pool_membership("v1", True)  # no marker to remove
    assert _by_id(vc.list_voices())["v1"]["in_pool"] is True


def test_meta_overrides_inference_and_is_flagged_as_human_set(registry):
    _, add = registry
    add("adb_telugu_s01", meta={"region": "Americas", "gender": "female"})
    voice = _by_id(vc.list_voices())["adb_telugu_s01"]
    assert voice["region"] == "Americas"
    assert voice["gender"] == "female"
    assert voice["region_inferred"] is False
    assert voice["gender_inferred"] is False


def test_clearing_a_label_restores_inference(registry):
    _, add = registry
    add("ed_welsh_f", meta={"gender": "male"})
    assert _by_id(vc.list_voices())["ed_welsh_f"]["gender"] == "male"

    vc.set_labels("ed_welsh_f", gender=None)
    voice = _by_id(vc.list_voices())["ed_welsh_f"]
    assert voice["gender"] == "female"
    assert voice["gender_inferred"] is True


def test_set_labels_rejects_bad_values(registry):
    _, add = registry
    add("v1")
    with pytest.raises(ValueError):
        vc.set_labels("v1", gender="masculine")
    with pytest.raises(ValueError):
        vc.set_labels("v1", rating=9)
    with pytest.raises(ValueError):
        vc.set_labels("v1", colour="blue")
    # A rejected write must leave nothing behind.
    assert not os.path.exists(os.path.join(vc.voices_dir(), "v1", "meta.json"))


def test_unknown_voice_raises_keyerror(registry):
    _, _add = registry
    with pytest.raises(KeyError):
        vc.set_pool_membership("nope", False)
    with pytest.raises(KeyError):
        vc.set_labels("nope", rating=3)


def test_unreadable_meta_does_not_hide_the_voice(registry, tmp_path):
    _, add = registry
    add("v1")
    (tmp_path / "v1" / "meta.json").write_text("{ this is not json")
    voice = _by_id(vc.list_voices())["v1"]
    assert voice["region"] == "Unclassified"
    assert voice["rating"] is None


def test_missing_registry_dir_is_empty_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path / "absent"))
    assert vc.list_voices() == []


def test_regions_sorts_unclassified_last(registry):
    _, add = registry
    add("welles")
    add("ed_welsh_f")
    add("adb_telugu_s01")
    assert vc.regions() == ["British Isles", "South Asia", "Unclassified"]
