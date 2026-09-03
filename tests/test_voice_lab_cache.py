"""Tests for the voice lab's rendered-sample cache (voice_mode.voice_lab).

The cache is what makes auditioning comparative rather than serial, so the
property that matters most is that a hit can never return audio of a different
sentence or a different model than the caller asked for.
"""
import os

import pytest

from voice_mode import voice_lab as vl


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(vl, "_CACHE_ROOT", str(tmp_path))
    return tmp_path


def test_key_changes_with_text_and_model(cache):
    a = vl._cache_key("hello", "model-1")
    assert a == vl._cache_key("hello", "model-1")          # stable
    assert a != vl._cache_key("hello there", "model-1")    # text matters
    assert a != vl._cache_key("hello", "model-2")          # model matters


def test_key_is_not_confusable_across_the_field_boundary(cache):
    # The key joins model and text with a NUL; without a separator these two
    # would collide and one would serve the other's audio.
    assert vl._cache_key("b", "a") != vl._cache_key("", "ab")


def test_path_lands_under_the_key_directory(cache):
    path = vl._cache_path("hello", "m", "ed_irish_m")
    assert path.startswith(str(cache))
    assert os.path.basename(path) == "ed_irish_m.wav"
    assert os.path.basename(os.path.dirname(path)) == vl._cache_key("hello", "m")


def test_voice_ids_cannot_escape_the_cache_directory(cache):
    # Voice ids come from directory names, but a path separator in one must not
    # be able to steer a write outside the cache root.
    path = vl._cache_path("hello", "m", "../../etc/passwd")
    assert os.path.commonpath([str(cache), os.path.abspath(path)]) == str(cache)


def test_store_then_read_back(cache):
    path = vl._cache_path("hello", "m", "v1")
    vl._store(path, b"RIFF....")
    with open(path, "rb") as f:
        assert f.read() == b"RIFF...."


def test_store_leaves_no_temp_file_behind(cache):
    path = vl._cache_path("hello", "m", "v1")
    vl._store(path, b"audio")
    entries = os.listdir(os.path.dirname(path))
    assert entries == ["v1.wav"]


def test_store_replaces_an_existing_render(cache):
    path = vl._cache_path("hello", "m", "v1")
    vl._store(path, b"old")
    vl._store(path, b"new")
    with open(path, "rb") as f:
        assert f.read() == b"new"


def test_cached_voices_lists_only_this_texts_renders(cache):
    vl._store(vl._cache_path("one", "m", "a"), b"x")
    vl._store(vl._cache_path("one", "m", "b"), b"x")
    vl._store(vl._cache_path("two", "m", "c"), b"x")

    assert vl._cached_voices("one", "m") == {"a", "b"}
    assert vl._cached_voices("two", "m") == {"c"}
    # Editing the sample text must not inherit the previous text's renders.
    assert vl._cached_voices("three", "m") == set()


def test_cached_voices_on_a_missing_cache_is_empty_not_an_error(cache):
    # /cache is a separate volume; an unmounted one should cost speed only.
    assert vl._cached_voices("anything", "m") == set()


def test_cached_voices_ignores_non_wav_files(cache):
    path = vl._cache_path("one", "m", "a")
    vl._store(path, b"x")
    d = os.path.dirname(path)
    open(os.path.join(d, "notes.txt"), "w").close()
    open(os.path.join(d, "b.wav.tmp"), "w").close()
    assert vl._cached_voices("one", "m") == {"a"}


def test_engine_is_part_of_the_cache_key(cache):
    # The lab exists to compare engines; a hit from one must never answer for
    # the other.
    assert vl._cache_key("hi", "m", "f5") != vl._cache_key("hi", "m", "voxcpm2")
    vl._store(vl._cache_path("hi", "m", "v1", "f5"), b"f5")
    assert vl._cached_voices("hi", "m", "f5") == {"v1"}
    assert vl._cached_voices("hi", "m", "voxcpm2") == set()


def test_f5_payload_passes_the_bare_registry_id(cache):
    p = vl._engine_payload("f5", "ed_irish_m", "hello")
    assert p["voice"] == "ed_irish_m"
    assert "clone_ref" not in p


def test_voxcpm2_payload_carries_the_reference_explicitly(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path))
    d = tmp_path / "ed_irish_m"
    d.mkdir()
    (d / "ref.wav").write_bytes(b"RIFF")
    (d / "ref.txt").write_text("the reference transcript\n")

    p = vl._engine_payload("voxcpm2", "ed_irish_m", "hello")
    # Without an explicit clone_ref, voice=voxcpm2 renders the model's default
    # speaker instead of this clone — the registry lookup is on the F5 path.
    assert p["voice"] == "voxcpm2"
    assert p["clone_ref"] == str(d / "ref.wav")
    assert p["clone_ref_text"] == "the reference transcript"


def test_voxcpm2_payload_omits_ref_text_when_unreadable(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path))
    d = tmp_path / "v1"
    d.mkdir()
    (d / "ref.wav").write_bytes(b"RIFF")
    # Audio-only conditioning is lower fidelity but still renders; sending an
    # empty transcript would be worse than sending none.
    p = vl._engine_payload("voxcpm2", "v1", "hello")
    assert "clone_ref_text" not in p


def test_sidecar_engine_uses_its_own_url_and_model(cache, monkeypatch):
    monkeypatch.setattr(vl, "_tts_base_url", lambda: "http://speechswift/v1")
    assert vl._engine_url("f5") == "http://speechswift/v1"
    assert vl._engine_url("fish-s2-pro") == vl._ENGINES["fish-s2-pro"]["url"]
    # An unknown engine must not silently fall through to a sidecar's URL.
    assert vl._engine_url("nope") == "http://speechswift/v1"


def test_sidecar_payload_is_always_a_clone_request(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path))
    d = tmp_path / "ed_irish_m"
    d.mkdir()
    (d / "ref.wav").write_bytes(b"RIFF")
    (d / "ref.txt").write_text("reference transcript")

    p = vl._engine_payload("fish-s2-pro", "ed_irish_m", "hello")
    # Sidecar models have no preset speakers, so the reference is the only way
    # to reach this voice at all.
    assert p["model"] == "fish-s2-pro"
    assert p["clone_ref"] == str(d / "ref.wav")
    assert p["clone_ref_text"] == "reference transcript"


def test_every_declared_engine_has_a_reachable_shape(cache):
    # A typo in a sidecar URL would surface as "preview failed" with no clue,
    # so assert the shape the health probe and payload builder both rely on.
    for name, spec in vl._ENGINES.items():
        assert spec.get("label") and spec.get("note"), name
        if "url" in spec:
            assert spec["url"].endswith("/v1"), name
            assert spec.get("model"), f"{name} needs a model for its sidecar"


def test_sidecar_engines_are_keyed_apart_in_the_cache(cache):
    # Three engines share the torch sidecar; only `engine` distinguishes them.
    keys = {vl._cache_key("t", "m", e)
            for e in ("zipvoice", "zipvoice-distill", "audio8")}
    assert len(keys) == 3


def test_cosyvoice_payload_omits_the_transcript(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEMODE_VOICES_DIR", str(tmp_path))
    d = tmp_path / "ed_irish_m"
    d.mkdir()
    (d / "ref.wav").write_bytes(b"RIFF")
    (d / "ref.txt").write_text("the reference transcript")

    cosy = vl._engine_payload("cosyvoice", "ed_irish_m", "hello")
    vox = vl._engine_payload("voxcpm2", "ed_irish_m", "hello")

    # Both are clone requests against the same reference, but CosyVoice
    # conditions on a speaker embedding and has nowhere to put a transcript.
    assert cosy["voice"] == "cosyvoice"
    assert cosy["clone_ref"] == str(d / "ref.wav")
    assert "clone_ref_text" not in cosy
    assert vox["clone_ref_text"] == "the reference transcript"


def test_reference_route_is_registered():
    paths = {r.path for r in vl.lab_routes()}
    assert "/lab/api/voices/{voice_id}/reference" in paths
