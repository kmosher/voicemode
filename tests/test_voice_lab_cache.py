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
