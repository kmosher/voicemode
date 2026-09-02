"""Catalog of the on-disk voice-clone registry, with region/gender labels.

The registry itself (``~/.voicemode/voices/<id>/``) is owned by speech-swift's
``VoiceRegistry``: a directory per voice holding ``ref.wav``/``ref.txt``, plus
an optional ``no_hash`` marker that removes the voice from the ``claude_<hex>``
hash pool while leaving it reachable by bare id. This module reads that same
tree so the voice lab can show and edit it, and it writes only two things:
``no_hash`` (the marker, whose *presence* is the signal) and ``meta.json``
(labels, which speech-swift neither reads nor cares about).

Region and gender are inferred from the id, because that is all the corpora
gave us — ``adb_telugu_s01``, ``ed_welsh_f``, ``l2_vi_m1``. Inference is a
starting point, not an authority: anything a human sets in ``meta.json`` wins
permanently, which is the whole point of a tool for auditioning voices whose
labels turn out wrong.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("voicemode")

# Region buckets. Keyed by the substring that appears in the voice id; first
# match in this order wins, so put anything ambiguous before its shorter
# prefix. Buckets are coarse on purpose — they exist to slice ~90 voices into
# reviewable groups, not to make a geographic claim.
_REGION_RULES: List[tuple[str, str]] = [
    # South Asia
    ("bangla", "South Asia"),
    ("malayalam", "South Asia"),
    ("telugu", "South Asia"),
    ("odiya", "South Asia"),
    ("indian", "South Asia"),
    ("_hi_", "South Asia"),          # l2_hi_* — Hindi-accented L2 English
    # Southeast Asia
    ("filipino", "Southeast Asia"),
    ("malaysian", "Southeast Asia"),
    ("singapore", "Southeast Asia"),
    ("_vi_", "Southeast Asia"),      # l2_vi_* — Vietnamese-accented L2
    # East Asia
    ("hongkong", "East Asia"),
    ("_zh_", "East Asia"),
    ("_ko_", "East Asia"),
    # British Isles
    ("scottish", "British Isles"),
    ("irish", "British Isles"),
    ("welsh", "British Isles"),
    ("england", "British Isles"),
    ("brit", "British Isles"),
    ("midlands", "British Isles"),
    ("northern", "British Isles"),
    ("southern", "British Isles"),
    # Oceania
    ("australian", "Oceania"),
    ("newzealand", "Oceania"),
    ("aus", "Oceania"),
    ("nz", "Oceania"),
    # Africa
    ("southafrican", "Africa"),
    ("za", "Africa"),
    # Americas
    ("caribbean", "Americas"),
    ("canadian", "Americas"),
    ("amer", "Americas"),
    # Other L2 accents
    ("_es_", "Iberian / Latin American L2"),
    ("_ar_", "Arabic L2"),
]

_UNKNOWN_REGION = "Unclassified"
_GENDERS = ("female", "male", "unknown")


def _infer_region(voice_id: str) -> str:
    low = voice_id.lower()
    # Pad so "_hi_"-style rules can match a trailing segment (l2_hi_m1 is fine,
    # but a hypothetical l2_hi would not be without this).
    padded = f"_{low}_"
    for needle, region in _REGION_RULES:
        if needle in low or needle in padded:
            return region
    return _UNKNOWN_REGION


def _infer_gender(voice_id: str) -> str:
    """Read a trailing f/m/u marker: ed_welsh_f, l2_zh_m1, cv_england_u1.

    Corpora that encode no gender at all (adb_*, which only number speakers)
    fall through to unknown rather than being guessed at.
    """
    m = re.search(r"_(f|m|u)\d*$", voice_id.lower())
    if not m:
        return "unknown"
    return {"f": "female", "m": "male", "u": "unknown"}[m.group(1)]


def voices_dir() -> str:
    override = os.environ.get("VOICEMODE_VOICES_DIR", "").strip()
    if override:
        return os.path.expanduser(override)
    return os.path.expanduser("~/.voicemode/voices")


def _meta_path(entry_dir: str) -> str:
    return os.path.join(entry_dir, "meta.json")


def _read_meta(entry_dir: str) -> Dict[str, Any]:
    try:
        with open(_meta_path(entry_dir)) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.warning("voice catalog: unreadable meta.json in %s (%s)", entry_dir, e)
        return {}


def _write_meta(entry_dir: str, meta: Dict[str, Any]) -> None:
    tmp = _meta_path(entry_dir) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, _meta_path(entry_dir))


def list_voices() -> List[Dict[str, Any]]:
    """Every voice in the registry, sorted by id.

    Mirrors ``VoiceRegistry``'s admission rule — a directory counts only when
    it has a ``ref.wav`` and a non-empty ``ref.txt`` — so the lab never offers
    a voice the audio server would refuse to synthesize.
    """
    root = voices_dir()
    out: List[Dict[str, Any]] = []
    try:
        names = sorted(os.listdir(root))
    except OSError as e:
        logger.warning("voice catalog: cannot read %s (%s)", root, e)
        return out

    for name in names:
        entry_dir = os.path.join(root, name)
        if not os.path.isdir(entry_dir):
            continue
        ref_wav = os.path.join(entry_dir, "ref.wav")
        ref_txt = os.path.join(entry_dir, "ref.txt")
        if not os.path.exists(ref_wav):
            continue
        try:
            with open(ref_txt) as f:
                ref_text = f.read().strip()
        except OSError:
            continue
        if not ref_text:
            continue

        meta = _read_meta(entry_dir)
        no_hash_path = os.path.join(entry_dir, "no_hash")
        excluded = os.path.exists(no_hash_path)
        reason = ""
        if excluded:
            try:
                with open(no_hash_path) as f:
                    reason = f.read().strip()
            except OSError:
                reason = ""

        out.append({
            "id": name,
            "region": meta.get("region") or _infer_region(name),
            "gender": meta.get("gender") or _infer_gender(name),
            "region_inferred": "region" not in meta,
            "gender_inferred": "gender" not in meta,
            "rating": meta.get("rating"),
            "notes": meta.get("notes", ""),
            "in_pool": not excluded,
            "excluded_reason": reason,
            "ref_text": ref_text,
        })
    return out


def set_pool_membership(voice_id: str, in_pool: bool, reason: str = "") -> Dict[str, Any]:
    """Add or remove ``no_hash``, the marker speech-swift reads.

    Writes the reason into the file: the loader never reads its contents, so
    the file body is free for a note explaining why a voice was dropped —
    which is the only place that explanation can live next to the voice.
    """
    entry_dir = os.path.join(voices_dir(), voice_id)
    if not os.path.isdir(entry_dir):
        raise KeyError(voice_id)
    path = os.path.join(entry_dir, "no_hash")
    if in_pool:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    else:
        with open(path, "w") as f:
            if reason:
                f.write(reason.rstrip() + "\n")
    return {"id": voice_id, "in_pool": in_pool}


def set_labels(voice_id: str, **fields: Any) -> Dict[str, Any]:
    """Persist human-set labels into ``meta.json``.

    Accepts region, gender, rating, notes. Passing None for a key deletes the
    override, which restores inference for region/gender — the way back from a
    label you no longer stand behind.
    """
    entry_dir = os.path.join(voices_dir(), voice_id)
    if not os.path.isdir(entry_dir):
        raise KeyError(voice_id)
    allowed = {"region", "gender", "rating", "notes"}
    meta = _read_meta(entry_dir)
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"unknown label {key!r}")
        if value is None:
            meta.pop(key, None)
        else:
            if key == "gender" and value not in _GENDERS:
                raise ValueError(f"gender must be one of {_GENDERS}")
            if key == "rating" and not (isinstance(value, int) and 0 <= value <= 5):
                raise ValueError("rating must be an int 0-5")
            meta[key] = value
    _write_meta(entry_dir, meta)
    return meta


def regions() -> List[str]:
    """Region buckets currently in use, with Unclassified sorted last."""
    seen = {v["region"] for v in list_voices()}
    ordered = sorted(seen - {_UNKNOWN_REGION})
    if _UNKNOWN_REGION in seen:
        ordered.append(_UNKNOWN_REGION)
    return ordered
