"""Voice Lab: a small web UI for auditioning and curating the clone registry.

Mounted on ``voicemode serve`` at ``/lab`` because that server is already
always-on and already knows where the registry and the TTS endpoint are. It
synthesizes through the same ``/v1/audio/speech`` the announce path uses, but
returns the audio to the browser instead of playing it locally — so
auditioning never touches PortAudio, and the operator hears the result on
whatever device they are actually wearing.

The one piece of state that is not a file: speech-swift loads the registry
once, into a process-wide singleton. Adding or removing ``no_hash`` therefore
has no effect on the hash pool until that process restarts, so the UI compares
marker mtimes against the server's start time and offers an explicit reload
rather than pretending a toggle took effect.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

import httpx
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from . import voice_catalog
from .config import TTS_BASE_URLS

logger = logging.getLogger("voicemode")

_SPEECH_SERVICE = "com.voicemode.speech-server"
_PREVIEW_TIMEOUT = 120.0

# Rendered samples live on /cache: they are bulky, entirely regenerable, and
# that volume is excluded from Time Machine and APFS snapshots, so a few
# hundred WAVs cost nothing but disk. Overridable for tests.
_CACHE_ROOT = os.environ.get("VOICEMODE_LAB_CACHE") or "/cache/voice-lab"

# One synthesis at a time. The audio server holds a single resident model, so
# parallel requests queue inside it anyway — serializing here keeps the
# progress count honest and leaves headroom for an interactive preview.
_gen_lock = asyncio.Lock()

# Progress for the in-flight bulk generation, polled by the page. Only one job
# runs at a time; starting another supersedes it.
_job: Dict[str, Any] = {"running": False, "done": 0, "total": 0,
                        "current": "", "errors": [], "cancel": False}


# Sidecars, each serving models speech-swift does not: MLX ones on 8894,
# PyTorch/MPS ones on 8895. Both are lazy — a process costs nothing until a
# request makes it load a model, which is why having them listed here is not
# the same as having six models resident.
_MLX_SIDECAR = os.environ.get("VOICEMODE_LAB_MLX_SIDECAR",
                              "http://127.0.0.1:8894/v1")
_TORCH_SIDECAR = os.environ.get("VOICEMODE_LAB_TORCH_SIDECAR",
                                "http://127.0.0.1:8895/v1")

# The engines reachable through speech-swift's one /v1/audio/speech route.
# It picks the engine from the *shape* of the request, not a field of its own:
# a bare registry id renders on F5, while `voice=voxcpm2` plus an explicit
# clone_ref renders that same reference on VoxCPM2. So an "engine" here is a
# payload builder, and adding one that lives behind a different endpoint means
# giving it a `url` — not restructuring this.
_ENGINES: Dict[str, Dict[str, Any]] = {
    "f5": {
        "label": "F5-TTS",
        "note": "24 kHz. speech-swift's default for registry voices — fastest.",
    },
    "voxcpm2": {
        "label": "VoxCPM2",
        "note": "48 kHz. Roughly 2-4x slower than F5; better English WER.",
    },
    "cosyvoice": {
        "label": "CosyVoice",
        "note": "24 kHz. Fastest here (~0.7s warm). Clones from a speaker "
                "embedding, not the reference waveform — a different kind of clone.",
    },
    "fish-s2-pro": {
        "label": "Fish S2 Pro",
        "note": "44.1 kHz via the mlx-speech sidecar. Supports [emotion] tags inline.",
        "url": _MLX_SIDECAR,
        "model": "fish-s2-pro",
    },
    "zipvoice-distill": {
        "label": "ZipVoice-distill",
        "note": "24 kHz, 123M params, 8-step. RTF ~0.2-0.4 — the fastest here.",
        "url": _TORCH_SIDECAR,
        "model": "zipvoice-distill",
    },
    "zipvoice": {
        "label": "ZipVoice",
        "note": "24 kHz, 16-step. Slower to warm up than the distilled variant.",
        "url": _TORCH_SIDECAR,
        "model": "zipvoice",
    },
    "audio8": {
        "label": "Audio8 0.1B",
        "note": "44.1 kHz. Never beats real-time (RTF ~1.4) despite the size.",
        "url": _TORCH_SIDECAR,
        "model": "audio8",
    },
}
_DEFAULT_ENGINE = "f5"


def _engine_url(engine: str) -> Optional[str]:
    """Where this engine's /audio/speech lives — its own, or the default TTS.

    An engine with no `url` is one speech-swift already serves; anything else
    names the sidecar it lives behind, which is what makes adding a model a
    table entry rather than a code change.
    """
    return _ENGINES.get(engine, {}).get("url") or _tts_base_url()


def _engine_payload(engine: str, voice: str, text: str) -> Dict[str, Any]:
    """The request body that renders `voice` on `engine`.

    VoxCPM2 needs the reference passed explicitly: the registry lookup that
    resolves a bare id lives on the F5 path, so asking for `voice=voxcpm2`
    alone would render the model's default speaker rather than this clone.
    """
    spec = _ENGINES.get(engine, {})
    payload = {"model": spec.get("model") or _tts_model(),
               "input": text, "response_format": "wav"}
    if spec.get("url"):
        # Sidecar engines clone from a reference rather than naming a preset
        # speaker, so every voice is a clone request.
        entry_dir = os.path.join(voice_catalog.voices_dir(), voice)
        payload["clone_ref"] = os.path.join(entry_dir, "ref.wav")
        try:
            with open(os.path.join(entry_dir, "ref.txt")) as f:
                ref_text = f.read().strip()
            if ref_text:
                payload["clone_ref_text"] = ref_text
        except OSError:
            pass
        payload["voice"] = voice
        return payload
    if engine in ("voxcpm2", "cosyvoice"):
        entry_dir = os.path.join(voice_catalog.voices_dir(), voice)
        ref_wav = os.path.join(entry_dir, "ref.wav")
        try:
            with open(os.path.join(entry_dir, "ref.txt")) as f:
                ref_text = f.read().strip()
        except OSError:
            ref_text = ""
        payload.update({"voice": engine, "clone_ref": ref_wav})
        # CosyVoice conditions on a speaker embedding and has nowhere to put a
        # transcript; sending one would be ignored at best.
        if ref_text and engine != "cosyvoice":
            payload["clone_ref_text"] = ref_text
        return payload
    payload["voice"] = voice
    return payload


def _cache_key(text: str, model: str, engine: str = _DEFAULT_ENGINE) -> str:
    """Directory name for one (engine, model, text) triple.

    Keying on the text means editing the sample box silently starts a fresh
    cache rather than serving audio of a different sentence — the failure that
    would make this feature actively misleading. Engine is in the key for the
    same reason: comparing two engines is the whole point, so one must never
    answer with the other's render.
    """
    digest = hashlib.sha256(f"{engine}\x00{model}\x00{text}".encode()).hexdigest()
    return digest[:16]


def _cache_path(text: str, model: str, voice: str,
                engine: str = _DEFAULT_ENGINE) -> str:
    safe = voice.replace("/", "_")
    return os.path.join(_CACHE_ROOT, _cache_key(text, model, engine), f"{safe}.wav")


def _cached_voices(text: str, model: str, engine: str = _DEFAULT_ENGINE) -> set:
    d = os.path.join(_CACHE_ROOT, _cache_key(text, model, engine))
    try:
        return {n[:-4] for n in os.listdir(d) if n.endswith(".wav")}
    except OSError:
        return set()


async def _synthesize(voice: str, text: str,
                      engine: str = _DEFAULT_ENGINE) -> bytes:
    """One /v1/audio/speech call. Raises RuntimeError with a usable message."""
    base = _engine_url(engine)
    if not base:
        raise RuntimeError("no TTS endpoint configured")
    payload = _engine_payload(engine, voice, text)
    async with httpx.AsyncClient(timeout=_PREVIEW_TIMEOUT) as client:
        r = await client.post(f"{base.rstrip('/')}/audio/speech", json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"TTS returned {r.status_code}: {r.text[:200]}")
    return r.content


def _store(path: str, audio: bytes) -> None:
    """Write via a temp file so a crashed render never leaves a short WAV
    behind that later looks like a valid cache hit."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(audio)
    os.replace(tmp, path)

_DEFAULT_SAMPLE = (
    "The deploy finished, all checks are green, and nothing needs your "
    "attention right now."
)

# Standard elicitation sentences, chosen because auditioning a clone on
# whatever phrase comes to mind compares voices on different sounds each time.
# SA1/SA2 lead: TIMIT reads them with every one of its 630 speakers precisely
# to expose dialect variation, which is the axis this registry varies along.
_SAMPLE_PRESETS = [
    {"label": "Announce",
     "text": _DEFAULT_SAMPLE,
     "note": "The job these voices actually do."},
    {"label": "TIMIT SA1",
     "text": "She had your dark suit in greasy wash water all year.",
     "note": "Built to expose dialect variation; heavy on sibilants and r-colouring."},
    {"label": "TIMIT SA2",
     "text": "Don't ask me to carry an oily rag like that.",
     "note": "The other all-speaker TIMIT sentence: diphthongs and a dark l."},
    {"label": "Harvard 1",
     "text": "The birch canoe slid on the smooth planks.",
     "note": "IEEE list 1 — phonetically balanced, English phoneme frequencies."},
    {"label": "Harvard 2",
     "text": "Glue the sheet to the dark blue background.",
     "note": "IEEE list 1 — consonant clusters and back vowels."},
    {"label": "Harvard 3",
     "text": "It's easy to tell the depth of a well.",
     "note": "IEEE list 1 — front vowels and stops."},
    {"label": "Rainbow",
     "text": ("When the sunlight strikes raindrops in the air, they act as a "
              "prism and form a rainbow."),
     "note": "Rainbow Passage opening — longer, tests prosody over a full clause."},
    {"label": "Pangram",
     "text": "The quick brown fox jumps over the lazy dog.",
     "note": "Familiar, but a letter pangram — not phonetically balanced."},
]


def _tts_base_url() -> Optional[str]:
    return TTS_BASE_URLS[0] if TTS_BASE_URLS else None


def _tts_model() -> str:
    from .config import TTS_MODELS
    return TTS_MODELS[0] if TTS_MODELS else "aufklarer/VoxCPM2-MLX-bf16"


def _speech_server_started_at() -> Optional[float]:
    """Epoch seconds when the audio server started, or None if not running.

    Uses ``ps -o lstart=``: the registry lives in that process's memory, so its
    start time is the only honest answer to "is what's loaded current?".
    """
    try:
        pid = subprocess.run(["pgrep", "-f", "speech-server"],
                             capture_output=True, text=True, timeout=5)
        first = pid.stdout.split()
        if pid.returncode != 0 or not first:
            return None
        out = subprocess.run(["ps", "-o", "lstart=", "-p", first[0]],
                             capture_output=True, text=True, timeout=5)
        stamp = out.stdout.strip()
        if not stamp:
            return None
        return time.mktime(time.strptime(stamp))
    except Exception as e:  # pragma: no cover - platform dependent
        logger.debug("voice lab: cannot determine speech-server start time (%s)", e)
        return None


def _pending_pool_changes() -> list[str]:
    """Voices whose ``no_hash`` marker changed after the audio server loaded.

    A marker removed while the server was down leaves no file to stat, so this
    undercounts in that one case; the reload button is always available.
    """
    started = _speech_server_started_at()
    if started is None:
        return []
    pending = []
    root = voice_catalog.voices_dir()
    for voice in voice_catalog.list_voices():
        marker = os.path.join(root, voice["id"], "no_hash")
        try:
            if os.path.getmtime(marker) > started:
                pending.append(voice["id"])
        except OSError:
            continue
    return pending


async def _engine_reachable() -> Dict[str, bool]:
    """Which engines can actually answer right now.

    Sidecars get started and stopped by hand — they hold gigabytes once a
    model loads — so an engine being listed says nothing about it being up.
    Without this the picker offers six engines and three of them fail with a
    connection error the page can only render as "preview failed".
    """
    urls = {spec["url"] for spec in _ENGINES.values() if spec.get("url")}

    async def probe(url: str) -> tuple[str, bool]:
        health = url.rsplit("/v1", 1)[0] + "/health"
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                r = await client.get(health)
            return url, r.status_code == 200
        except httpx.HTTPError:
            return url, False

    results = dict(await asyncio.gather(*(probe(u) for u in urls))) if urls else {}
    # An engine without its own URL rides on speech-swift, which serves the
    # whole lab; if that is down nothing works and the failure is self-evident.
    return {name: results.get(spec.get("url"), True)
            for name, spec in _ENGINES.items()}


async def _api_voices(request: Request) -> JSONResponse:
    voices = await asyncio.to_thread(voice_catalog.list_voices)
    pending = await asyncio.to_thread(_pending_pool_changes)
    text = request.query_params.get("text") or _DEFAULT_SAMPLE
    engine = request.query_params.get("engine") or _DEFAULT_ENGINE
    if engine not in _ENGINES:
        engine = _DEFAULT_ENGINE
    cached = await asyncio.to_thread(_cached_voices, text, _tts_model(), engine)
    up = await _engine_reachable()
    for v in voices:
        v["cached"] = v["id"] in cached
    return JSONResponse({
        "voices": voices,
        "regions": sorted({v["region"] for v in voices}),
        "pending_reload": pending,
        "pool_size": sum(1 for v in voices if v["in_pool"]),
        "sample_text": _DEFAULT_SAMPLE,
        "presets": _SAMPLE_PRESETS,
        "engines": [dict(v, id=k, up=up.get(k, True))
                    for k, v in _ENGINES.items()],
        "engine": engine,
        "tts_url": _tts_base_url(),
    })


async def _api_set_pool(request: Request) -> JSONResponse:
    voice_id = request.path_params["voice_id"]
    body = await request.json()
    in_pool = bool(body.get("in_pool"))
    reason = str(body.get("reason") or "")
    if not in_pool and not reason:
        reason = time.strftime("%Y-%m-%d") + ": excluded from the announce pool via voice lab"
    try:
        result = await asyncio.to_thread(
            voice_catalog.set_pool_membership, voice_id, in_pool, reason)
    except KeyError:
        return JSONResponse({"error": f"no such voice: {voice_id}"}, status_code=404)
    return JSONResponse(result)


async def _api_set_labels(request: Request) -> JSONResponse:
    voice_id = request.path_params["voice_id"]
    body = await request.json()
    fields = {k: v for k, v in body.items() if k in ("region", "gender", "rating", "notes")}
    try:
        meta = await asyncio.to_thread(voice_catalog.set_labels, voice_id, **fields)
    except KeyError:
        return JSONResponse({"error": f"no such voice: {voice_id}"}, status_code=404)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return JSONResponse({"id": voice_id, "meta": meta})


async def _api_reference(request: Request) -> Response:
    """Serve a voice's own ref.wav.

    Clone quality is bounded by the reference, so a voice that sounds thin or
    roomy across every engine is usually a reference problem rather than a
    model one — and that is only audible by listening to the source.
    """
    voice_id = request.path_params["voice_id"]
    known = {v["id"] for v in await asyncio.to_thread(voice_catalog.list_voices)}
    # Checked against the registry rather than sanitized: the id indexes a
    # directory, so membership is the only guarantee that keeps a crafted
    # value from naming a file outside it.
    if voice_id not in known:
        return JSONResponse({"error": f"no such voice: {voice_id}"}, status_code=404)
    path = os.path.join(voice_catalog.voices_dir(), voice_id, "ref.wav")
    try:
        data = await asyncio.to_thread(_read_bytes, path)
    except OSError as e:
        return JSONResponse({"error": f"cannot read reference: {e}"}, status_code=500)
    return Response(data, media_type="audio/wav",
                    headers={"Cache-Control": "no-store"})


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


async def _api_preview(request: Request) -> Response:
    """Synthesize one line in one voice and hand the audio back to the browser.

    Proxied rather than called directly from the page so the browser stays on
    a single origin — the audio server sends no CORS headers, and giving it
    any would widen who can drive it.
    """
    body = await request.json()
    voice = str(body.get("voice") or "").strip()
    text = str(body.get("text") or "").strip() or _DEFAULT_SAMPLE
    engine = str(body.get("engine") or _DEFAULT_ENGINE)
    if not voice:
        return JSONResponse({"error": "voice is required"}, status_code=400)
    if engine not in _ENGINES:
        return JSONResponse({"error": f"unknown engine: {engine}"}, status_code=400)
    if not _engine_url(engine):
        return JSONResponse({"error": "no TTS endpoint configured"}, status_code=503)

    path = _cache_path(text, _tts_model(), voice, engine)
    try:
        with open(path, "rb") as f:
            return Response(f.read(), media_type="audio/wav",
                            headers={"Cache-Control": "no-store",
                                     "X-Voice-Lab-Cache": "hit"})
    except OSError:
        pass

    try:
        audio = await _synthesize(voice, text, engine)
    except (httpx.HTTPError, RuntimeError) as e:
        return JSONResponse({"error": str(e)}, status_code=502)
    try:
        await asyncio.to_thread(_store, path, audio)
    except OSError as e:
        # A full or unmounted /cache costs speed, never correctness.
        logger.warning("voice lab: cannot cache %s (%s)", path, e)
    return Response(audio, media_type="audio/wav",
                    headers={"Cache-Control": "no-store",
                             "X-Voice-Lab-Cache": "miss"})


async def _run_job(voices: List[str], text: str, engine: str) -> None:
    model = _tts_model()
    for voice in voices:
        if _job["cancel"]:
            break
        _job["current"] = voice
        path = _cache_path(text, model, voice, engine)
        if os.path.exists(path):
            _job["done"] += 1
            continue
        try:
            async with _gen_lock:
                audio = await _synthesize(voice, text, engine)
            await asyncio.to_thread(_store, path, audio)
        except Exception as e:
            _job["errors"].append({"voice": voice, "error": str(e)})
        _job["done"] += 1
    _job["running"] = False
    _job["current"] = ""


async def _api_generate(request: Request) -> JSONResponse:
    """Pre-render the sample line for a set of voices into the cache.

    Runs as a background task so the page can poll progress; auditioning a
    voice already rendered then costs a disk read instead of a model call,
    which is the difference between comparing voices and waiting on them.
    """
    if _job["running"]:
        return JSONResponse({"error": "a generation is already running"},
                            status_code=409)
    body = await request.json()
    text = str(body.get("text") or "").strip() or _DEFAULT_SAMPLE
    engine = str(body.get("engine") or _DEFAULT_ENGINE)
    if engine not in _ENGINES:
        return JSONResponse({"error": f"unknown engine: {engine}"}, status_code=400)
    voices = [str(v) for v in (body.get("voices") or [])]
    if not voices:
        return JSONResponse({"error": "no voices given"}, status_code=400)

    known = {v["id"] for v in await asyncio.to_thread(voice_catalog.list_voices)}
    unknown = [v for v in voices if v not in known]
    if unknown:
        return JSONResponse({"error": f"unknown voices: {', '.join(unknown[:5])}"},
                            status_code=400)

    _job.update({"running": True, "done": 0, "total": len(voices),
                 "current": "", "errors": [], "cancel": False})
    asyncio.create_task(_run_job(voices, text, engine))
    return JSONResponse({"started": len(voices)})


async def _api_generate_status(request: Request) -> JSONResponse:
    return JSONResponse(dict(_job))


async def _api_generate_cancel(request: Request) -> JSONResponse:
    _job["cancel"] = True
    return JSONResponse({"cancelling": True})


async def _api_cache_clear(request: Request) -> JSONResponse:
    """Drop every rendered sample. Cheap to undo — it all regenerates."""
    await asyncio.to_thread(shutil.rmtree, _CACHE_ROOT, True)
    return JSONResponse({"cleared": True})


async def _api_reload(request: Request) -> JSONResponse:
    """Restart the audio server so it re-reads the registry.

    This drops its resident models, so the next synthesis pays a reload — the
    reason this is a button the operator presses once after a batch of edits
    rather than something a toggle triggers on its own.
    """
    cmd = ["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/{_SPEECH_SERVICE}"]
    proc = await asyncio.to_thread(
        subprocess.run, cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return JSONResponse(
            {"error": (proc.stderr or proc.stdout or "kickstart failed").strip()},
            status_code=500)
    return JSONResponse({"reloaded": True})


async def _page(request: Request) -> HTMLResponse:
    return HTMLResponse(_HTML)


def lab_routes() -> list[Route]:
    """Routes to mount on the serve app."""
    return [
        Route("/lab", _page, methods=["GET"]),
        Route("/lab/", _page, methods=["GET"]),
        Route("/lab/api/voices", _api_voices, methods=["GET"]),
        Route("/lab/api/voices/{voice_id}/pool", _api_set_pool, methods=["POST"]),
        Route("/lab/api/voices/{voice_id}/labels", _api_set_labels, methods=["POST"]),
        Route("/lab/api/preview", _api_preview, methods=["POST"]),
        Route("/lab/api/voices/{voice_id}/reference", _api_reference, methods=["GET"]),
        Route("/lab/api/generate", _api_generate, methods=["POST"]),
        Route("/lab/api/generate/status", _api_generate_status, methods=["GET"]),
        Route("/lab/api/generate/cancel", _api_generate_cancel, methods=["POST"]),
        Route("/lab/api/cache", _api_cache_clear, methods=["DELETE"]),
        Route("/lab/api/reload", _api_reload, methods=["POST"]),
    ]


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Lab</title>
<style>
  :root {
    --bg: #f7f7f5; --panel: #fff; --ink: #1c1b19; --muted: #6b6862;
    --line: #e2e0db; --accent: #b4531f; --ok: #2f6f4f; --off: #b03030;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #16151a; --panel: #201f26; --ink: #ece9e4; --muted: #9a958d;
      --line: #322f3a; --accent: #e08a4e; --ok: #63b98c; --off: #e07a7a;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 14px/1.5 ui-sans-serif, -apple-system, "Segoe UI", sans-serif; }
  header { padding: 18px 22px 12px; border-bottom: 1px solid var(--line);
           position: sticky; top: 0; background: var(--bg); z-index: 5; }
  h1 { margin: 0 0 10px; font-size: 18px; letter-spacing: -0.01em; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  select, input[type=text], textarea, button {
    font: inherit; color: var(--ink); background: var(--panel);
    border: 1px solid var(--line); border-radius: 6px; padding: 6px 9px; }
  textarea { width: 100%; resize: vertical; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .sample { padding: 0 22px 14px; border-bottom: 1px solid var(--line); }
  .stats { color: var(--muted); font-size: 13px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 8px; }
  .chip { font-size: 12px; padding: 3px 10px; border-radius: 999px;
          border: 1px solid var(--line); background: var(--panel);
          color: var(--muted); cursor: pointer; }
  .chip:hover { border-color: var(--accent); color: var(--ink); }
  .chip.on { background: var(--accent); border-color: var(--accent); color: #fff; }
  .banner { margin: 12px 22px 0; padding: 10px 12px; border-radius: 8px;
            border: 1px solid var(--accent); background: color-mix(in srgb, var(--accent) 12%, transparent); }
  main { padding: 16px 22px 60px; }
  .region { margin-bottom: 26px; }
  .region h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .08em;
               color: var(--muted); margin: 0 0 8px; }
  .grid { display: grid; gap: 10px;
          grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); }
  .card { background: var(--panel); border: 1px solid var(--line);
          border-radius: 10px; padding: 11px 12px; }
  .card.out { opacity: .58; }
  .row { display: flex; align-items: center; gap: 8px; }
  .vid { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
         font-size: 13px; font-weight: 600; overflow-wrap: anywhere; }
  .tags { margin-left: auto; display: flex; gap: 5px; align-items: center; }
  .tag { font-size: 11px; color: var(--muted); border: 1px solid var(--line);
         border-radius: 999px; padding: 1px 7px; }
  .tag.guess { font-style: italic; }
  .pool { font-size: 12px; font-weight: 600; }
  .pool.in { color: var(--ok); } .pool.out { color: var(--off); }
  .card .row + .row { margin-top: 8px; }
  .stars { letter-spacing: 2px; color: var(--muted); cursor: pointer;
           font-size: 15px; user-select: none; background: none; border: 0; padding: 0; }
  .stars .on { color: var(--accent); }
  .note { width: 100%; font-size: 12px; }
  .err { color: var(--off); font-size: 12px; }
  .gen { margin-top: 8px; gap: 8px; }
  .bar { height: 4px; background: var(--line); border-radius: 2px;
         margin-top: 8px; overflow: hidden; }
  .bar i { display: block; height: 100%; width: 0; background: var(--accent);
           transition: width .2s; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--line);
         flex: 0 0 auto; }
  .dot.ready { background: var(--ok); }
  .playing { animation: pulse 1s ease-in-out infinite; }
  @keyframes pulse { 50% { opacity: .45; } }
</style>
</head>
<body>
<header>
  <h1>Voice Lab</h1>
  <div class="controls">
    <select id="region"><option value="">All regions</option></select>
    <select id="gender">
      <option value="">Any gender</option>
      <option value="female">Female</option>
      <option value="male">Male</option>
      <option value="unknown">Unknown</option>
    </select>
    <select id="pool">
      <option value="">In pool or not</option>
      <option value="in">In pool only</option>
      <option value="out">Excluded only</option>
    </select>
    <input type="text" id="search" placeholder="filter by id…" size="16">
    <span class="stats" id="stats"></span>
  </div>
</header>

<div class="sample">
  <div class="chips" id="presets"></div>
  <textarea id="sample" rows="2"></textarea>
  <div class="row gen">
    <select id="engine" title="Which TTS engine renders these samples"></select>
    <button id="gen" class="primary">Generate shown</button>
    <button id="cancel" hidden>Cancel</button>
    <button id="clear">Clear cache</button>
    <span class="stats" id="genstat">Click any voice to hear this line. Audio plays in the browser, on whatever output this page is using.</span>
  </div>
  <div class="bar" id="bar" hidden><i></i></div>
</div>

<div id="banner" class="banner" hidden>
  <span id="banner-text"></span>
  <button id="reload" class="primary">Reload audio server</button>
</div>

<main id="list"></main>

<script>
const $ = (s) => document.querySelector(s);
let VOICES = [];
let audio = null;
let audioUrl = null;

// An object URL pins its Blob for the life of the document, so auditioning a
// few dozen voices without revoking would accumulate every clip in the tab.
function releaseAudio() {
  if (audio) { audio.pause(); audio = null; }
  if (audioUrl) { URL.revokeObjectURL(audioUrl); audioUrl = null; }
}

let SHOWN = [];

async function load() {
  const text = encodeURIComponent($('#sample') ? $('#sample').value : '');
  const r = await fetch('lab/api/voices?text=' + text + '&engine=' + engineId());
  const data = await r.json();
  VOICES = data.voices;
  if (!$('#sample').value) $('#sample').value = data.sample_text;
  if (!$('#engine').children.length) {
    for (const e of data.engines || []) {
      const o = document.createElement('option');
      o.value = e.id;
      o.textContent = e.label + (e.up ? '' : ' (sidecar down)');
      o.title = e.note + (e.up ? '' : '\n\nIts sidecar is not running.');
      o.disabled = !e.up;
      $('#engine').appendChild(o);
    }
    $('#engine').value = data.engine;
  }
  if (!$('#presets').children.length) renderPresets(data.presets || []);
  markActivePreset();
  const sel = $('#region');
  if (sel.options.length === 1) {
    for (const region of data.regions) {
      const o = document.createElement('option');
      o.value = o.textContent = region;
      sel.appendChild(o);
    }
  }
  const pending = data.pending_reload || [];
  $('#banner').hidden = pending.length === 0;
  $('#banner-text').textContent =
    pending.length + ' pool change' + (pending.length === 1 ? '' : 's') +
    ' since the audio server started. It loads the registry once at boot, so ' +
    'the hash pool still reflects the old list until it restarts.';
  $('#stats').textContent = data.pool_size + ' of ' + VOICES.length + ' in the pool';
  render();
}

function engineId() { return $('#engine').value || 'f5'; }

function renderPresets(presets) {
  const box = $('#presets');
  for (const p of presets) {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = p.label;
    b.title = p.note + '\n\n' + p.text;
    b.dataset.text = p.text;
    b.onclick = () => { $('#sample').value = p.text; markActivePreset(); load(); };
    box.appendChild(b);
  }
}

function markActivePreset() {
  const current = $('#sample').value.trim();
  for (const chip of $('#presets').children) {
    chip.classList.toggle('on', chip.dataset.text === current);
  }
}

function render() {
  const region = $('#region').value, gender = $('#gender').value;
  const pool = $('#pool').value, q = $('#search').value.trim().toLowerCase();
  const shown = VOICES.filter(v =>
    (!region || v.region === region) &&
    (!gender || v.gender === gender) &&
    (!pool || (pool === 'in') === v.in_pool) &&
    (!q || v.id.toLowerCase().includes(q)));

  const byRegion = new Map();
  for (const v of shown) {
    if (!byRegion.has(v.region)) byRegion.set(v.region, []);
    byRegion.get(v.region).push(v);
  }
  SHOWN = shown.map(v => v.id);
  $('#gen').textContent = 'Generate shown (' + shown.filter(v => !v.cached).length + ')';
  const list = $('#list');
  list.textContent = '';
  for (const [name, voices] of [...byRegion].sort((a, b) => a[0].localeCompare(b[0]))) {
    const sec = document.createElement('section');
    sec.className = 'region';
    const h = document.createElement('h2');
    h.textContent = name + ' · ' + voices.length;
    const grid = document.createElement('div');
    grid.className = 'grid';
    voices.forEach(v => grid.appendChild(card(v)));
    sec.append(h, grid);
    list.appendChild(sec);
  }
}

function card(v) {
  const el = document.createElement('div');
  el.className = 'card' + (v.in_pool ? '' : ' out');

  const top = document.createElement('div');
  top.className = 'row';
  const id = document.createElement('span');
  id.className = 'vid';
  id.textContent = v.id;
  const dot = document.createElement('span');
  dot.className = 'dot' + (v.cached ? ' ready' : '');
  dot.title = v.cached ? 'rendered — plays instantly' : 'not rendered yet';
  const tags = document.createElement('span');
  tags.className = 'tags';
  for (const [text, guess] of [[v.gender, v.gender_inferred]]) {
    const t = document.createElement('span');
    t.className = 'tag' + (guess ? ' guess' : '');
    t.textContent = text;
    t.title = guess ? 'inferred from the id' : 'set by you';
    tags.appendChild(t);
  }
  top.append(dot, id, tags);

  const actions = document.createElement('div');
  actions.className = 'row';
  const play = document.createElement('button');
  play.textContent = '▶ Play';
  play.onclick = () => preview(v.id, play);
  const ref = document.createElement('button');
  ref.textContent = '♪ Ref';
  ref.title = 'Play this voice\'s source clip:\n' + (v.ref_text || '');
  ref.onclick = () => playReference(v.id, ref);
  const toggle = document.createElement('button');
  toggle.textContent = v.in_pool ? 'Remove from pool' : 'Add to pool';
  toggle.onclick = () => setPool(v, !v.in_pool);
  const state = document.createElement('span');
  state.className = 'pool ' + (v.in_pool ? 'in' : 'out');
  state.textContent = v.in_pool ? 'in pool' : 'excluded';
  state.title = v.excluded_reason || '';
  actions.append(play, ref, toggle, state);

  const rate = document.createElement('div');
  rate.className = 'row';
  const stars = document.createElement('button');
  stars.className = 'stars';
  stars.title = 'Click to rate 1-5; click the current rating to clear';
  drawStars(stars, v.rating || 0);
  stars.onclick = (e) => {
    const n = Math.min(5, Math.ceil((e.offsetX / stars.offsetWidth) * 5)) || 1;
    const next = v.rating === n ? null : n;
    setLabels(v, { rating: next }).then(() => drawStars(stars, next || 0));
  };
  const note = document.createElement('input');
  note.type = 'text';
  note.className = 'note';
  note.placeholder = 'notes…';
  note.value = v.notes || '';
  note.onchange = () => setLabels(v, { notes: note.value });
  rate.append(stars, note);

  el.append(top, actions, rate);
  return el;
}

function drawStars(el, n) {
  el.textContent = '';
  for (let i = 1; i <= 5; i++) {
    const s = document.createElement('span');
    if (i <= n) s.className = 'on';
    s.textContent = '★';
    el.appendChild(s);
  }
}

async function preview(id, btn) {
  releaseAudio();
  btn.classList.add('playing');
  btn.textContent = '… synthesizing';
  try {
    const r = await fetch('lab/api/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voice: id, text: $('#sample').value, engine: engineId() }),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({ error: r.statusText }));
      throw new Error(e.error || r.statusText);
    }
    audioUrl = URL.createObjectURL(await r.blob());
    audio = new Audio(audioUrl);
    btn.textContent = '■ Playing';
    const done = () => {
      btn.textContent = '▶ Play';
      btn.classList.remove('playing');
      releaseAudio();
    };
    audio.onended = done;
    audio.onerror = done;
    // Not awaited: Chrome leaves play() pending forever in a background tab,
    // and a button frozen on a stale label is worse than one that moves on.
    audio.play().catch(e => {
      btn.textContent = '▶ Play';
      btn.classList.remove('playing');
      console.warn('voice lab: playback blocked', e);
    });
  } catch (e) {
    btn.textContent = '▶ Play';
    btn.classList.remove('playing');
    alert('Preview failed: ' + e.message);
  }
}

// The reference is a file on disk, so it needs no engine, no cache and no
// synthesis — which is also why it is the fastest way to tell a bad clone
// apart from a bad source.
async function playReference(id, btn) {
  releaseAudio();
  btn.classList.add('playing');
  try {
    const r = await fetch('lab/api/voices/' + encodeURIComponent(id) + '/reference');
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
    audioUrl = URL.createObjectURL(await r.blob());
    audio = new Audio(audioUrl);
    const done = () => { btn.classList.remove('playing'); releaseAudio(); };
    audio.onended = done;
    audio.onerror = done;
    audio.play().catch(e => { done(); console.warn('voice lab: playback blocked', e); });
  } catch (e) {
    btn.classList.remove('playing');
    alert('Reference failed: ' + e.message);
  }
}

async function setPool(v, inPool) {
  await fetch('lab/api/voices/' + encodeURIComponent(v.id) + '/pool', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ in_pool: inPool }),
  });
  await load();
}

async function setLabels(v, fields) {
  const r = await fetch('lab/api/voices/' + encodeURIComponent(v.id) + '/labels', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(fields),
  });
  if (r.ok) Object.assign(v, fields);
  return r;
}

$('#gen').onclick = async () => {
  const r = await fetch('lab/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: $('#sample').value, voices: SHOWN, engine: engineId() }),
  });
  if (!r.ok) {
    const e = await r.json().catch(() => ({}));
    alert('Generate failed: ' + (e.error || r.statusText));
    return;
  }
  pollJob();
};

$('#cancel').onclick = () => fetch('lab/api/generate/cancel', { method: 'POST' });

$('#clear').onclick = async () => {
  if (!confirm('Delete every rendered sample? They regenerate on demand.')) return;
  await fetch('lab/api/cache', { method: 'DELETE' });
  load();
};

async function pollJob() {
  const j = await (await fetch('lab/api/generate/status')).json();
  const pct = j.total ? Math.round((j.done / j.total) * 100) : 0;
  $('#bar').hidden = !j.running;
  $('#bar').firstElementChild.style.width = pct + '%';
  $('#cancel').hidden = !j.running;
  $('#gen').disabled = j.running;
  if (j.running) {
    $('#genstat').textContent =
      'Rendering ' + j.done + ' of ' + j.total + ' — ' + (j.current || '…');
    setTimeout(pollJob, 700);
  } else {
    const failed = (j.errors || []).length;
    $('#genstat').textContent = j.total
      ? 'Rendered ' + (j.total - failed) + ' of ' + j.total +
        (failed ? ' — ' + failed + ' failed: ' + j.errors.map(e => e.voice).join(', ') : '')
      : '';
    load();
  }
}

$('#reload').onclick = async (e) => {
  e.target.disabled = true;
  e.target.textContent = 'Reloading…';
  const r = await fetch('lab/api/reload', { method: 'POST' });
  e.target.disabled = false;
  e.target.textContent = 'Reload audio server';
  if (!r.ok) {
    const err = await r.json().catch(() => ({}));
    alert('Reload failed: ' + (err.error || r.statusText));
    return;
  }
  setTimeout(load, 1500);
};

for (const id of ['#region', '#gender', '#pool']) $(id).onchange = render;
// Engine changes the cache key, so the rendered set differs — reload rather
// than re-filtering what's already on screen.
$('#engine').onchange = load;
$('#search').oninput = render;
let sampleTimer = null;
$('#sample').oninput = () => {
  markActivePreset();
  // The cache is keyed by text, so a new sentence means a different set of
  // rendered voices; re-ask rather than leaving stale dots on screen.
  clearTimeout(sampleTimer);
  sampleTimer = setTimeout(load, 400);
};
load();
</script>
</body>
</html>
"""
