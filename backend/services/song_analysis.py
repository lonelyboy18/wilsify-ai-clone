"""
Which engine reads a song, and when a sheet may use an analysis the user already has.

The analysis page and all three sheet types come through here, so they can't choose differently, and every
result says which engine made it: `engine`, `engineVersion`, `engineFallback` and `engineWarning`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from typing import Callable, NamedTuple, Optional

from services.chord_symbol import parse_chord_symbol

logger = logging.getLogger(__name__)

ENGINES = ("v2", "wavo", "pipeline")
MAX_SAVED_BYTES = 600_000  # a 20-minute song with chords and beats is about 150 KB
MAX_EVENTS = 20_000
END_SLACK = 1.0  # seconds a last chord or beat may run past the audio (rounding, encoder padding)
LENGTH_SLACK = 2.0  # seconds a saved length may differ from the audio before it counts as another song
OVERLAP = 0.05


class Saved(NamedTuple):
    """An analysis the app sent along with the song. Nothing in it is trusted until `check` has seen it."""

    raw: str
    file_hash: str  # of the file that was uploaded now
    current_song: bool  # opened with "Use my current song": allowed without a hash (saved before hashes existed)


class Rejected(ValueError):
    """The saved analysis can't be used. The message completes "it wasn't used because ..."."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run(wav_path: str, report: Callable[[str, int], None], v2: Callable[..., dict]) -> dict:
    """Analyses with the engine ANALYSIS_ENGINE names. Without Wavo's model, v2 is used and the result says so."""
    warning = None
    if os.environ.get("ANALYSIS_ENGINE", "v2").strip().lower() == "wavo":
        from services.wavo import engine

        try:
            result = engine.analyze(wav_path, report)
            return {**result, "engine": "wavo", "engineVersion": engine.model_version(), "engineFallback": False, "engineWarning": None}
        except engine.ModelUnavailable as e:
            logger.warning("wavo is selected but unavailable (%s); using v2.", e)
            what = "Wavo's model file is missing" if not os.path.isfile(engine.model_path()) else "Wavo couldn't start"
            warning = f"{what}, so the basic engine was used. Chords may be less accurate."
    result = v2(wav_path, report)
    version = result.get("analysisVersion")
    return {**result, "engine": "v2", "engineVersion": str(version) if version else None,
            "engineFallback": warning is not None, "engineWarning": warning}


def _times(values, name: str, limit: float) -> list[float]:
    if not isinstance(values, list) or len(values) > MAX_EVENTS:
        raise Rejected(f"its {name} times are missing")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise Rejected(f"its {name} times are damaged")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise Rejected(f"its {name} times are out of order")
    if values and (values[0] < 0 or values[-1] > limit):
        raise Rejected(f"its {name} times don't fit this song's length")
    return [float(v) for v in values]


def _ascii(name: str) -> str:
    return name.strip().replace("♯", "#").replace("♭", "b")


def _chords(values, limit: float) -> list[dict]:
    if not isinstance(values, list) or not values or len(values) > MAX_EVENTS:
        raise Rejected("its chords are missing")
    out: list[dict] = []
    for c in values:
        if not isinstance(c, dict) or not isinstance(c.get("chord"), str) or len(c["chord"]) > 24:
            raise Rejected("its chords are damaged")
        span = _times([c.get("start")], "chord", limit) + _times([c.get("end")], "chord", limit)
        if span[1] <= span[0] or (out and span[0] < out[-1]["end"] - OVERLAP):
            raise Rejected("its chord times are out of order")
        out.append({"chord": _ascii(c["chord"]), "start": span[0], "end": span[1]})
    if not any(parse_chord_symbol(c["chord"]) for c in out):
        raise Rejected("its chords are damaged")
    return out


def check(saved: Saved, seconds: float) -> dict:
    """The saved chords, beats, meter, tempo and key, or Rejected with the reason. `seconds` is the length of the real audio."""
    from services.sheet_generation import _key_signature

    try:
        data = json.loads(saved.raw) if len(saved.raw) <= MAX_SAVED_BYTES else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise Rejected("it is damaged")

    known = data.get("fileHash")
    if known:
        if known != saved.file_hash:
            raise Rejected("it belongs to a different file")
    elif not saved.current_song:
        raise Rejected("it was saved before the app could tell files apart")

    length = data.get("durationSeconds")
    if isinstance(length, (int, float)) and math.isfinite(length) and abs(length - seconds) > LENGTH_SLACK:
        raise Rejected("its length doesn't match this file")

    limit = seconds + END_SLACK
    chords = _chords(data.get("chordTimeline"), limit)
    beats = _times(data.get("beats"), "beat", limit)
    if len(beats) < 2:
        raise Rejected("it has no beat times")
    downbeats = _times(data.get("downbeats") or [], "bar", limit)

    bpm = data.get("bpm")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 20 <= bpm <= 400:
        raise Rejected("it has no usable tempo")
    per_bar = data.get("beatsPerBar")
    if per_bar is None:
        top = str(data.get("timeSignature") or "").split("/")[0]
        per_bar = int(top) if top.isdigit() else 4
    if isinstance(per_bar, bool) or not isinstance(per_bar, int) or not 1 <= per_bar <= 12:
        raise Rejected("its time signature is damaged")
    key = data.get("key")
    if not isinstance(key, str) or len(key) > 24 or _key_signature(_ascii(key)) is None:
        raise Rejected("its key is damaged")

    engine, version = data.get("engine"), data.get("engineVersion")
    return {
        "chordTimeline": chords, "beats": beats, "downbeats": downbeats, "bpm": float(bpm), "beatsPerBar": per_bar, "key": _ascii(key),
        "engine": engine if engine in ENGINES else None,  # older songs don't say, and that is shown as unknown
        "engineVersion": version[:24] if isinstance(version, str) else None,
        "engineFallback": data.get("engineFallback") is True,
        "engineWarning": None,
    }


def for_sheet(wav_path: str, saved: Optional[Saved], v2: Callable[..., dict]) -> tuple[dict, dict]:
    """(analysis, what the sheet result says about it). Uses the saved analysis when it checks out, else analyses the song."""
    import soundfile as sf

    note = None
    if saved is not None:
        try:
            analysis = check(saved, float(sf.info(wav_path).duration))
            return analysis, _about(analysis, True, None)
        except Rejected as e:
            note = f"Your saved analysis wasn't used because {e}. The song was analysed again."
            logger.info("Saved analysis rejected: %s", e)
    analysis = run(wav_path, lambda _stage, _pct: None, v2)
    return analysis, _about(analysis, False, note)


def _about(analysis: dict, reused: bool, note: Optional[str]) -> dict:
    fields = ("engine", "engineVersion", "engineFallback", "engineWarning")
    return {**{k: analysis.get(k) for k in fields}, "analysisReused": reused, "analysisNote": note}
