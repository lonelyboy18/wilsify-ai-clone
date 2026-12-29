"""
The wavo engine: same input and same result dictionary as services.analysis_engine.analyze.

    WAV -> features.log_vqt -> Wavo network in overlapping 24 s windows -> decode.py -> result

No stem separation. If the model file or onnxruntime is missing, ModelUnavailable is raised and
song_analysis.run falls back to v2 with a warning in the result.
"""
import os
import threading
from typing import Callable, Optional

import numpy as np

from services import analysis_engine as v2
from services.wavo import decode, features

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(HERE, "..", "..", "..", "ml_training", "artifacts")
# The first one that is there. 1.1 also learned from real guitar, 1.2 from more sevenths, sus, add9 and quick chords.
MODELS = ("wavo_1_2.wavo", "wavo_1_1.wavo", "wavo_1_0.wavo")
WINDOW = 1024  # frames, 23.8 s
OVERLAP = 128
_lock = threading.Lock()
_sessions: dict = {}


class ModelUnavailable(RuntimeError):
    """The network can't be loaded on this machine."""


def model_path() -> str:
    if named := os.environ.get("WAVO_MODEL"):
        return os.path.abspath(named)
    paths = [os.path.abspath(os.path.join(ARTIFACTS, name)) for name in MODELS]
    return next((p for p in paths if os.path.isfile(p)), paths[0])


def model_version() -> str:
    """"1.2" for wavo_1_2.wavo; the file's own name for a model chosen with WAVO_MODEL."""
    stem = os.path.splitext(os.path.basename(model_path()))[0]
    return stem[5:].replace("_", ".") if stem.startswith("wavo_") else stem


def available() -> bool:
    try:
        _session()
        return True
    except ModelUnavailable:
        return False


def _session():
    path = model_path()
    with _lock:
        if path not in _sessions:
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise ModelUnavailable("onnxruntime is not installed") from e
            if not os.path.isfile(path):
                raise ModelUnavailable(f"model file not found: {path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get("WAVO_THREADS", "0"))
            try:
                _sessions[path] = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            except Exception as e:
                raise ModelUnavailable(f"could not load {path}: {e}") from e
        return _sessions[path]


def _log_softmax(x: np.ndarray) -> np.ndarray:
    return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)


def run_network(stored: np.ndarray) -> dict[str, np.ndarray]:
    """uint8 spectrogram (N_STORE, frames) -> per-frame log-probabilities / logits, plus "key" (24,) and "meter" (3,)."""
    sess = _session()
    x = features.model_input(stored)
    n = x.shape[1]
    names = [o.name for o in sess.get_outputs()]
    step = WINDOW - OVERLAP
    starts = [0] if n <= WINDOW else list(range(0, n - WINDOW, step)) + [n - WINDOW]
    total: dict[str, np.ndarray] = {}
    weight = np.zeros(n, np.float32)
    clip: dict[str, np.ndarray] = {}  # heads that give one answer per window
    seen = 0
    ramp = np.minimum(1.0, (np.arange(WINDOW) + 1) / OVERLAP).astype(np.float32)
    window = np.minimum(ramp, ramp[::-1]) + 1e-3
    for s in starts:
        chunk = x[:, s: s + WINDOW]
        real = chunk.shape[1]
        if real < WINDOW:  # short clip: only pad to an even length
            chunk = np.pad(chunk, ((0, 0), (0, max(32 - real, real % 2))))
        out = dict(zip(names, sess.run(names, {"x": chunk[None]})))
        for k in ("key", "meter"):
            clip[k] = clip.get(k, 0) + real * _log_softmax(out.pop(k)[0].astype(np.float64))
        seen += real
        w = window[:real] if len(starts) > 1 else np.ones(real, np.float32)
        weight[s: s + real] += w
        for k, v in out.items():
            v = v[0, :real]
            if v.shape[-1] > 1:
                v = _log_softmax(v)
            total.setdefault(k, np.zeros((n, v.shape[-1]), np.float32))[s: s + real] += w[:, None] * v
    for k in total:
        total[k] /= weight[:, None]
    for k, v in clip.items():
        total[k] = _log_softmax(v / seen)
    return total


def _label(root: int, quality: int, bass: int) -> str:
    name = v2.NOTE_NAMES[root] + decode.QUALITY_SUFFIX[quality]
    return name if bass == root else f"{name}/{v2.NOTE_NAMES[bass]}"


def _timeline(segs: list[dict], tonic: int, mode: str, duration: float, beat_seconds: float) -> list[dict]:
    out: list[dict] = []
    for i, seg in enumerate(segs):
        if seg["state"] == decode.NO_CHORD:
            continue
        start, end = seg["start"] / features.FPS, min(duration, seg["end"] / features.FPS)
        if i == len(segs) - 1:
            end = duration
        if end - start < 0.05:
            continue
        spell = lambda r, q, b: v2._spell_chord_for_key(_label(r, q, b), tonic, mode)  # noqa: E731
        sym = spell(*divmod(seg["state"], 10), seg["bass"])
        options = [{"chord": spell(*divmod(k, 10), k // 10), "percent": round(100 * p)} for k, p in seg["options"]]
        options[0]["chord"] = sym
        if out and out[-1]["chord"] == sym and start - out[-1]["end"] < 0.05:
            out[-1]["end"] = round(end, 3)
            continue
        out.append({"chord": sym, "start": round(start, 3), "end": round(end, 3),
                    "confidence": round(seg["confidence"], 2), "alternative": options[1]["chord"],
                    "options": options, "role": "main", "passing": False})
    for i, seg in enumerate(out):  # shorter than about a beat, between two other chords
        before, after = out[i - 1]["chord"] if i else None, out[i + 1]["chord"] if i + 1 < len(out) else None
        if before and after and seg["end"] - seg["start"] < 1.25 * beat_seconds:
            longer = max(out[i - 1]["end"] - out[i - 1]["start"], out[i + 1]["end"] - out[i + 1]["start"])
            if longer > 1.8 * (seg["end"] - seg["start"]):
                same = v2.triad_of(before) == v2.triad_of(seg["chord"]) or v2.triad_of(after) == v2.triad_of(seg["chord"])
                seg["role"], seg["passing"] = "filler" if same else "passing", True
    if out and out[0]["start"] < 0.35:
        out[0]["start"] = 0.0
    return out


def analyze_from_array(y: np.ndarray, sr: int, progress: Optional[Callable[[str, int], None]] = None) -> dict:
    report = progress or v2._noop_progress
    _session()  # fail before doing any work if the model isn't there
    y = np.asarray(y, dtype=np.float32)
    if sr != features.SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=features.SR, res_type="soxr_mq")
    duration = len(y) / features.SR
    if duration < v2.MIN_DURATION_SECONDS:
        raise v2.AnalysisInputError("That clip is too short to analyze — please use at least a few seconds of audio.")
    if float(np.max(np.abs(y))) < 1e-4:
        raise v2.AnalysisInputError("That file appears to be silent — no musical content was found to analyze.")

    report("chroma", 30)
    _, stored = features.log_vqt(y)
    report("chords", 60)
    net = run_network(stored)

    report("key", 80)
    emit = decode.chord_logp(net["root"], net["quality"])
    if net["root"][:, 12].mean() > np.log(0.97):
        raise v2.AnalysisInputError("No pitched musical content was found in that file.")
    tonic, mode, confidence, scores = decode.pick_key(net["key"], emit, decode.DEFAULTS["key_head"])
    key_name, _, scale = v2._key_label(tonic, mode)
    order = np.argsort(scores)[::-1]
    alternatives = [{"key": v2._key_label(int(k) % 12, "major" if k < 12 else "minor")[0], "score": round(float(scores[k]), 3)}
                    for k in order[1:3]]
    key = {"key": key_name, "mode": mode, "scale": scale, "keyConfidence": round(confidence, 2), "keyAlternatives": alternatives}

    report("beats", 88)
    beats = decode.track_beats(net["beat"][:, 0], features.FPS)
    bpm = decode.tempo_of(beats) or 100.0
    per_bar, starts = decode.track_downbeats(net["downbeat"][:, 0], beats, features.FPS, net["meter"])
    meter = {4: "4/4", 3: "3/4", 2: "6/8"}[per_bar]
    prob = 1 / (1 + np.exp(-net["beat"][:, 0]))
    at = np.clip(np.round(beats * features.FPS).astype(int), 0, len(prob) - 1)
    pulse = float(prob[at].mean()) if len(at) else 0.0

    report("meter", 94)
    segs = decode.decode_chords(net["root"], net["quality"], net["bass"], net["change"][:, 0], tonic, mode, features.FPS, beats=beats)
    timeline = _timeline(segs, tonic, mode, duration, 60.0 / bpm)
    fingerstyle = {"detected": False, "patternName": "", "startTime": 0.0, "endTime": 0.0, "notes": []}
    ref = v2._run_offline_symbolic_referee(timeline, key, tonic, float(bpm), meter, fingerstyle, v2._load_learned_harmony_rules(),
                                           source="wavo")
    card = {"verifiedKey": key_name, "verifiedTimeSignature": meter, "aiSummary": ref["ai_summary"],
            "strummingOrPickingPattern": ref["strumming_or_picking_pattern"], "capoRecommendation": ref["capo_recommendation"],
            "playingTips": ref["playing_tips"], "source": "wavo", "learnedRulesApplied": 0}
    return {
        **key,
        "bpm": round(float(bpm), 1),
        "bpmStatus": "detected" if pulse >= 0.4 else "estimated",
        "beats": [round(float(t), 3) for t in beats],
        "downbeats": [round(float(beats[i]), 3) for i in starts],
        "beatsPerBar": per_bar,
        "timeSignature": meter,
        "timeSignatureStatus": "detected" if pulse >= 0.4 else "estimated",
        "durationSeconds": round(duration, 2),
        "duration": v2._format_duration(duration),
        "chordProgression": [s["chord"] for s in timeline],
        "chordTimeline": timeline,
        "chordVocabulary": "major/minor triads, sevenths, sus2, sus4, add9, dim, aug, and slash chords",
        "lowConfidenceThreshold": v2.LOW_CONFIDENCE,
        "lowConfidenceSegments": sum(1 for s in timeline if s["confidence"] < v2.LOW_CONFIDENCE),
        "analysisVersion": 2,
        "engine": "wavo",
        "stretchRatio": 1.0,
        "adaptiveSlowdown": {"applied": False, "stretchRatio": 1.0, "originalBpm": round(float(bpm), 1), "targetBpm": 90.0},
        "fingerstyleIntro": fingerstyle,
        "aiSummary": ref["ai_summary"],
        "strummingOrPickingPattern": ref["strumming_or_picking_pattern"],
        "capoRecommendation": ref["capo_recommendation"],
        "playingTips": ref["playing_tips"],
        "wilsifyAi": card,
        "wilsifyAiInsights": card,
    }


def analyze(wav_path: str, progress: Optional[Callable[[str, int], None]] = None) -> dict:
    import librosa
    _session()
    (progress or v2._noop_progress)("decoding", 10)
    y, sr = librosa.load(wav_path, sr=features.SR, mono=True, res_type="soxr_mq")
    return analyze_from_array(y, sr, progress)
