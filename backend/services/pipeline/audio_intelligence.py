"""
Audio intelligence: recording diagnostics and word-level lyrics for the timeline.

Diagnostics (no model, a few hundred ms per song)
  clipping_ratio      share of samples in runs of 3+ full-scale samples (preprocess.clipped_fraction)
  estimated_snr_db    per frame, the noise floor is read from the quietest fifth of the spectrum
                      (80 Hz-10 kHz): music is sparse across frequency (harmonics with gaps between
                      them), broadband noise is not. SNR = median over sounding frames of
                      (frame power - floor power) / floor power. Dense mixes read somewhat low.
  tuning_hz           the recording's reference A (from the DSP features when given)
  percussive_ratio    percussive / total energy after HPSS (strummed guitar is percussive too)
  kick_share          percussive energy under 120 Hz / total: a kick drum's signature
  is_acoustic_solo    no drum kit and no bass instrument: kick_share and the energy under 80 Hz
                      both small (a heuristic; a voice + guitar recording counts as solo)
  strictness          1.0 for a clean recording, up to MAX_STRICTNESS for noisy or clipped
                      ones: chord_engine.decode scales its passing-chord evidence thresholds
                      by it (a longer, harder-attacked span is needed before a short chord is
                      believed), so noise does not turn into extra chords.

The music is never denoised (no noisereduce / DeepFilterNet): spectral gating smears attacks
and removes quiet chord tones, which costs more chord accuracy than the noise does. Noise is
handled by asking for stronger evidence instead.

Lyrics (optional; faster-whisper, MIT licence; `pip install faster-whisper`)
  Run on the isolated vocal stem only, never on the mix (instruments make Whisper invent
  words). word_timestamps=True and vad_filter=True; known silence hallucinations and words
  sung where the vocal stem is silent are dropped (lyrics_transcribe helpers). The model is
  loaded on first use and kept: LYRICS_FW_MODEL (default "small"), int8 on CPU unless
  LYRICS_FW_DEVICE / LYRICS_FW_COMPUTE say otherwise.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from services import license_guard, public_mode

logger = logging.getLogger(__name__)

DIAG_SECONDS = 90.0  # diagnostics look at (at most) this much audio, spread over the song
HPSS_SECONDS = 20.0  # the drum share needs less; HPSS over 90 s held up the first timeline chunk ~3 s
CLEAN_SNR_DB = 30.0  # at or above this the recording counts as clean
NOISY_SNR_DB = 12.0  # at or below this: maximum strictness
CLIP_WARN = 0.001  # 0.1 % of samples in clipped runs
MAX_STRICTNESS = 1.4
SOLO_KICK_MAX = 0.01  # percussive energy under 120 Hz, share of all energy
SOLO_LOW_SHARE_MAX = 0.08  # share of energy below 80 Hz
FLOOR_PERCENTILE = 20
EXP_P20 = -np.log(0.8)  # 20th percentile of exponentially distributed (noise) power / its mean
SILENCE_DB = -60.0
ASR_RATE = 16000


class LyricsUnavailable(Exception):
    """faster-whisper is not installed, or there is no vocal stem to transcribe."""


@dataclass
class AudioDiagnostics:
    clipping_ratio: float
    estimated_snr_db: Optional[float]
    tuning_hz: float
    percussive_ratio: float
    kick_share: float
    is_acoustic_solo: bool
    strictness: float
    quality: str  # "clean" | "noisy" | "clipped" | "noisy_clipped"
    warnings: list[str] = field(default_factory=list)

    @property
    def mix_type(self) -> str:
        return "acoustic_solo" if self.is_acoustic_solo else "full_mix"

    def to_dict(self) -> dict:
        return {**asdict(self), "mix_type": self.mix_type}


def _excerpt(mono: np.ndarray, sr: int, seconds: float = DIAG_SECONDS) -> np.ndarray:
    """Up to `seconds` of audio: three evenly spread parts of a long song (intro, middle, end)."""
    n = int(seconds * sr)
    if mono.size <= n:
        return mono
    part = n // 3
    starts = np.linspace(0, mono.size - part, 3).astype(int)
    return np.concatenate([mono[s:s + part] for s in starts])


def snr_db(mono: np.ndarray, sr: int, S: Optional[np.ndarray] = None) -> Optional[float]:
    import librosa

    if S is None:
        S = np.abs(librosa.stft(mono, n_fft=2048, hop_length=512))
    power = S ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    band = power[(freqs >= 80) & (freqs <= 10000)]
    total = band.sum(axis=0)
    sounding = total > max(float(total.max()), 1e-20) * 10 ** (SILENCE_DB / 10)
    if sounding.sum() < 20:
        return None
    floor = np.percentile(band[:, sounding], FLOOR_PERCENTILE, axis=0) / EXP_P20 * band.shape[0]
    signal = np.maximum(total[sounding] - floor, 1e-20)
    return round(float(np.median(10 * np.log10(signal / np.maximum(floor, 1e-20)))), 1)


def strictness_for(snr: Optional[float], clipping: float) -> float:
    """1.0 (clean) .. MAX_STRICTNESS: linear in SNR between CLEAN_SNR_DB and NOISY_SNR_DB, plus clipping."""
    s = 1.0
    if snr is not None and snr < CLEAN_SNR_DB:
        s += (MAX_STRICTNESS - 1.0) * min(1.0, (CLEAN_SNR_DB - snr) / (CLEAN_SNR_DB - NOISY_SNR_DB))
    if clipping >= CLIP_WARN:
        s += 0.1
    return round(min(MAX_STRICTNESS, s), 2)


def diagnose(mono: np.ndarray, sr: int, *, features=None, stereo: Optional[np.ndarray] = None) -> AudioDiagnostics:
    """Diagnostics for a mono signal (`stereo`, (n, ch), for the clipping count if available)."""
    import librosa

    from .preprocess import clipped_fraction

    mono = np.asarray(mono, dtype=np.float32)
    raw = stereo if stereo is not None else mono[:, None]
    clipping = float(clipped_fraction(np.asarray(raw, dtype=np.float32)))
    y = _excerpt(mono, sr)
    if y.size < sr // 2 or float(np.abs(y).max()) <= 1e-6:
        return AudioDiagnostics(clipping, None, 440.0, 0.0, 0.0, False, 1.0, "clean", ["Too little sound to diagnose."])

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    snr = snr_db(y, sr, S)
    if features is not None:
        tuning_hz = float(features.tuning_hz)
    else:
        tuning_hz = 440.0 * 2 ** (float(librosa.estimate_tuning(y=y, sr=sr)) / 12)

    short = _excerpt(y, sr, HPSS_SECONDS)
    H, P = librosa.decompose.hpss(S if short is y else np.abs(librosa.stft(short, n_fft=2048, hop_length=512)))
    total = float((H ** 2).sum() + (P ** 2).sum()) or 1.0
    perc = float((P ** 2).sum()) / total
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    kick = float((P[freqs < 120] ** 2).sum()) / total
    power = (S ** 2).sum(axis=1)
    low_share = float(power[freqs < 80].sum() / max(power.sum(), 1e-12))
    solo = kick <= SOLO_KICK_MAX and low_share <= SOLO_LOW_SHARE_MAX

    noisy = snr is not None and snr < CLEAN_SNR_DB
    clipped = clipping >= CLIP_WARN
    quality = {(False, False): "clean", (True, False): "noisy", (False, True): "clipped",
               (True, True): "noisy_clipped"}[(noisy, clipped)]
    warnings = []
    if clipped:
        warnings.append(f"{clipping:.2%} of the samples are clipped; chord detection asks for stronger evidence.")
    if noisy:
        warnings.append(f"The recording is noisy (about {snr:.0f} dB SNR); short chords need clearer attacks to count.")
    return AudioDiagnostics(round(clipping, 5), snr, round(tuning_hz, 2), round(perc, 3), round(kick, 4), solo,
                            strictness_for(snr, clipping), quality, warnings)


# ── lyrics ───────────────────────────────────────────────────────────────

_model = None
_model_lock = threading.Lock()


def faster_whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def _load_model():
    global _model
    with _model_lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise LyricsUnavailable("Lyrics need faster-whisper: pip install faster-whisper") from e
            size = os.environ.get("LYRICS_FW_MODEL", "small").strip() or "small"
            device = os.environ.get("LYRICS_FW_DEVICE", "cpu").strip() or "cpu"
            compute = os.environ.get("LYRICS_FW_COMPUTE", "int8").strip() or "int8"
            if license_guard.safe_mode() and size not in license_guard.WHISPER_SIZES:
                logger.warning("Commercial safe mode: LYRICS_FW_MODEL=%s is not an official Whisper size; using small", size)
                size = "small"
            logger.info("Loading faster-whisper %s (%s, %s)", size, device, compute)
            _model = WhisperModel(size, device=device, compute_type=compute)
    return _model


def _to_16k(mono: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    if sr == ASR_RATE:
        return mono.astype(np.float32)
    g = int(np.gcd(ASR_RATE, sr))
    return resample_poly(mono, ASR_RATE // g, sr // g).astype(np.float32)


def words_from_segments(segments, vocals: np.ndarray, sr: int) -> list[dict]:
    """faster-whisper segments -> [{word, start, end, probability}], hallucinations and unvoiced words dropped."""
    from services.lyrics_transcribe import is_hallucination, voiced_words

    words = []
    for seg in segments:
        if is_hallucination(getattr(seg, "text", "") or ""):
            continue
        for w in getattr(seg, "words", None) or []:
            text = (w.word or "").strip()
            if not text or w.start is None:
                continue
            end = w.end if w.end is not None else w.start + 0.3
            words.append({"word": text, "start": round(float(w.start), 3),
                          "end": round(float(max(end, w.start + 0.05)), 3),
                          "probability": round(float(getattr(w, "probability", 0.0) or 0.0), 3)})
    return voiced_words(words, vocals, rate=sr)


def transcribe_vocals(vocals: np.ndarray, sr: int, *, language: Optional[str] = None) -> tuple[list[dict], Optional[str]]:
    """
    Words with timestamps from an isolated vocal stem (mono or (n, ch)): ([{word, start, end,
    probability}], detected language). Raises LyricsUnavailable without faster-whisper.
    """
    if public_mode.on():
        raise LyricsUnavailable(public_mode.LYRICS_OFF)
    mono = np.asarray(vocals, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1) if mono.shape[1] <= 2 else mono.mean(axis=0)
    if mono.size == 0 or float(np.abs(mono).max()) <= 1e-5:
        return [], None
    model = _load_model()
    lang = language if language and language.lower() not in ("auto", "none") else None
    segments, info = model.transcribe(_to_16k(mono, sr), language=lang, word_timestamps=True, vad_filter=True,
                                      condition_on_previous_text=False, beam_size=5)
    words = words_from_segments(list(segments), mono, sr)
    return words, getattr(info, "language", None)
