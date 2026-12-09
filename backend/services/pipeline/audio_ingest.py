"""
Ingestion: every input source -> one float32 PCM format.

Four sources, two shapes:

  * Finished audio, a local file upload or a link (YouTube, Instagram, TikTok, a
    direct media URL). It is decoded once, whole, by the pipeline's own FFmpeg stage
    (ffmpeg_stage.extract_wav), so timestamps match the job results exactly. Links go
    through services/media_fetch first, which keeps its SSRF checks, its one-fetch-
    at-a-time slot and its yt-dlp extractor allow-list. Nothing here shells out with a
    user URL.
  * Live audio, a microphone or a captured browser tab. The browser sends small PCM
    blocks (an AudioWorklet posts 128-sample frames; the page batches them). The
    server cannot tell a microphone from a tab: the browser chose the source
    (getUserMedia vs getDisplayMedia), the server only sees samples. LiveAudioBuffer
    keeps the newest few seconds in a ring buffer at the browser's own rate and
    resamples only the window a tracker asks for, so no block-edge artifacts are
    introduced by resampling 128-sample pieces one by one.

Rates: 44.1 kHz float32 (what Demucs was trained on; transients/stems) and 22.05 kHz
mono (CQT/chroma, see dsp_pipeline.ANALYSIS_SR).

Not done here, on purpose: streaming a link's audio before the download finishes.
The full analysis needs the whole file (Demucs, beat tracking), so streaming would
only help a live preview; that belongs with the WebSocket endpoint (phase 3).
"""

import logging
import os
import threading
from dataclasses import dataclass, field
from math import gcd
from typing import Literal, Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import errors
from .errors import PipelineError
from .ffmpeg_stage import extract_wav

logger = logging.getLogger(__name__)

SourceType = Literal["local_file", "youtube_url", "microphone", "browser_tab"]
SOURCE_TYPES: tuple[str, ...] = ("local_file", "youtube_url", "microphone", "browser_tab")
LIVE_SOURCES: tuple[str, ...] = ("microphone", "browser_tab")

STEM_SR = 44100
ANALYSIS_SR = 22050

# Live input limits. Browsers run at 44.1 or 48 kHz; anything outside this range is a bug or abuse.
MIN_LIVE_SR = 8000
MAX_LIVE_SR = 192000
MAX_BLOCK_SECONDS = 1.0  # one push; the page sends ~20-50 ms batches
DEFAULT_CAPACITY_SECONDS = 12.0  # > the key tracker's 6 s anchor window, with room to spare
SAMPLE_FORMATS = ("f32", "s16")


@dataclass
class IngestedAudio:
    source_type: str
    file_name: str
    audio: np.ndarray  # float32, shape (samples, channels), at sample_rate
    sample_rate: int
    duration: float
    analysis_audio: np.ndarray  # float32 mono at analysis_sr
    analysis_sr: int = ANALYSIS_SR
    wav_path: Optional[str] = None  # the 44.1 kHz WAV FFmpeg wrote (for Demucs)
    warnings: list[str] = field(default_factory=list)

    @property
    def mono(self) -> np.ndarray:
        return to_mono(self.audio)


# ── helpers ──────────────────────────────────────────────────────────────

def to_mono(audio: np.ndarray) -> np.ndarray:
    """(n,), (n, ch) -> (n,) float32. Channels are averaged (not summed) so the level stays the same."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        return a
    if a.ndim != 2:
        raise ValueError("audio must be 1-D or (samples, channels)")
    return a.mean(axis=1, dtype=np.float32)


def resample(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Polyphase resampling (exact rational ratio, e.g. 48000 -> 44100 is 147/160)."""
    y = np.asarray(y, dtype=np.float32)
    if sr_from == sr_to or y.size == 0:
        return y
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(y, int(sr_to) // g, int(sr_from) // g, axis=0).astype(np.float32)


def decode_pcm_block(data: bytes, *, sample_format: str = "f32", channels: int = 1) -> np.ndarray:
    """
    Raw little-endian PCM bytes from the browser -> float32 mono in [-1, 1].
    f32 is what an AudioWorklet produces; s16 halves the upload size.
    """
    if sample_format not in SAMPLE_FORMATS:
        raise PipelineError(errors.LIVE_FORMAT_INVALID, "Unsupported audio format from the browser.")
    if channels < 1 or channels > 8:
        raise PipelineError(errors.LIVE_FORMAT_INVALID, "Unsupported channel count from the browser.")
    dtype = np.dtype("<f4") if sample_format == "f32" else np.dtype("<i2")
    frame_bytes = dtype.itemsize * channels
    if len(data) % frame_bytes:
        raise PipelineError(errors.LIVE_FORMAT_INVALID, "A live audio block had a partial sample.")
    raw = np.frombuffer(data, dtype=dtype)
    y = raw.astype(np.float32) / 32768.0 if sample_format == "s16" else raw.astype(np.float32)
    if channels > 1:
        y = y.reshape(-1, channels).mean(axis=1)
    return _sanitize(y)


def _sanitize(y: np.ndarray) -> np.ndarray:
    """NaN/inf (a broken worklet) become silence; out-of-range samples are clipped."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(y, -1.0, 1.0)


# ── finished audio: files and links ─────────────────────────────────────

def ingest_file(input_path: str, workdir: str, *, file_name: Optional[str] = None,
                source_type: str = "local_file", min_seconds: float = 1.0, max_seconds: float = 900.0,
                timeout_seconds: float = 180.0) -> IngestedAudio:
    """Any audio/video file -> IngestedAudio (FFmpeg decode, then float32 at both rates)."""
    if source_type not in ("local_file", "youtube_url"):
        raise ValueError(f"ingest_file cannot take a {source_type!r} source")
    os.makedirs(workdir, exist_ok=True)
    extracted = extract_wav(input_path, workdir, sample_rate=STEM_SR, timeout_seconds=timeout_seconds,
                            min_seconds=min_seconds, max_seconds=max_seconds)
    audio, sr = sf.read(extracted.wav_path, dtype="float32", always_2d=True)
    warnings = []
    container = extracted.container_duration
    if container is not None and abs(container - extracted.duration) > 0.5:
        warnings.append(f"Decoded audio is {extracted.duration:.2f} s but the file reports {container:.2f} s; "
                        "timestamps follow the decoded audio.")
    return IngestedAudio(
        source_type=source_type,
        file_name=file_name or os.path.basename(input_path),
        audio=audio,
        sample_rate=int(sr),
        duration=extracted.duration,
        analysis_audio=resample(to_mono(audio), int(sr), ANALYSIS_SR),
        wav_path=extracted.wav_path,
        warnings=warnings,
    )


def ingest_url(url: str, workdir: str, *, client_key: str = "global", min_seconds: float = 1.0,
               max_seconds: float = 900.0, timeout_seconds: float = 180.0) -> IngestedAudio:
    """
    A YouTube / social / direct media link -> IngestedAudio. The download goes through
    media_fetch (validation, private-address refusal, rate slot, cleanup on failure);
    its file is deleted here once decoded.
    """
    from services.media_fetch import MediaFetchError, fetch_media  # imported late: pulls in yt-dlp

    try:
        local_path, display_name = fetch_media(url, client_key=client_key)
    except MediaFetchError as e:
        # media_fetch's messages are already written for users (no paths or tracebacks).
        raise PipelineError(errors.MEDIA_FETCH_FAILED, str(e))
    try:
        return ingest_file(local_path, workdir, file_name=display_name, source_type="youtube_url",
                           min_seconds=min_seconds, max_seconds=max_seconds, timeout_seconds=timeout_seconds)
    finally:
        try:
            os.remove(local_path)
        except OSError:
            pass


# ── live audio: microphone and browser tab ──────────────────────────────

class LiveAudioBuffer:
    """
    Ring buffer of the newest `capacity_seconds` of a live stream, at the browser's
    sample rate. Thread-safe: a WebSocket reader pushes while a tracker reads.

    Time is counted in samples received since the stream started, so every window a
    tracker reads has an exact start time on the stream's own clock (what the
    frontend's AudioContext.currentTime is compared against).
    """

    def __init__(self, sample_rate: int, *, source_type: str = "microphone",
                 capacity_seconds: float = DEFAULT_CAPACITY_SECONDS):
        if source_type not in LIVE_SOURCES:
            raise ValueError(f"live source must be one of {LIVE_SOURCES}, not {source_type!r}")
        if not MIN_LIVE_SR <= int(sample_rate) <= MAX_LIVE_SR:
            raise PipelineError(errors.LIVE_FORMAT_INVALID, f"Unsupported sample rate {sample_rate} Hz.")
        self.sample_rate = int(sample_rate)
        self.source_type = source_type
        self.capacity = int(round(capacity_seconds * self.sample_rate))
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._total = 0  # samples ever pushed
        self._lock = threading.Lock()

    @property
    def total_samples(self) -> int:
        return self._total

    @property
    def time(self) -> float:
        """Seconds of audio received so far (the stream clock)."""
        return self._total / self.sample_rate

    def push(self, block, *, sample_format: str = "f32", channels: int = 1) -> int:
        """Appends one block (float array, or raw bytes as decode_pcm_block takes). Returns samples added."""
        y = decode_pcm_block(bytes(block), sample_format=sample_format, channels=channels) \
            if isinstance(block, (bytes, bytearray, memoryview)) else _sanitize(to_mono(np.asarray(block)))
        if y.size > MAX_BLOCK_SECONDS * self.sample_rate:
            raise PipelineError(errors.LIVE_FORMAT_INVALID, "A live audio block was longer than one second.")
        if y.size == 0:
            return 0
        with self._lock:
            start = self._total % self.capacity
            first = min(y.size, self.capacity - start)
            self._buf[start:start + first] = y[:first]
            if first < y.size:
                self._buf[:y.size - first] = y[first:]
            self._total += y.size
        return int(y.size)

    def latest(self, seconds: float, *, sr: Optional[int] = None) -> tuple[np.ndarray, float]:
        """
        The newest `seconds` (fewer at the stream's start), oldest sample first, resampled
        to `sr` (default: the stream's own rate). Returns (samples, start_time_seconds).
        """
        n = int(round(min(seconds * self.sample_rate, self.capacity)))
        with self._lock:
            n = min(n, self._total)
            end = self._total % self.capacity
            if n == 0:
                window = np.zeros(0, dtype=np.float32)
            elif n <= end:
                window = self._buf[end - n:end].copy()
            else:
                window = np.concatenate([self._buf[self.capacity - (n - end):], self._buf[:end]])
            start_time = (self._total - n) / self.sample_rate
        if sr is not None and sr != self.sample_rate:
            window = resample(window, self.sample_rate, sr)
        return window, start_time
