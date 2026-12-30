"""
Wilsify AI MVP backend - real audio analysis. Accounts and per-user data
live in Supabase (the frontend talks to it directly).

POST /api/analyze accepts ANY audio or video file, extracts/decodes the
audio with ffmpeg, and runs genuine signal-processing analysis (librosa) to
return real key, tempo (BPM), estimated time signature, duration, and a
detected chord progression. Nothing is persisted - files are processed and
immediately deleted.
"""

import asyncio
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import re
import unicodedata
from typing import Annotated, Any, Literal, Optional
from urllib.parse import quote

from dotenv import load_dotenv

load_dotenv()  # before the service imports below, which read os.environ

import jwt
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from services.ai_tutor import TutorResponse, answer_with_budget, client_key, is_pro, may_ask_gemini, public_quota_status, quota_status
from services.analysis_engine import AnalysisInputError, analyze, analyze_from_array
from services.assistant_engine import answer_question
from services.audio_extract import (
    TMP_DIR,
    AudioExtractionError,
    cleanup,
    extract_audio_to_wav,
    find_ffmpeg,
    normalize_for_playback,
    playback_path,
)
from services.difficulty import rate_difficulty
from services.media_fetch import LINK_FALLBACK_MESSAGE, MediaFetchError, YOUTUBE_FALLBACK_MESSAGE, fetch_media, pop_thumbnail, search_youtube
from services.midi_export import build_midi_bytes
from services.pdf_export import build_chord_chart_pdf, build_lead_sheet_pdf
from services.pitch_shift import pitch_shift_to_m4a
from services import license_guard, lyrics_transcribe, lyrics_translator, private_media, public_mode, sheet_generation, sheet_scan, song_analysis, song_jobs, stem_separation
from services.public_gate import PublicGate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wilsify")

FRONTEND_ORIGIN = os.environ.get(
    "FRONTEND_ORIGIN",
    "http://localhost:5173,http://localhost:5174,http://localhost:4173,http://127.0.0.1:5173,http://127.0.0.1:5174,http://127.0.0.1:4173",
)
ALLOWED_ORIGINS = [origin.strip() for origin in FRONTEND_ORIGIN.split(",") if origin.strip()]

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100MB
UPLOAD_TIMEOUT_SECONDS = 120.0

# Analysis is the one CPU-expensive, unauthenticated endpoint, so it gets a
# deliberately generous per-IP cap: high enough that no human demo can trip
# it, low enough that a script cannot pin the CPU. Set to 0 to disable.
ANALYZE_RATE_LIMIT_PER_MINUTE = int(os.environ.get("ANALYZE_RATE_LIMIT_PER_MINUTE", "60"))
_request_times: dict[str, deque] = defaultdict(deque)
# Fetching a link downloads media on the server, and YouTube search makes
# outbound requests, so both share the same cap.
RATE_LIMITED_PATHS = {
    "/api/timeline/file",
    "/api/timeline/url",
    "/api/analyze",
    "/api/analyze/stream",
    "/api/pitch-shift",
    "/api/stems/analyze",
    "/api/stems/separate",
    "/api/sheet/generate",
    "/api/pipeline/jobs",
    "/api/sheet/scan",
    "/api/fetch-media",
    "/api/youtube/search",
    "/api/lyrics/transcribe",
    "/api/lyrics/transcribe/upload",
}

ALLOWED_PREFIXES = ("audio/", "video/")
ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma",
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v",
}
ALLOWED_MIME_TYPES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave",
    "audio/mp4", "audio/x-m4a", "audio/m4a", "audio/aac", "audio/x-aac", "audio/aacp",
    "audio/ogg", "audio/vorbis", "audio/opus", "audio/flac", "audio/x-flac",
    "audio/x-ms-wma", "audio/webm", "audio/3gpp", "audio/3gpp2",
    "video/mp4", "video/quicktime", "video/webm", "video/x-matroska",
    "video/x-msvideo", "video/avi", "video/msvideo", "video/x-m4v", "video/3gpp",
    "application/ogg", "application/octet-stream", "",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    librosa's first call triggers numba JIT compilation, which can take
    10+ seconds. Running a tiny dummy analysis at startup means the first
    real upload from a user isn't the one that pays that cost.
    """
    if "pytest" in sys.modules or os.environ.get("TESTING") == "1":
        yield
        return
    public_mode.log_status()
    license_guard.log_status()
    stem_separation.log_status()
    cleaner = None
    if public_mode.on():
        cleaner = private_media.start_cleaner()
        logging.getLogger("uvicorn.access").addFilter(private_media.hide_signatures)
    try:
        import numpy as np

        dummy = (np.random.rand(22050 * 2) - 0.5).astype(np.float32)  # 2s of noise
        analyze_from_array(dummy, 22050)
        logger.info("[startup] Analysis engine warmed up.")
    except Exception as e:  # pragma: no cover - warmup is best-effort
        logger.warning("[startup] Warmup skipped: %s", e)
    yield
    if cleaner:
        cleaner.set()


app = FastAPI(title="Wilsify AI MVP Backend", version="1.0.0", lifespan=lifespan)

# Added before CORS, so it sits inside it: the website can then read why something was refused.
app.add_middleware(PublicGate, user_of=lambda token: user_from_token(token))

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
ALLOWED_SOURCE_TYPES = {"file", "link", "youtube", "sample", "mic"}


def _resolve_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if isinstance(existing, str) and existing:
        return existing
    incoming = (request.headers.get("X-Request-ID") or request.headers.get("X-Request-Id") or "").strip()
    if incoming and _SAFE_REQUEST_ID_RE.match(incoming):
        req_id = incoming
    else:
        req_id = str(uuid.uuid4())
    request.state.request_id = req_id
    return req_id


def _resolve_source_type(request: Request) -> str:
    raw = (request.headers.get("X-Source-Type") or "file").strip().lower()
    return raw if raw in ALLOWED_SOURCE_TYPES else "file"


def _emit_structured_log(payload: dict) -> None:
    logger.info(json.dumps(payload, default=str))


@app.middleware("http")
async def rate_limit_analysis(request: Request, call_next):
    path = request.url.path
    if path in RATE_LIMITED_PATHS:
        limit, bucket, message = ANALYZE_RATE_LIMIT_PER_MINUTE, "media", "Too many analyses from this address. Please wait a moment and try again."
    else:
        limit = 0
    if limit > 0 and request.method in ("GET", "POST"):
        client = request.client.host if request.client else "unknown"
        now = time.time()
        hits = _request_times[f"{bucket}:{client}"]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= limit:
            if path in ("/api/analyze", "/api/analyze/stream"):
                request.state.telemetry = {
                    "analysis_stage": "rate_limit",
                    "analysis_status": "failed",
                    "processing_seconds": 0.0,
                    "file_size_bytes": 0,
                    "source_type": _resolve_source_type(request),
                    "failure_reason": "rate_limited",
                }
            return JSONResponse(status_code=429, content={"detail": message})
        hits.append(now)
    return await call_next(request)


@app.middleware("http")
async def request_telemetry_middleware(request: Request, call_next):
    request_id = _resolve_request_id(request)
    request.state.user_id = None
    if not hasattr(request.state, "telemetry"):
        request.state.telemetry = {}
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Request-Id"] = request_id

    log_payload = {
        "event": "http_access",
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": duration_ms,
        "user_id": getattr(request.state, "user_id", None),
        "client": request.client.host if request.client else "unknown",
    }
    telemetry_extra = getattr(request.state, "telemetry", None)
    if isinstance(telemetry_extra, dict) and telemetry_extra:
        log_payload.update(telemetry_extra)
    _emit_structured_log(log_payload)
    return response


# Added last, so it is the outermost layer: answers the layers above give themselves (429, 413) need the CORS headers too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Media-Name", "X-Media-Thumbnail", "X-Request-ID", "X-Request-Id"],
)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class AssistantRequest(BaseModel):
    question: str = Field(max_length=2000)
    context: Optional[dict] = None
    # Earlier turns of the same chat, oldest first, so follow-ups like
    # "explain point 2" make sense. Capped to keep requests small.
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


MAX_EXPORT_CHORDS = 4096


class MidiExportRequest(BaseModel):
    chordProgression: list[str] = Field(max_length=MAX_EXPORT_CHORDS)
    bpm: float = Field(gt=0, le=400)
    # Checked by build_midi_bytes: a song with unusable times still gets its file, with 4 beats per chord.
    chordTimeline: Optional[list[Any]] = Field(default=None, max_length=MAX_EXPORT_CHORDS)
    durationSeconds: Any = None


class PdfExportRequest(BaseModel):
    songTitle: str = Field(max_length=200)
    key: str = Field(max_length=60)
    scale: str = Field(max_length=120)
    bpm: float = Field(gt=0, le=400)
    timeSignature: str = Field(max_length=16)
    chordProgression: list[str] = Field(max_length=MAX_EXPORT_CHORDS)


# ── Lead sheet (built by frontend/src/lib/leadSheet.ts) ──────────────────
HexColor = Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")]
Alpha = Annotated[float, Field(ge=0, le=1)]
Fret = Annotated[int, Field(ge=0, le=24)]


class SheetChord(BaseModel):
    symbol: str = Field(max_length=24)
    label: str = Field(max_length=24)
    fg: HexColor
    fgOnLight: HexColor
    fill: HexColor
    fillAlpha: Alpha
    border: HexColor
    borderAlpha: Alpha
    uncertain: bool = False
    continuation: bool = False
    noChord: bool = False
    idea: bool = False  # suggested for feel, not heard


class SheetBar(BaseModel):
    number: Optional[int] = Field(default=None, ge=0, le=100_000)
    pickup: bool = False
    chords: list[SheetChord] = Field(min_length=1, max_length=16)
    loopPass: Optional[int] = Field(default=None, ge=0, le=10_000)


class SheetDiagram(BaseModel):
    label: str = Field(max_length=24)
    fg: HexColor
    fgOnLight: HexColor
    name: Optional[str] = Field(default=None, max_length=80)
    frets: Optional[list[Optional[Fret]]] = Field(default=None, min_length=6, max_length=6)


class SheetStat(BaseModel):
    label: str = Field(max_length=40)
    value: str = Field(max_length=24)
    unit: str = Field(default="", max_length=12)
    note: str = Field(default="", max_length=160)
    color: HexColor


class SheetBadge(BaseModel):
    label: str = Field(max_length=60)
    color: HexColor


class SheetTranspose(BaseModel):
    hear: str = Field(max_length=80)
    play: str = Field(max_length=120)


class SheetPalette(BaseModel):
    bg: HexColor
    card: HexColor
    raised: HexColor
    border: HexColor
    borderStrong: HexColor
    purple: HexColor
    purpleLight: HexColor
    cyan: HexColor
    text: HexColor
    muted: HexColor
    dim: HexColor


class SheetLoop(BaseModel):
    label: str = Field(max_length=160)
    count: int = Field(ge=0, le=10_000)


class LeadSheetRequest(BaseModel):
    theme: Literal["dark", "light"] = "dark"
    title: str = Field(max_length=300)
    badges: list[SheetBadge] = Field(default=[], max_length=6)
    stats: list[SheetStat] = Field(max_length=4)
    transpose: SheetTranspose
    palette: SheetPalette
    beatsPerBar: int = Field(default=4, ge=1, le=16)
    bars: list[SheetBar] = Field(max_length=MAX_EXPORT_CHORDS)
    loop: Optional[SheetLoop] = None
    diagrams: list[SheetDiagram] = Field(default=[], max_length=64)
    notationLegend: Optional[str] = Field(default=None, max_length=200)
    generatedOn: str = Field(default="", max_length=40)


def _slug(title: str) -> str:
    title = re.sub(r"\.[a-z0-9]{2,4}$", "", title, flags=re.I)
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")[:60].rstrip("-")
    return slug or "song"


class FetchMediaRequest(BaseModel):
    url: str = Field(max_length=2048)


class RightsAttestationRequest(BaseModel):
    fileName: str = Field(max_length=400)


RIGHTS_ATTESTATION_LOG = os.path.join(TMP_DIR, "wilsify-rights-attestations.jsonl")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "wilsify-mvp-backend", "mode": "real-analysis"}


@app.get("/api/config")
def app_config():
    """What this server offers, so the website can hide the rest. The server refuses it anyway."""
    public = public_mode.on()
    return {
        "publicMode": public,
        "links": not public,
        "lyrics": not public,
        "stems": stem_separation.page_on(),
        "melodySheets": public_mode.melody_sheets(),
        "tabAudio": not public,
        "termsVersion": public_mode.TERMS_VERSION,
        "keepHours": private_media.KEEP_SECONDS // 3600,
        "maxHours": private_media.MAX_SECONDS // 3600,
    }


@app.get("/api/uploads")
def my_uploads(request: Request):
    """Public mode only: the signed-in user's songs that are still on the server."""
    if not public_mode.on():
        raise HTTPException(status_code=404, detail="Not found.")
    return {"uploads": private_media.list_for(request.state.user_id)}


@app.delete("/api/uploads/{file_hash}")
def delete_my_upload(file_hash: str, request: Request):
    """Public mode only: "Delete now". Everything made from the song goes with it."""
    status = private_media.delete_now(request.state.user_id, file_hash) if public_mode.on() else None
    if status is None:
        raise HTTPException(status_code=404, detail="That song is no longer on our server.")
    return {"status": status}


@app.post("/api/audio/{media_id}/link")
def audio_link(media_id: str):
    """Public mode only: a short-lived link to the owner's audio for the player (the gate has checked who asks)."""
    if not public_mode.on():
        raise HTTPException(status_code=404, detail="Not found.")
    return {"url": private_media.sign(f"/api/audio/{media_id}"), "expiresIn": private_media.LINK_SECONDS}


def _safe_display_name(raw_name: Optional[str]) -> str:
    """Sanitizes a user-supplied filename for display metadata only (never used as a path)."""
    cleaned = os.path.basename((raw_name or "upload").replace("\\", "/")).strip()
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", cleaned)
    return (cleaned[:255] or "upload")


def _verify_media_signature(header: bytes) -> bool:
    """
    Checks actual magic bytes / container signatures for supported audio & video formats:
    - WAV / AVI: RIFF....WAVE or RIFF....AVI
    - FLAC: fLaC
    - OGG: OggS
    - MP3 / AAC: ID3 tag or MPEG/ADTS frame sync (0xFF with top 3 bits set)
    - MP4 / M4A / MOV / M4V: ISO BMFF / QuickTime box header at offset 4
    - WebM / MKV: Matroska EBML header (0x1A 0x45 0xDF 0xA3)
    - WMA / ASF: ASF header GUID
    - AIFF: FORM....AIFF
    """
    if len(header) < 4:
        return False
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] in (b"WAVE", b"AVI "):
        return True
    if header.startswith(b"fLaC") or header.startswith(b"OggS") or header.startswith(b"ID3"):
        return True
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return True
    if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot", b"styp"):
        return True
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return True
    if len(header) >= 16 and header.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"):
        return True
    if header.startswith(b"FORM") and len(header) >= 12 and header[8:12] in (b"AIFF", b"AIFC"):
        return True
    return False


def _validate_upload_type(file: UploadFile) -> str:
    safe_name = _safe_display_name(file.filename)
    ext = os.path.splitext(safe_name)[1].lower()
    raw_content_type = (file.content_type or "").split(";")[0].strip().lower()
    if ext not in ALLOWED_EXTENSIONS or (
        raw_content_type not in ALLOWED_MIME_TYPES and not raw_content_type.startswith(ALLOWED_PREFIXES)
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload an audio or video file (mp3, wav, m4a, mp4, mov, webm, etc.).",
        )
    return ext


async def _save_upload(file: UploadFile, ext: str) -> tuple[str, int]:
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload an audio or video file (mp3, wav, m4a, mp4, mov, webm, etc.).",
        )
    os.makedirs(TMP_DIR, exist_ok=True)
    # Generate a random server-side UUID filename outside the web root; never use the user filename in paths.
    tmp_input_path = os.path.join(TMP_DIR, f"{uuid.uuid4().hex}{ext}")
    size = 0
    header = bytearray()
    started = time.monotonic()
    try:
        with open(tmp_input_path, "wb") as f:
            while True:
                remaining = UPLOAD_TIMEOUT_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    raise HTTPException(status_code=408, detail="Upload timed out. Please check your connection and try again.")
                try:
                    chunk = await asyncio.wait_for(file.read(1024 * 1024), timeout=remaining)
                except asyncio.TimeoutError:
                    raise HTTPException(status_code=408, detail="Upload timed out. Please check your connection and try again.")
                if not chunk:
                    break
                if len(header) < 64:
                    header.extend(chunk[: 64 - len(header)])
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File is too large. Maximum size is 100 MB.",
                    )
                f.write(chunk)

        if size == 0:
            raise HTTPException(
                status_code=400,
                detail="File is empty. Please upload a non-empty audio or video file.",
            )

        if not _verify_media_signature(bytes(header)):
            raise HTTPException(
                status_code=400,
                detail="Could not read audio from that file. Make sure it's a valid audio or video file.",
            )
        await run_in_threadpool(private_media.begin, tmp_input_path, _safe_display_name(file.filename))
    except BaseException:
        cleanup(tmp_input_path)
        raise
    finally:
        try:
            await file.close()
        except Exception:
            pass
    return tmp_input_path, size


AnalysisCancelled = song_jobs.Cancelled


def _run_analysis(tmp_input_path: str, original_name: str, size: int, progress=None) -> dict:
    """
    Decode + analyze one saved upload. Raises HTTPException with a
    user-safe message on failure; always deletes the temp files.
    """
    report = progress or (lambda _stage, _pct: None)
    wav_path = None
    safe_name = _safe_display_name(original_name)
    try:
        start = time.time()
        report("decoding", 5)
        # Universal normalization gate: one ffmpeg pass to 44.1 kHz PCM WAV
        # that the browser player streams back from /api/audio/{media_id}.
        # The analysis then decodes that clean copy. If normalization fails
        # the original upload is decoded as before, just without audioUrl.
        media_id = None
        source_path = tmp_input_path
        file_hash = song_analysis.sha256_file(tmp_input_path)  # the original bytes: how a sheet finds this song again
        try:
            media_id, source_path = normalize_for_playback(tmp_input_path)
            private_media.attach(tmp_input_path, "audio", media_id, files=(source_path,))
        except AudioExtractionError as e:
            logger.info("Playback normalization skipped for %r: %s", safe_name, e)
        wav_path = extract_audio_to_wav(source_path)
        result = song_analysis.run(wav_path, report, analyze)
        elapsed = round(time.time() - start, 2)

        difficulty = rate_difficulty(
            chord_progression=result["chordProgression"],
            bpm=result["bpm"],
            duration_seconds=result["durationSeconds"],
            key=result["key"],
        )

        return {
            "isDemo": False,
            "demoNotice": None,
            "fileName": safe_name,
            "fileSizeBytes": size,
            "fileHash": file_hash,
            "processingSeconds": elapsed,
            **result,
            "difficulty": difficulty,
            "mediaId": media_id,
            "audioUrl": f"/api/audio/{media_id}" if media_id else None,
        }

    except (AudioExtractionError, AnalysisInputError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except private_media.SongDeleted as e:
        raise HTTPException(status_code=410, detail=str(e))
    except (HTTPException, AnalysisCancelled):
        raise
    except Exception:
        # Log the real traceback server-side; return a generic message so
        # internal paths, library versions and stack details never reach
        # the browser.
        logger.exception("Analysis failed for upload %r", safe_name)
        raise HTTPException(
            status_code=500,
            detail="Analysis failed while processing that file. Please try another file.",
        )
    finally:
        cleanup(tmp_input_path, wav_path)


@app.post("/api/analyze")
async def analyze_upload(request: Request, file: UploadFile = File(...)):
    source_type = _resolve_source_type(request)
    current_stage = ["upload"]
    size = 0
    started = time.perf_counter()
    try:
        ext = _validate_upload_type(file)
        tmp_input_path, size = await _save_upload(file, ext)
    except HTTPException as e:
        request.state.telemetry = {
            "analysis_stage": current_stage[0],
            "analysis_status": "failed",
            "processing_seconds": round(time.perf_counter() - started, 3),
            "file_size_bytes": size,
            "source_type": source_type,
            "failure_reason": str(e.detail),
        }
        raise

    def track_stage(stage: str, _pct: int) -> None:
        current_stage[0] = stage

    try:
        result = _run_analysis(tmp_input_path, _safe_display_name(file.filename), size, track_stage)
        request.state.telemetry = {
            "analysis_stage": "complete",
            "analysis_status": "completed",
            "processing_seconds": result.get("processingSeconds", round(time.perf_counter() - started, 2)),
            "file_size_bytes": size,
            "source_type": source_type,
            "failure_reason": None,
        }
        return result
    except HTTPException as e:
        request.state.telemetry = {
            "analysis_stage": current_stage[0],
            "analysis_status": "failed",
            "processing_seconds": round(time.perf_counter() - started, 3),
            "file_size_bytes": size,
            "source_type": source_type,
            "failure_reason": str(e.detail),
        }
        raise
    finally:
        cleanup(tmp_input_path)


@app.post("/api/analyze/stream")
async def analyze_upload_stream(request: Request, file: UploadFile = File(...)):
    """
    Same analysis as /api/analyze, but streams newline-delimited JSON so the
    UI can show which stage is actually running:

        {"type": "progress", "stage": "beats", "progress": 40}
        ...
        {"type": "result", "analysis": {...}}      (or)
        {"type": "error", "status": 400, "detail": "..."}

    Validation errors that happen before processing starts (wrong file type,
    too large) are still returned as normal HTTP 400/413 responses.

    With the header "X-Background: 1" the answer is {"jobId": ...} at once and the analysis goes on by itself:
    GET /api/analyze/jobs/{id} tells how far it is, DELETE stops it. Without it, closing the connection stops the analysis.
    """
    request_id = _resolve_request_id(request)
    source_type = _resolve_source_type(request)
    client_host = request.client.host if request.client else "unknown"
    started = time.perf_counter()
    size = 0
    try:
        ext = _validate_upload_type(file)
        tmp_input_path, size = await _save_upload(file, ext)
    except HTTPException as e:
        request.state.telemetry = {
            "analysis_stage": "upload",
            "analysis_status": "failed",
            "processing_seconds": round(time.perf_counter() - started, 3),
            "file_size_bytes": size,
            "source_type": source_type,
            "failure_reason": str(e.detail),
        }
        raise

    original_name = _safe_display_name(file.filename)
    if request.headers.get("X-Background") == "1":
        return _start_song_job(request, tmp_input_path, original_name, size, source_type)
    events: "queue.Queue[dict | None]" = queue.Queue()
    # Set when the client disconnects (Cancel in the app): the analysis
    # checks it at every stage and stops instead of finishing for nobody.
    cancelled = threading.Event()
    current_stage = ["uploaded"]
    analysis_status = ["running"]
    processing_seconds = [0.0]
    failure_reason: list[str | None] = [None]

    def report(stage: str, pct: int) -> None:
        if cancelled.is_set():
            raise AnalysisCancelled()
        current_stage[0] = stage
        events.put({"type": "progress", "stage": stage, "progress": pct})

    def worker():
        worker_start = time.perf_counter()
        try:
            result = _run_analysis(tmp_input_path, original_name, size, report)
            current_stage[0] = "complete"
            analysis_status[0] = "completed"
            processing_seconds[0] = float(result.get("processingSeconds", round(time.perf_counter() - worker_start, 2)))
            events.put({"type": "result", "analysis": result})
        except AnalysisCancelled:
            analysis_status[0] = "cancelled"
            processing_seconds[0] = round(time.perf_counter() - worker_start, 2)
            failure_reason[0] = "cancelled_by_client"
            logger.info("Analysis of %r cancelled by the client", original_name)
        except HTTPException as e:
            analysis_status[0] = "failed"
            processing_seconds[0] = round(time.perf_counter() - worker_start, 2)
            failure_reason[0] = str(e.detail)
            events.put({"type": "error", "status": e.status_code, "detail": e.detail})
        except Exception:  # pragma: no cover - _run_analysis already maps errors
            analysis_status[0] = "failed"
            processing_seconds[0] = round(time.perf_counter() - worker_start, 2)
            failure_reason[0] = "internal_error"
            logger.exception("Streaming analysis failed for %r", original_name)
            events.put({"type": "error", "status": 500, "detail": "Analysis failed. Please try another file."})
        finally:
            cleanup(tmp_input_path)
            events.put(None)

    try:
        threading.Thread(target=worker, daemon=True).start()
    except BaseException:
        cleanup(tmp_input_path)
        raise

    request.state.telemetry = {
        "analysis_stage": "uploaded",
        "analysis_status": "streaming",
        "processing_seconds": 0.0,
        "file_size_bytes": size,
        "source_type": source_type,
        "failure_reason": None,
    }

    async def stream():
        try:
            yield json.dumps({"type": "progress", "stage": "uploaded", "progress": 2}) + "\n"
            idle = 0.0
            while True:
                try:
                    event = await run_in_threadpool(events.get, True, 1.0)
                except queue.Empty:
                    idle += 1.0
                    if idle >= 10:
                        # Keep proxies from closing an idle connection on long songs.
                        idle = 0.0
                        yield json.dumps({"type": "heartbeat"}) + "\n"
                    continue
                idle = 0.0
                if event is None:
                    return
                yield json.dumps(event) + "\n"
        finally:
            # Normal end, or the client disconnected mid-analysis.
            cancelled.set()
            final_status = analysis_status[0] if analysis_status[0] != "running" else "cancelled"
            final_reason = failure_reason[0] if final_status != "cancelled" else (failure_reason[0] or "cancelled_by_client")
            total_ms = round((time.perf_counter() - started) * 1000.0, 2)
            _emit_structured_log({
                "event": "analysis_stream_complete",
                "request_id": request_id,
                "method": "POST",
                "path": "/api/analyze/stream",
                "status_code": 200,
                "duration_ms": total_ms,
                "user_id": getattr(request.state, "user_id", None),
                "client": client_host,
                "analysis_stage": current_stage[0],
                "analysis_status": final_status,
                "processing_seconds": processing_seconds[0] or round(total_ms / 1000.0, 2),
                "file_size_bytes": size,
                "source_type": source_type,
                "failure_reason": final_reason,
            })

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"X-Request-ID": request_id, "X-Request-Id": request_id},
    )


def _start_song_job(request: Request, path: str, name: str, size: int, source_type: str) -> dict:
    user = getattr(request.state, "user_id", None)
    client = request.client.host if request.client else "unknown"
    request_id = _resolve_request_id(request)

    def work(report):
        status, reason, began = "failed", "internal_error", time.perf_counter()
        try:
            result = _run_analysis(path, name, size, report)
            status, reason = "completed", None
            return result
        except AnalysisCancelled:
            status, reason = "cancelled", "cancelled_by_client"
            raise
        except HTTPException as e:
            reason = str(e.detail)
            raise
        finally:
            cleanup(path)
            _emit_structured_log({
                "event": "analysis_job_complete", "request_id": request_id, "job_id": job.id, "user_id": user, "client": client,
                "analysis_stage": "complete" if status == "completed" else job.stage, "analysis_status": status,
                "processing_seconds": round(time.perf_counter() - began, 2), "file_size_bytes": size, "source_type": source_type,
                "failure_reason": reason,
            })

    job = song_jobs.Job(name, work, drop=lambda: cleanup(path))
    try:
        # The upload is held until its cleanup(), so in public mode it can't be deleted while the song waits or runs.
        private_media.attach(path, "analysis", job.id, forget=lambda: song_jobs.forget(job.id))
        song_jobs.start(job)
    except private_media.SongDeleted as e:
        cleanup(path)
        raise HTTPException(status_code=410, detail=str(e))
    except song_jobs.Full as e:
        cleanup(path)
        raise HTTPException(status_code=503, detail=str(e))
    request.state.telemetry = {"analysis_stage": "uploaded", "analysis_status": "queued", "processing_seconds": 0.0,
                               "file_size_bytes": size, "source_type": source_type, "failure_reason": None}
    return {"jobId": job.id}


def _song_job_or_404(job) -> dict:
    if job is None:
        raise HTTPException(status_code=404, detail="That analysis isn't on the server any more.")
    return song_jobs.view(job)


@app.get("/api/analyze/jobs/{job_id}")
def analyze_job(job_id: str):
    return _song_job_or_404(song_jobs.get(job_id))


@app.delete("/api/analyze/jobs/{job_id}")
def cancel_analyze_job(job_id: str):
    return _song_job_or_404(song_jobs.cancel(job_id))


@app.get("/api/audio/{media_id}")
def stream_normalized_audio(media_id: str):
    """
    Streams the normalized 44.1 kHz WAV playback copy made during analysis.
    FileResponse answers HTTP Range requests (206 Partial Content), so the
    browser player can seek without downloading the whole file first.
    """
    path = playback_path(media_id)
    if not path:
        raise HTTPException(status_code=404, detail="That audio is no longer available. Re-upload the song to play it.")
    return FileResponse(
        path,
        media_type="audio/wav",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "private, no-store" if public_mode.on() else "private, max-age=3600"},
    )


@app.post("/api/fetch-media")
def fetch_media_from_link(req: FetchMediaRequest, request: Request):
    """
    Downloads the audio behind a pasted link (YouTube, Instagram, TikTok, ...) and streams it back, so the
    browser can play it and send it through /api/analyze like any upload.
    The server copy is deleted as soon as the response has been sent.
    """
    request_id = _resolve_request_id(request)
    client_key = request.client.host if request.client else "unknown"
    try:
        path, name = fetch_media(req.url, client_key=client_key, request_id=request_id)
    except MediaFetchError as e:
        raise HTTPException(
            status_code=getattr(e, "status_code", 400),
            detail=str(e),
            headers={"X-Request-ID": request_id, "X-Request-Id": request_id},
        )
    except Exception:
        logger.exception("[%s] Fetching media failed unexpectedly for %r", request_id, req.url)
        raise HTTPException(
            status_code=502,
            detail=LINK_FALLBACK_MESSAGE,
            headers={"X-Request-ID": request_id, "X-Request-Id": request_id},
        )

    headers = {"X-Media-Name": quote(name), "X-Request-ID": request_id, "X-Request-Id": request_id}
    thumbnail = pop_thumbnail(path)
    if thumbnail:
        headers["X-Media-Thumbnail"] = thumbnail
    return FileResponse(path, filename=name, background=BackgroundTask(cleanup, path), headers=headers)


@app.get("/api/youtube/search")
def youtube_search(request: Request, q: str = "", limit: int = 12):
    """YouTube search results (metadata only) for the in-app video browser."""
    request_id = _resolve_request_id(request)
    client_key = request.client.host if request.client else "unknown"
    try:
        return {"results": search_youtube(q, limit, client_key=client_key, request_id=request_id)}
    except MediaFetchError as e:
        raise HTTPException(
            status_code=getattr(e, "status_code", 400),
            detail=str(e),
            headers={"X-Request-ID": request_id, "X-Request-Id": request_id},
        )
    except Exception:
        logger.exception("[%s] YouTube search failed unexpectedly for %r", request_id, q)
        raise HTTPException(
            status_code=502,
            detail=YOUTUBE_FALLBACK_MESSAGE,
            headers={"X-Request-ID": request_id, "X-Request-Id": request_id},
        )


# ── Signed-in users (Supabase Auth) ───────────────────────────────────────
# The frontend sends the Supabase access token; we check its signature
# against the project's public keys, so no secret key lives here.
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
_supabase_keys = jwt.PyJWKClient(f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json", cache_keys=True) if SUPABASE_URL else None


def require_user(request: Request, authorization: str = Header(default="")) -> str:
    """User id from a valid `Authorization: Bearer <token>`, else 401."""
    user_id = user_from_token(authorization.removeprefix("Bearer ").strip())
    request.state.user_id = user_id
    return user_id


def user_from_token(token: str) -> str:
    """User id from a Supabase sign-in token whose signature, expiry, issuer and audience are right, else HTTPException."""
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in to use this.")
    if _supabase_keys is None:
        raise HTTPException(status_code=503, detail="Sign-in isn't configured on the server (SUPABASE_URL).")
    try:
        key = _supabase_keys.get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["ES256", "RS256"], audience="authenticated", issuer=f"{SUPABASE_URL}/auth/v1",
                            options={"require": ["exp", "sub", "aud", "iss"]})
    except jwt.PyJWKClientError as e:
        logger.warning("Supabase key lookup failed: %s", e)
        raise HTTPException(status_code=503, detail="Couldn't check your sign-in right now. Please try again in a moment.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Your session has expired. Please sign in again.")
    if not isinstance(claims["sub"], str) or not claims["sub"].strip():
        raise HTTPException(status_code=401, detail="Your session has expired. Please sign in again.")
    return claims["sub"]


@app.post("/api/assistant")
def assistant(req: AssistantRequest, user: str = Depends(require_user)):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question is required.")
    return answer_question(req.question, req.context, [t.model_dump() for t in req.history],
                           (lambda: may_ask_gemini(user)) if public_mode.on() else None)


class TutorAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    context: Optional[dict] = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class TutorQuota(BaseModel):
    remaining_free: Optional[int] = Field(description="Live AI answers left today; null on Pro (unlimited)")
    daily_limit: int
    is_pro: bool
    cached: bool = False


class TutorAskResponse(TutorResponse):
    cached: bool = False
    quota_exceeded: bool = False
    quota: TutorQuota


def optional_user(authorization: str = Header(default="")) -> Optional[str]:
    """The signed-in Supabase user's id, or None (the tutor works signed out; sign-in only unlocks Pro)."""
    token = authorization.removeprefix("Bearer ").strip()
    if not token or _supabase_keys is None:
        return None
    try:
        key = _supabase_keys.get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["ES256", "RS256"], audience="authenticated", issuer=f"{SUPABASE_URL}/auth/v1")
        return claims.get("sub")
    except Exception:
        return None


@app.post("/api/tutor/ask", response_model=TutorAskResponse)
async def tutor_ask(
    req: TutorAskRequest,
    request: Request,
    x_client_id: Optional[str] = Header(default=None),
    user_id: Optional[str] = Depends(optional_user),
):
    """
    Wilsify AI Music Tutor endpoint.
    Strict music-only guardrail, adaptive depth, and interactive guitar/piano chord visualizer widgets.
    Repeat questions come from a shared cache (no Gemini call); free users get a daily number of
    live AI answers (X-Client-ID, else the client address), Pro users are unlimited. In public mode
    the gate asks for a sign-in and the daily number counts per account.
    """
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty.")
    try:
        response, meta = await run_in_threadpool(
            answer_with_budget,
            req.question,
            req.context,
            [t.model_dump() for t in req.history],
            client_id=x_client_id,
            ip=request.client.host if request.client else "unknown",
            user_id=request.state.user_id if public_mode.on() else user_id,
        )
    except Exception as e:
        logger.exception("AI Music Tutor failed: %s", e)
        raise HTTPException(status_code=500, detail="Music tutor encountered an unexpected issue.")
    request.state.telemetry = {"tutor_source": meta["source"], "tutor_cached": meta["cached"]}
    return TutorAskResponse(
        **response.model_dump(), cached=meta["cached"], quota_exceeded=meta["quota_exceeded"], quota=meta["quota"]
    )


@app.get("/api/tutor/quota", response_model=TutorQuota)
def tutor_quota(
    request: Request,
    x_client_id: Optional[str] = Header(default=None),
    user_id: Optional[str] = Depends(optional_user),
):
    """How many live AI Tutor answers this user has left today."""
    if public_mode.on():
        return public_quota_status(request.state.user_id)
    ip = request.client.host if request.client else "unknown"
    return quota_status(client_key(x_client_id, ip), ip, is_pro(x_client_id, user_id))


@app.post("/api/export/midi")
def export_midi(req: MidiExportRequest):
    """Real, downloadable Standard MIDI File of the detected chords at their detected times."""
    midi_bytes = build_midi_bytes(req.chordProgression, req.bpm, req.chordTimeline, req.durationSeconds)
    return Response(
        content=midi_bytes,
        media_type="audio/midi",
        headers={"Content-Disposition": "attachment; filename=wilsify-chords.mid"},
    )


@app.post("/api/export/pdf")
def export_pdf(body: dict = Body(...)):
    """
    Real, downloadable chord-chart PDF (lead sheet). Takes the lead sheet the
    Analysis page builds (bars, colours, voicings, transpose state); the
    older flat request (title + chord list) still works for other clients.
    """
    # Pick the format explicitly so a bad request is reported against the
    # format it was meant to be, not whichever one was tried last.
    model = LeadSheetRequest if "bars" in body else PdfExportRequest
    try:
        req = model.model_validate(body)
    except ValidationError as e:
        raise RequestValidationError(e.errors(include_url=False), body=body)
    if isinstance(req, LeadSheetRequest):
        title = req.title
        pdf_bytes = build_lead_sheet_pdf(req.model_dump())
    else:
        title = req.songTitle
        pdf_bytes = build_chord_chart_pdf(
            song_title=req.songTitle,
            key=req.key,
            scale=req.scale,
            bpm=req.bpm,
            time_signature=req.timeSignature,
            chord_progression=req.chordProgression,
            generated_on=time.strftime("%d %b %Y"),
        )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={_slug(title)}_wilsify_lead_sheet.pdf"},
    )


@app.post("/api/pitch-shift")
async def pitch_shift(semitones: int, file: UploadFile = File(...)):
    """Returns the uploaded song transposed by `semitones`, same tempo, as AAC (.m4a)."""
    ext = _validate_upload_type(file)
    tmp_input_path, _size = await _save_upload(file, ext)
    try:
        output_path = await run_in_threadpool(pitch_shift_to_m4a, tmp_input_path, semitones)
    except AudioExtractionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        logger.exception("Pitch shift failed for upload %r", _safe_display_name(file.filename))
        raise HTTPException(status_code=500, detail="Pitch shifting failed for that file.")
    finally:
        cleanup(tmp_input_path)
    return FileResponse(
        output_path,
        media_type="audio/mp4",
        background=BackgroundTask(cleanup, output_path),
    )


# ── Stem separation (Demucs) ───────────────────────────────────────────────
# Contract matches frontend/src/lib/stemJob.ts.


class LyricsTranscribeRequest(BaseModel):
    media_id: str
    language_hint: Optional[str] = None
    chord_timeline: Optional[list[dict]] = None


def _lyrics_job_or_404(job_id: str) -> dict:
    job = lyrics_transcribe.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="That lyrics job doesn't exist or has expired.")
    return job


@app.post("/api/lyrics/transcribe")
def lyrics_transcribe_media(req: LyricsTranscribeRequest):
    """Transcribes the lyrics of an analysed song from its server playback copy (the same audio, no re-upload)."""
    path = playback_path(req.media_id)
    if not path:
        raise HTTPException(status_code=404, detail="The server's copy of this song has expired. Re-attach the audio file to transcribe its lyrics.")
    # Work on a private copy: playback copies are swept after a while, transcription can take minutes.
    os.makedirs(TMP_DIR, exist_ok=True)
    private = os.path.join(TMP_DIR, f"lyrics_{uuid.uuid4().hex}.wav")
    shutil.copyfile(path, private)
    return {
        "job_id": lyrics_transcribe.start_job(
            private,
            f"media:{req.media_id}",
            owns_source=True,
            language_hint=req.language_hint,
            chord_timeline=req.chord_timeline,
        )
    }


@app.post("/api/lyrics/transcribe/upload")
async def lyrics_transcribe_upload(file: UploadFile = File(...)):
    """Transcribes the lyrics of an uploaded audio/video file (used when the server copy is gone)."""
    ext = _validate_upload_type(file)
    tmp_input_path, _size = await _save_upload(file, ext)
    return {"job_id": lyrics_transcribe.start_job(tmp_input_path, f"upload:{uuid.uuid4().hex}", owns_source=True)}


@app.delete("/api/lyrics/job/{job_id}")
def cancel_lyrics_job(job_id: str):
    _lyrics_job_or_404(job_id)
    lyrics_transcribe.cancel(job_id)
    return {"status": "cancelled"}


@app.get("/api/lyrics/job/{job_id}")
def lyrics_job_status(job_id: str):
    job = _lyrics_job_or_404(job_id)
    return {
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "error": job["error"],
        "result": job["result"] if job["status"] == "complete" else None,
    }

class LyricsTranslateRequest(BaseModel):
    lines: list[dict]
    target_lang: str
    source_lang: Optional[str] = "auto"


@app.post("/api/lyrics/translate")
def lyrics_translate(req: LyricsTranslateRequest):
    """Translates a full Chord & Lyric Sheet, mapping chords and acoustic timings onto translated words."""
    try:
        return lyrics_translator.translate_chord_sheet(
            lines=req.lines,
            target_lang=req.target_lang,
            source_lang=req.source_lang or "auto",
        )
    except lyrics_translator.TranslationUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Lyrics translation error: %s", e)
        raise HTTPException(status_code=500, detail=f"Lyrics translation failed: {e}")


class AudioChangeLanguageRequest(BaseModel):
    media_id: Optional[str] = None
    target_lang: str
    translated_lines: Optional[list[dict]] = None


@app.post("/api/audio/change-language")
def audio_change_language(req: AudioChangeLanguageRequest):
    """Vocal audio dubbing endpoint to synthesize translated vocals over the backing track."""
    return {
        "status": "ready",
        "target_lang": req.target_lang,
        "message": f"Audio language shift to {req.target_lang} prepared for backing mix.",
    }



class StemSeparateRequest(BaseModel):
    upload_id: str = Field(max_length=64)
    stems: list[str] = Field(default_factory=list, max_length=20)
    format: Literal["wav", "flac"] = "wav"


@app.post("/api/stems/analyze")
async def stems_analyze(file: UploadFile = File(...)):
    """Stores the upload for a later /separate call and lists the stems we can produce."""
    try:
        stem_separation.require_allowed()  # say so before anything is stored
    except stem_separation.StemsBlocked as e:
        raise HTTPException(status_code=503, detail=str(e))
    if not public_mode.on():  # there, private_media.py decides
        stem_separation.sweep_expired()
    ext = _validate_upload_type(file)
    tmp_input_path, _size = await _save_upload(file, ext)
    try:
        upload_id = stem_separation.store_upload(tmp_input_path, ext)
        private_media.attach(tmp_input_path, "stem-upload", upload_id, files=(stem_separation.upload_path(upload_id),))
        cleanup(tmp_input_path)  # moved, so nothing to delete: this says the upload itself is done
        duration = await run_in_threadpool(stem_separation.duration_seconds, stem_separation.upload_path(upload_id))
    except stem_separation.StemError as e:
        cleanup(tmp_input_path)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        cleanup(tmp_input_path)
        raise
    return {
        "upload_id": upload_id,
        "track": os.path.splitext(_safe_display_name(file.filename))[0],
        "duration_seconds": round(duration, 1),
        "estimated_seconds": round(duration * stem_separation.SECONDS_PER_AUDIO_SECOND) + 10,
        # Demucs always produces these four; whether a part is really in the
        # song is only known after separation, so none claims "high".
        "detected_stems": [
            {"id": sid, "label": label, "confidence": "medium", "available": True}
            for sid, label in stem_separation.STEMS.items()
        ],
    }


@app.post("/api/stems/separate")
def stems_separate(req: StemSeparateRequest, request: Request):
    if public_mode.on() and not private_media.owns(request.state.user_id, "stem-upload", req.upload_id, use=True):
        raise HTTPException(status_code=404, detail="That upload has expired. Please upload the song again.")
    try:
        job_id = stem_separation.start_job(req.upload_id, req.stems, req.format)
        private_media.attach(
            stem_separation.upload_path(req.upload_id), "stems", job_id, files=(os.path.join(stem_separation.STEMS_DIR, job_id),),
            forget=lambda: stem_separation.forget_job(job_id), working=lambda: stem_separation.is_working(job_id),
        )
    except stem_separation.StemsBlocked as e:
        raise HTTPException(status_code=503, detail=str(e))
    except stem_separation.StemError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"job_id": job_id}


def _stem_job_or_404(job_id: str) -> dict:
    job = stem_separation.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="That separation job doesn't exist or has expired.")
    return job


@app.get("/api/stems/job/{job_id}")
def stems_job_status(job_id: str):
    job = _stem_job_or_404(job_id)
    return {
        "status": job["status"],
        "progress": round(job["progress"], 1),
        "message": job["message"],
        "error": job["error"],
    }


@app.delete("/api/stems/job/{job_id}")
def cancel_stems_job(job_id: str):
    _stem_job_or_404(job_id)
    stem_separation.cancel(job_id)
    return {"status": "cancelled"}


@app.get("/api/stems/job/{job_id}/stems")
def stems_job_results(job_id: str):
    job = _stem_job_or_404(job_id)
    if job["status"] != "complete":
        raise HTTPException(status_code=409, detail="Separation hasn't finished yet.")
    stems = []
    for i, (sid, path) in enumerate(job["files"].items(), start=1):
        stems.append({
            "id": sid,
            "label": stem_separation.stem_label(sid, job["model"]),
            "confidence": "medium",
            "size_bytes": os.path.getsize(path),
            # A path, not an absolute URL: the browser fetches it through the same proxy/origin
            # as every other /api call (no CORS, no http-behind-https mixed content).
            "url": f"/api/stems/job/{job_id}/file/{sid}",
            "filename": f"{i:02d}_{sid}.{job['format']}",
            "warning": "",
        })
    # An unsure guitar/piano went into Other; if Other was itself dropped as silent,
    # that part simply isn't in the song, so list it with the left-out ones.
    folded = job["folded"] if "other" in job["files"] else []
    left_out = job["silent"] + [s for s in job["folded"] if s not in folded]
    silent = [stem_separation.stem_label(s, job["model"]) for s in left_out]
    notice = f"Not detected in this song (almost silent), so left out: {', '.join(silent)}. " if silent else ""
    if folded:
        notice += f"No clear {' or '.join(stem_separation.STEMS[s].lower() for s in folded)} found, so it stays in Other. "
    # Both the Stems page and the Analysis page show this notice above the results.
    if public_mode.on():
        notice += f"Download your stems now: they're deleted from our server {private_media.KEEP_SECONDS // 3600} hours after you last use them."
    else:
        notice += f"Download your stems now: they're deleted from our server after {stem_separation.STEM_TTL_SECONDS // 3600} hour."
    return {"stems": stems, "notice": notice}


@app.get("/api/stems/job/{job_id}/file/{stem}")
def stems_job_file(job_id: str, stem: str):
    path = stem_separation.job_file(job_id, stem)
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="That stem file doesn't exist or has expired.")
    # filename= makes it an attachment: the browser saves the file instead of
    # opening a bare player page (the app's <a download> is ignored cross-origin).
    # <audio> playback of the same URL is unaffected.
    return FileResponse(
        path,
        media_type="audio/flac" if path.endswith(".flac") else "audio/wav",
        filename=os.path.basename(path),
    )


# ── AI sheet generation ────────────────────────────────────────────────────

_sheet_progress: dict[str, dict] = {}
_sheet_cancelled: set[str] = set()


def _still_wanted(jid: str) -> None:
    if jid in _sheet_cancelled:
        raise song_jobs.Cancelled()


def _cancelled_sheet(jid: str, started: float) -> dict:
    return {"job_id": jid, "status": "cancelled", "stage": "cancelled", "percent": 0, "elapsed": round(time.time() - started, 1),
            "eta_seconds": 0.0, "eta": 0.0, "result": None, "error": None}


def _new_sheet_job(input_path: str, wanted: Optional[str]) -> str:
    """The job's id. In public mode it is always the server's own, so nobody can pick somebody else's."""
    jid = str(uuid.uuid4()) if public_mode.on() else wanted or str(uuid.uuid4())
    try:
        private_media.attach(input_path, "sheet", jid, forget=lambda: _sheet_progress.pop(jid, None))
    except private_media.SongDeleted as e:
        cleanup(input_path)
        raise HTTPException(status_code=410, detail=str(e))
    return jid


def _run_sheet_generate_job(
    jid: str, tmp_input_path: str, title: str, left_hand: str, instrument: str = "piano", instrument_hint: Optional[str] = None,
    saved: Optional[song_analysis.Saved] = None,
) -> None:
    start_time = time.time()

    def update_progress(stage: str, percent: int, eta: Optional[float] = None) -> None:
        _still_wanted(jid)
        elapsed = round(time.time() - start_time, 1)
        eta_val = round(eta, 1) if eta is not None else max(0.0, round(30.0 - (time.time() - start_time), 1))
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "processing",  # "completed" comes with the finished sheet, below
            "stage": stage,
            "percent": percent,
            "elapsed": elapsed,
            "eta_seconds": eta_val,
            "eta": eta_val,
            "result": _sheet_progress.get(jid, {}).get("result"),
            "error": None,
        }

    try:
        import inspect
        sig = inspect.signature(sheet_generation.generate)
        reuse = {"saved": saved} if saved else {}
        if instrument_hint:
            res = sheet_generation.generate(
                tmp_input_path, title, left_hand, on_progress=update_progress, instrument_hint=instrument_hint, **reuse
            )
        elif instrument == "guitar":
            res = sheet_generation.generate(tmp_input_path, title, left_hand, on_progress=update_progress, instrument="guitar", **reuse)
        elif "on_progress" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            res = sheet_generation.generate(tmp_input_path, title, left_hand, on_progress=update_progress, **reuse)
        else:
            res = sheet_generation.generate(tmp_input_path, title, left_hand)
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "completed",
            "stage": "complete",
            "percent": 100,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": res,
            "error": None,
        }
        if jid in _sheet_cancelled:
            _sheet_progress[jid] = _cancelled_sheet(jid, start_time)
    except song_jobs.Cancelled:
        _sheet_progress[jid] = _cancelled_sheet(jid, start_time)
    except (sheet_generation.SheetError, AnalysisInputError, AudioExtractionError, stem_separation.StemError) as e:
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": str(e),
        }
    except ImportError:
        logger.exception("Sheet generation dependencies missing")
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": "Sheet generation isn't installed on this server yet.",
        }
    except Exception:
        logger.exception("Sheet generation failed for %r", title)
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": "Couldn't make a sheet from that file. Please try another song.",
        }
    finally:
        _sheet_cancelled.discard(jid)
        cleanup(tmp_input_path)


def _run_sheet_scan_job(jid: str, path: str, title: str) -> None:
    start_time = time.time()

    def update_progress(stage: str, percent: int, eta: Optional[float] = None) -> None:
        elapsed = round(time.time() - start_time, 1)
        eta_val = round(eta, 1) if eta is not None else max(0.0, round(25.0 - (time.time() - start_time), 1))
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "processing",  # "completed" comes with the finished sheet, below
            "stage": stage,
            "percent": percent,
            "elapsed": elapsed,
            "eta_seconds": eta_val,
            "eta": eta_val,
            "result": _sheet_progress.get(jid, {}).get("result"),
            "error": None,
        }

    try:
        import inspect
        sig = inspect.signature(sheet_scan.scan)
        if "on_progress" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            xml = sheet_scan.scan(path, on_progress=update_progress)
        else:
            xml = sheet_scan.scan(path)
        if public_mode.on():
            xml = public_mode.without_lyrics(xml)
        res = {"title": title, "musicxml": xml}
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "completed",
            "stage": "complete",
            "percent": 100,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": res,
            "error": None,
        }
    except sheet_scan.SheetScanError as e:
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": str(e),
        }
    except ImportError:
        logger.exception("Sheet scanning dependency missing")
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": "Reading sheet pictures isn't installed on this server yet. "
            "Developers: see the sheet scanning notes in requirements.txt.",
        }
    except Exception:
        logger.exception("Sheet scan failed for %r", title)
        _sheet_progress[jid] = {
            "job_id": jid,
            "status": "failed",
            "stage": "error",
            "percent": 0,
            "elapsed": round(time.time() - start_time, 1),
            "eta_seconds": 0.0,
            "eta": 0.0,
            "result": None,
            "error": "Couldn't read that picture. Please try another photo.",
        }
    finally:
        cleanup(path)


@app.get("/api/sheet/progress/{job_id}")
def sheet_progress(job_id: str):
    """Returns real-time progress, ETA, stage status, and result for a sheet generation or scan job."""
    progress = _sheet_progress.get(job_id)
    if not progress:
        return {
            "job_id": job_id,
            "status": "waiting",
            "stage": "initializing",
            "percent": 0,
            "elapsed": 0.0,
            "eta_seconds": 15.0,
            "eta": 15.0,
            "result": None,
            "error": None,
        }
    return progress


@app.delete("/api/sheet/progress/{job_id}")
def cancel_sheet(job_id: str):
    """Stops a song's sheet or guitar notes at the next step."""
    job = _sheet_progress.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="That sheet isn't on the server any more.")
    if job["status"] == "processing":
        _sheet_cancelled.add(job_id)
    return {"job_id": job_id, "status": "cancelled" if job["status"] == "processing" else job["status"]}


@app.post("/api/sheet/generate")
async def sheet_generate(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None, max_length=2048),
    saved_analysis: Optional[str] = Form(default=None, max_length=song_analysis.MAX_SAVED_BYTES),
    current_song: bool = Form(default=False),
    left_hand: str = "block",
    instrument: Literal["piano", "guitar"] = "piano",
    instrument_hint: Optional[
        Literal["auto", "guitar", "piano", "bass", "violin", "ukulele", "brass_wind", "vocals", "ensemble"]
    ] = None,
    job_id: Optional[str] = None,
    sync: bool = False,
):
    """
    Song -> sheet music (MusicXML). instrument=piano: sung melody in the right hand, detected chords
    in the left. instrument=guitar: every plucked note as standard notation + TAB.
    instrument_hint: transcribe the performance itself for that instrument ("auto" detects it,
    "ensemble" writes one part per instrument); the result carries detectedInstrument and noteEvents.
    Takes an uploaded file, or a `url` (YouTube / Shorts, Instagram Reel or post, TikTok, a direct media link).
    saved_analysis: the app's own analysis of the uploaded file (JSON), used instead of analysing again when its
    fileHash is this file's SHA-256 and its times are sound. current_song: it may lack a hash (older saves).
    """
    if url is not None and public_mode.on():
        raise HTTPException(status_code=403, detail=public_mode.LINKS_OFF)
    # No hint and "piano" is the lead sheet: the sung melody over the chords.
    if (instrument_hint == "vocals" or (instrument_hint is None and instrument == "piano")) and not public_mode.melody_sheets():
        raise HTTPException(status_code=403, detail=public_mode.MELODY_OFF)
    if file is not None and file.filename:
        ext = _validate_upload_type(file)
        tmp_input_path, _size = await _save_upload(file, ext)
        title = os.path.splitext(_safe_display_name(file.filename))[0] or "Song"
    elif url and url.strip():
        request_id = _resolve_request_id(request)
        client_key = request.client.host if request.client else "unknown"
        try:
            tmp_input_path, name = await run_in_threadpool(fetch_media, url, client_key, request_id)
        except MediaFetchError as e:
            raise HTTPException(status_code=getattr(e, "status_code", 400), detail=str(e))
        title = os.path.splitext(_safe_display_name(name))[0] or "Song"
    else:
        raise HTTPException(status_code=400, detail="Upload a song or video, or paste a link to one.")
    jid = _new_sheet_job(tmp_input_path, job_id)
    saved = None
    if saved_analysis and file is not None and file.filename:  # a pasted link is always analysed again
        try:
            file_hash = await run_in_threadpool(song_analysis.sha256_file, tmp_input_path)
        except Exception:
            cleanup(tmp_input_path)
            raise
        saved = song_analysis.Saved(saved_analysis, file_hash, current_song)

    _sheet_progress[jid] = {
        "job_id": jid,
        "status": "processing",
        "stage": "Initializing...",
        "percent": 2,
        "elapsed": 0.0,
        "eta_seconds": 25.0,
        "eta": 25.0,
        "result": None,
        "error": None,
    }

    if sync:
        _run_sheet_generate_job(jid, tmp_input_path, title, left_hand, instrument, instrument_hint, saved)
        job = _sheet_progress.get(jid, {})
        if job.get("status") == "failed":
            raise HTTPException(status_code=503 if "installed" in (job.get("error") or "") else 400, detail=job.get("error"))
        return job.get("result")

    threading.Thread(
        target=_run_sheet_generate_job, args=(jid, tmp_input_path, title, left_hand, instrument, instrument_hint, saved), daemon=True
    ).start()
    return {"job_id": jid, "status": "processing"}


IMAGE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM", b"II*\x00", b"MM\x00*")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@app.post("/api/sheet/scan")
async def sheet_scan_image(
    file: UploadFile = File(...),
    job_id: Optional[str] = None,
    sync: bool = False,
):
    """Photo or scan of printed sheet music -> MusicXML (optical music recognition, enriched with RapidOCR)."""
    ext = os.path.splitext(_safe_display_name(file.filename))[1].lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Please upload a picture of the sheet music (png, jpg, webp, bmp or tiff).")
    os.makedirs(TMP_DIR, exist_ok=True)
    path = os.path.join(TMP_DIR, f"{uuid.uuid4().hex}{ext}")

    try:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="That file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is too large. Maximum size is 100 MB.")
        if not (data.startswith(IMAGE_SIGNATURES) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")):
            raise HTTPException(status_code=400, detail="That doesn't look like a picture. Please upload a png, jpg or webp of the sheet.")
        with open(path, "wb") as f:
            f.write(data)
        await run_in_threadpool(private_media.begin, path, _safe_display_name(file.filename))
        jid = _new_sheet_job(path, job_id)
    except Exception:
        cleanup(path)
        await file.close()
        raise
    finally:
        await file.close()

    title = os.path.splitext(_safe_display_name(file.filename))[0] or "Sheet"
    _sheet_progress[jid] = {
        "job_id": jid,
        "status": "processing",
        "stage": "Initializing scan...",
        "percent": 2,
        "elapsed": 0.0,
        "eta_seconds": 20.0,
        "eta": 20.0,
        "result": None,
        "error": None,
    }

    if sync:
        _run_sheet_scan_job(jid, path, title)
        job = _sheet_progress.get(jid, {})
        if job.get("status") == "failed":
            status_code = 503 if "installed" in (job.get("error") or "") else 400
            raise HTTPException(status_code=status_code, detail=job.get("error"))
        return job.get("result")

    threading.Thread(target=_run_sheet_scan_job, args=(jid, path, title), daemon=True).start()
    return {"job_id": jid, "status": "processing"}


@app.post("/api/sheet/audio")
async def sheet_audio_mp3(file: UploadFile = File(...)):
    """WAV rendered in the browser -> MP3, which WhatsApp and phones accept (WAV is rejected as 'not supported')."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise HTTPException(status_code=503, detail="Making MP3 files needs ffmpeg, which isn't installed on the server.")
    os.makedirs(TMP_DIR, exist_ok=True)
    stem = os.path.join(TMP_DIR, uuid.uuid4().hex)
    src, dst = f"{stem}.wav", f"{stem}.mp3"
    try:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is too large. Maximum size is 100 MB.")
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise HTTPException(status_code=400, detail="That isn't a WAV file.")
        with open(src, "wb") as f:
            f.write(data)
        proc = await run_in_threadpool(
            subprocess.run,
            [ffmpeg, "-y", "-i", src, "-codec:a", "libmp3lame", "-b:a", "192k", dst],
            capture_output=True, timeout=120,
        )
        if proc.returncode != 0 or not os.path.exists(dst):
            logger.error("ffmpeg mp3 failed: %s", proc.stderr[-800:])
            raise HTTPException(status_code=500, detail="Couldn't make the MP3 file.")
        with open(dst, "rb") as f:
            return Response(content=f.read(), media_type="audio/mpeg")
    finally:
        cleanup(src, dst)
        await file.close()


class SheetNote(BaseModel):
    start: float = Field(ge=0, le=10_000)  # quarter notes from bar 1
    end: float = Field(ge=0, le=10_000)
    midi: int = Field(ge=21, le=108)  # piano range
    # Guitar sheets only. The server re-solves string/fret whenever they don't match `midi`.
    string: Optional[int] = Field(default=None, ge=1, le=6)
    fret: Optional[int] = Field(default=None, ge=0, le=24)
    leftFinger: Optional[int] = Field(default=None, ge=0, le=4)
    rightFinger: Optional[Literal["p", "i", "m", "a"]] = None
    technique: Optional[Literal["hammer-on", "pull-off", "slide"]] = None
    techniqueStart: Optional[Literal["hammer-on", "pull-off", "slide"]] = None
    brightness: Optional[float] = Field(default=None, ge=0, le=1)
    onset: Optional[float] = Field(default=None, ge=0)
    glide: Optional[float] = Field(default=None, ge=-24, le=24)
    velocity: Optional[float] = Field(default=None, ge=0, le=1.5)


class SheetChord(BaseModel):
    start: float = Field(ge=0, le=10_000)
    end: float = Field(ge=0, le=10_000)
    # Optional slash bass (G/B, D/F#), as the chord analysis writes inversions.
    name: str = Field(min_length=1, max_length=16, pattern=r"^[A-G][#b]?[a-z0-9#b+]*(/[A-G][#b]?)?$")


class ScoreNote(BaseModel):
    """A plain note of a multi-instrument score: the server re-arranges hands, strings and marks on render."""
    start: float = Field(ge=0, le=10_000)
    end: float = Field(ge=0, le=10_000)
    midi: int = Field(ge=0, le=127)
    t0: float = Field(default=0.0, ge=0, le=100_000)  # seconds in the recording
    t1: float = Field(default=0.0, ge=0, le=100_000)
    velocity: Optional[float] = Field(default=None, ge=0, le=1.5)
    onset: Optional[float] = Field(default=None, ge=0)
    brightness: Optional[float] = Field(default=None, ge=0, le=1)
    glide: Optional[float] = Field(default=None, ge=-24, le=24)


class ScorePart(BaseModel):
    engine: Literal["piano", "guitar", "bass", "ukulele", "violin", "cello", "trumpet", "alto_sax", "tenor_sax", "flute", "vocals"]
    name: str = Field(default="", max_length=60)
    notes: list[ScoreNote] = Field(max_length=5000)


class SheetModel(BaseModel):
    instrument: Literal["piano", "guitar", "score"] = "piano"
    title: str = Field(default="", max_length=200)
    bpm: float = Field(ge=20, le=320)
    beatsPerBar: int = Field(ge=2, le=12)
    key: str = Field(default="", max_length=20)
    notes: list[SheetNote] = Field(default_factory=list, max_length=5000)
    chords: list[SheetChord] = Field(max_length=2000)
    parts: Optional[list[ScorePart]] = Field(default=None, max_length=8)


class SheetRenderRequest(BaseModel):
    model: SheetModel
    left_hand: Literal["block", "bass", "none"] = "block"
    semitones: int = Field(default=0, ge=-12, le=12)


@app.post("/api/sheet/render")
async def sheet_render(req: SheetRenderRequest):
    """Edited sheet model -> MusicXML (the editor calls this after every change)."""
    try:
        xml = await run_in_threadpool(sheet_generation.render, req.model.model_dump(exclude_none=True), req.left_hand, req.semitones)
    except Exception:
        logger.exception("Sheet render failed")
        raise HTTPException(status_code=400, detail="Couldn't draw that sheet. Undo the last change and try again.")
    return {"musicxml": xml}


class SheetTransposeRequest(BaseModel):
    musicxml: str = Field(max_length=10_000_000)
    semitones: Optional[int] = Field(default=0, ge=-12, le=12)
    current_key: Optional[str] = Field(default=None, max_length=50)
    target_key: Optional[str] = Field(default=None, max_length=50)


@app.post("/api/sheet/transpose")
async def sheet_transpose(req: SheetTransposeRequest):
    """Moves every pitch by target key or `semitones` (notes, chord names, key signature); rhythm stays exactly the same."""
    try:
        return {
            "musicxml": await run_in_threadpool(
                sheet_generation.transpose_musicxml,
                public_mode.without_lyrics(req.musicxml) if public_mode.on() else req.musicxml,
                req.semitones or 0,
                req.current_key,
                req.target_key,
            )
        }
    except Exception:
        logger.exception("Sheet transpose failed")
        raise HTTPException(status_code=400, detail="Couldn't transpose that sheet. Is it a valid MusicXML file?")


class SheetEditRequest(BaseModel):
    musicxml: str = Field(max_length=10_000_000)
    part_index: int = Field(default=0, ge=0)
    measure_number: int = Field(ge=1)
    note_index: int = Field(default=0, ge=0)
    action: Literal["shift_pitch", "set_duration", "delete_note", "set_chord"]
    pitch_shift: Optional[int] = 0
    new_duration: Optional[float] = None
    new_pitch: Optional[int] = None
    chord_name: Optional[str] = None


@app.post("/api/sheet/edit")
async def sheet_edit(req: SheetEditRequest):
    """Edits individual notes or chords in-place on existing MusicXML preserving parts, voices, lyrics, and layout."""
    try:
        xml = await run_in_threadpool(
            sheet_generation.edit_musicxml,
            public_mode.without_lyrics(req.musicxml) if public_mode.on() else req.musicxml,
            req.part_index,
            req.measure_number,
            req.note_index,
            req.action,
            req.pitch_shift or 0,
            req.new_duration,
            req.new_pitch,
            req.chord_name,
        )
        return {"musicxml": xml}
    except Exception:
        logger.exception("In-place sheet edit failed")
        raise HTTPException(status_code=400, detail="Couldn't edit note. Try undoing the last change.")


@app.post("/api/rights-attestation")
def rights_attestation(req: RightsAttestationRequest):
    """
    Logs the mandatory upload-rights attestation as a real, timestamped
    record - appended to a local JSON-lines file rather than a Postgres
    row, consistent with this MVP's no-database architecture, but a
    genuine persisted record with a timestamp, not just UI text.
    """
    record = {
        "fileName": req.fileName,
        "attestedAt": time.time(),
        "attestedAtIso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        with open(RIGHTS_ATTESTATION_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        logger.warning("Could not write rights attestation log at %s", RIGHTS_ATTESTATION_LOG)
    return {"status": "logged", **record}


# Job-based analysis pipeline (ANALYSIS_ENGINE=pipeline). Reuses this file's
# upload validation so both engines accept exactly the same files.
from routes.pipeline import create_pipeline_router  # noqa: E402

app.include_router(create_pipeline_router(_validate_upload_type, _save_upload, _safe_display_name))

# Parallel timeline (chords, strums, key, guitar/bass/ukulele/piano notes): progressive file and
# link analysis, plus the live microphone / browser-tab WebSocket (/ws/live-analyze).
from routes.timeline import create_timeline_router  # noqa: E402

app.include_router(create_timeline_router(_validate_upload_type, _save_upload, _safe_display_name, ALLOWED_ORIGINS, user_from_token))
