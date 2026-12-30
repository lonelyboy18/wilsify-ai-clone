"""
Timeline API: progressive file/link analysis and live microphone / browser-tab analysis.

    POST /api/timeline/file   multipart `file`  -> 200 {job_id, events_url, poll_url, first_chunk}
                              The first 15 s of timeline_slices are in the response itself
                              (~1-2 s on a laptop CPU); the rest is analysed in the background.
    POST /api/timeline/url    {"url": "..."}    -> 202 {job_id, events_url, poll_url}
                              Download (media_fetch rules: SSRF checks, one link at a time per
                              client), then a "media" event with the playback URL, then chunks.
    GET  /api/timeline/jobs/{id}?after=N        -> {status, events after index N, error}
    GET  /api/timeline/jobs/{id}/events         -> text/event-stream of the same events (SSE);
                              ?after=N resumes. Events: media | chunk | complete | error.
    WS   /ws/live-analyze                       -> live frames, ~25 per second of audio

WebSocket protocol. Client first sends a text JSON start message
    {"type": "start", "access_token": "<only in public mode>", "sample_rate": 48000, "format": "f32" | "s16", "channels": 1,
     "source": "microphone" | "browser_tab", "instrument": "guitar" | "bass" | "ukulele" | "piano"}
then binary PCM blocks (little-endian, interleaved), and {"type": "stop"} to finish. The
server answers {"type": "ready", "update_hz": 25, ...}, then {"type": "frame", ...} messages
(see services/pipeline/live.py) and {"type": "error", "code", "message"} on a bad block.
Connections whose Origin is not one of the app's allowed origins are refused (a page on
another site must not be able to open this socket with the user's cookies).
"""

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from services import private_media, public_mode
from services.audio_extract import cleanup
from services.pipeline.errors import PipelineError

logger = logging.getLogger(__name__)

JOB_TTL_SECONDS = 30 * 60
MAX_JOBS = 50
WORKERS = 2
SSE_POLL_SECONDS = 0.1
SSE_KEEPALIVE_SECONDS = 15.0
MAX_TIMELINE_SECONDS = 15 * 60


class UrlRequest(BaseModel):
    url: str
    lyrics: bool = False  # also transcribe the vocals (Demucs + faster-whisper; slow, optional)


@dataclass
class TimelineJob:
    id: str
    created: float = field(default_factory=time.time)
    status: str = "running"  # running | completed | failed
    events: list[dict] = field(default_factory=list)
    error: Optional[dict] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, event: dict) -> None:
        with self.lock:
            self.events.append(event)

    def since(self, after: int) -> list[dict]:
        with self.lock:
            return list(self.events[max(0, after):])


class TimelineJobs:
    """In-memory jobs (events kept JOB_TTL_SECONDS); analysis runs on a small thread pool."""

    def __init__(self, orchestrator_factory: Callable[[], object]):
        self.make_orchestrator = orchestrator_factory
        self.jobs: dict[str, TimelineJob] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="timeline")

    def create(self) -> TimelineJob:
        with self.lock:
            now = time.time()
            for jid in [j for j, job in self.jobs.items() if now - job.created > JOB_TTL_SECONDS]:
                del self.jobs[jid]
            if len(self.jobs) >= MAX_JOBS:
                raise HTTPException(status_code=429, detail="The timeline analyser is busy. Please try again in a minute.")
            job = TimelineJob(id=uuid.uuid4().hex)
            self.jobs[job.id] = job
            return job

    def get(self, job_id: str) -> Optional[TimelineJob]:
        return self.jobs.get(job_id)

    def fail(self, job: TimelineJob, code: str, message: str) -> None:
        job.error = {"code": code, "message": message}
        job.add({"type": "error", **job.error})
        job.status = "failed"

    def run_rest(self, job: TimelineJob, orchestrator, chunks, lyrics: Optional[Callable[[], dict]] = None) -> None:
        """
        Consumes the remaining chunks of an orchestrator stream, then (optionally) the lyrics
        event, then the final summary: "complete" stays the last event a client sees.
        """
        try:
            for chunk in chunks:
                job.add(chunk.model_dump())
            if lyrics is not None:
                job.add(_jsonable(lyrics()))
            job.add(_jsonable(orchestrator.finish()))
            job.status = "completed"
        except PipelineError as e:
            self.fail(job, e.code, e.message)
        except Exception:
            logger.exception("Timeline job %s failed", job.id)
            self.fail(job, "internal_error", "The timeline analysis failed on this audio.")


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


def lyrics_event(mono: np.ndarray, sr: int) -> dict:
    """
    {"type": "lyrics", "status": ok | unavailable | no_vocals | failed, "words": [...]}: the
    vocal stem (Demucs) transcribed by faster-whisper. Never raises: lyrics are optional.
    """
    from services.pipeline.audio_intelligence import LyricsUnavailable, faster_whisper_available, transcribe_vocals

    if public_mode.on():
        return {"type": "lyrics", "status": "unavailable", "words": [], "message": public_mode.LYRICS_OFF}
    if not faster_whisper_available():
        return {"type": "lyrics", "status": "unavailable", "words": [],
                "message": "Lyrics need faster-whisper on the server (pip install faster-whisper)."}
    try:
        from services import stem_separation as ss
        from services.pipeline.audio_ingest import resample

        mix = resample(np.asarray(mono, dtype=np.float32), sr, ss.SAMPLE_RATE)
        stereo = np.stack([mix, mix])
        # Without the separator the whole mix is transcribed: less accurate, but still lyrics.
        vocals = stereo if not ss.available() else ss.separate(stereo)["vocals"]
        if ss.level_db(vocals, stereo) < ss.SILENT_DB:
            return {"type": "lyrics", "status": "no_vocals", "words": []}
        words, language = transcribe_vocals(vocals.mean(axis=0), ss.SAMPLE_RATE)
        return {"type": "lyrics", "status": "ok", "language": language, "words": words}
    except LyricsUnavailable as e:
        return {"type": "lyrics", "status": "unavailable", "words": [], "message": str(e)}
    except Exception:
        logger.exception("Timeline lyrics failed")
        return {"type": "lyrics", "status": "failed", "words": [], "message": "The lyrics could not be transcribed."}


def _read_audio(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return audio, int(sr)


def create_timeline_router(
    validate_upload: Callable[[UploadFile], str],
    save_upload: Callable[[UploadFile, str], Awaitable[tuple[str, int]]],
    display_name: Callable[[Optional[str]], str],
    allowed_origins: list[str],
    user_of: Optional[Callable[[str], str]] = None,  # sign-in token -> user id, or HTTPException; needed in public mode
    *,
    orchestrator_factory: Optional[Callable[[], object]] = None,
) -> APIRouter:
    from services.pipeline.timeline import TimelineOrchestrator, default_btc_provider, default_song_analyzer

    def default_factory():
        return TimelineOrchestrator(btc_provider=default_btc_provider(), song_analyzer=default_song_analyzer())

    jobs = TimelineJobs(orchestrator_factory or default_factory)
    router = APIRouter(tags=["timeline"])
    router.jobs = jobs  # tests reach in

    def links(job_id: str) -> dict:
        return {"job_id": job_id, "events_url": f"/api/timeline/jobs/{job_id}/events",
                "poll_url": f"/api/timeline/jobs/{job_id}"}

    # ── files ──────────────────────────────────────────────────────────
    @router.post("/api/timeline/file")
    async def timeline_file(file: UploadFile = File(...), lyrics: bool = Form(False)):
        if lyrics and public_mode.on():
            raise HTTPException(status_code=403, detail=public_mode.LYRICS_OFF)
        ext = validate_upload(file)
        upload_path, _size = await save_upload(file, ext)
        try:
            job = jobs.create()
            private_media.attach(upload_path, "timeline", job.id, forget=lambda: jobs.jobs.pop(job.id, None))
        except Exception:
            cleanup(upload_path)
            raise
        name = display_name(file.filename)

        def start():
            """Decode, analyse the first chunk here; the rest goes to the pool."""
            from services.pipeline.audio_ingest import ingest_file

            workdir = os.path.join(os.path.dirname(upload_path), f"timeline_{job.id}")
            try:
                audio = ingest_file(upload_path, workdir, file_name=name, max_seconds=MAX_TIMELINE_SECONDS)
            finally:
                cleanup(upload_path)
            try:
                orch = jobs.make_orchestrator()
                chunks = orch.stream(audio.analysis_audio, audio.analysis_sr)
                first = next(chunks)
                job.add(first.model_dump())
                words = (lambda: lyrics_event(audio.analysis_audio, audio.analysis_sr)) if lyrics else None
                if first.is_last and words is None:
                    job.add(_jsonable(orch.finish()))
                    job.status = "completed"
                else:
                    jobs.pool.submit(jobs.run_rest, job, orch, chunks, words)
                return first, audio.warnings
            finally:
                import shutil
                shutil.rmtree(workdir, ignore_errors=True)

        try:
            first, warnings = await run_in_threadpool(start)
        except PipelineError as e:
            jobs.fail(job, e.code, e.message)
            raise HTTPException(status_code=422, detail=e.message)
        except Exception:
            logger.exception("Timeline analysis could not start")
            jobs.fail(job, "internal_error", "Could not analyse that file.")
            raise HTTPException(status_code=500, detail="Could not analyse that file. Please try another one.")
        return {**links(job.id), "status": job.status, "file_name": name, "warnings": warnings,
                "first_chunk": first.model_dump()}

    # ── links ──────────────────────────────────────────────────────────
    @router.post("/api/timeline/url", status_code=202)
    async def timeline_url(req: UrlRequest, request: Request):
        url = (req.url or "").strip()
        if not url or len(url) > 2048:
            raise HTTPException(status_code=400, detail="Please paste a valid link to a video or song.")
        job = jobs.create()
        client = request.client.host if request.client else "unknown"

        def work():
            from services.audio_extract import AudioExtractionError, normalize_for_playback
            from services.media_fetch import MediaFetchError, fetch_media

            try:
                local, title = fetch_media(url, client_key=client)
            except MediaFetchError as e:
                jobs.fail(job, "media_fetch_failed", str(e))
                return
            try:
                media_id, wav = normalize_for_playback(local)
            except AudioExtractionError as e:
                jobs.fail(job, "decode_failed", str(e))
                return
            finally:
                cleanup(local)
            job.add({"type": "media", "title": title, "playback_url": f"/api/audio/{media_id}"})
            audio, sr = _read_audio(wav)  # the playback copy itself: one clock for player and timeline
            if audio.shape[0] / sr > MAX_TIMELINE_SECONDS:
                jobs.fail(job, "audio_too_long", f"That audio is longer than {MAX_TIMELINE_SECONDS // 60} minutes.")
                return
            orch = jobs.make_orchestrator()
            words = None
            if req.lyrics:
                from services.pipeline.audio_ingest import to_mono
                words = lambda: lyrics_event(to_mono(audio), sr)  # noqa: E731
            jobs.run_rest(job, orch, orch.stream(audio, sr), words)

        def guarded():
            try:
                work()
            except Exception:
                logger.exception("Timeline link job %s failed", job.id)
                jobs.fail(job, "internal_error", "The timeline analysis failed on this link.")

        jobs.pool.submit(guarded)
        return JSONResponse(status_code=202, content={**links(job.id), "status": job.status})

    # ── progress ───────────────────────────────────────────────────────
    def require(job_id: str) -> TimelineJob:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="That timeline job doesn't exist (or has expired).")
        return job

    @router.get("/api/timeline/jobs/{job_id}")
    def timeline_job(job_id: str, after: int = 0):
        job = require(job_id)
        events = job.since(after)
        return {"job_id": job.id, "status": job.status, "next": after + len(events), "events": events,
                "error": job.error}

    @router.get("/api/timeline/jobs/{job_id}/events")
    async def timeline_events(job_id: str, request: Request, after: int = 0):
        job = require(job_id)

        async def stream():
            sent = max(0, after)
            idle = 0.0
            while True:
                events = job.since(sent)
                for ev in events:
                    yield f"id: {sent}\nevent: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                    sent += 1
                    idle = 0.0
                if job.status != "running" and not job.since(sent):
                    return
                if await request.is_disconnected():
                    return
                await asyncio.sleep(SSE_POLL_SECONDS)
                idle += SSE_POLL_SECONDS
                if idle >= SSE_KEEPALIVE_SECONDS:
                    yield ": keep-alive\n\n"
                    idle = 0.0

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ── live ───────────────────────────────────────────────────────────
    @router.websocket("/ws/live-analyze")
    async def live_analyze(ws: WebSocket):
        from services.pipeline.live import LiveTimelineSession, UPDATE_SECONDS

        origin = ws.headers.get("origin")
        if origin and origin not in allowed_origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            start = json.loads(await ws.receive_text())
            if start.get("type") != "start":
                raise ValueError("first message must be a start message")
            if public_mode.on():  # a browser can't send a sign-in header with a socket, and the token must stay out of the address
                try:
                    await run_in_threadpool(user_of, str(start.get("access_token") or ""))
                except HTTPException as e:
                    await ws.send_json({"type": "error", "code": "sign_in", "message": e.detail})
                    await ws.close(code=1008)
                    return
                if start.get("source") == "browser_tab":
                    await ws.send_json({"type": "error", "code": "not_available", "message": public_mode.TAB_AUDIO_OFF})
                    await ws.close(code=1008)
                    return
            session = LiveTimelineSession(
                int(start.get("sample_rate", 48000)), source_type=start.get("source", "microphone"),
                instrument=start.get("instrument", "guitar"), sample_format=start.get("format", "f32"),
                channels=int(start.get("channels", 1)))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            await ws.send_json({"type": "error", "code": "bad_start", "message": f"Could not start: {e}"})
            await ws.close(code=1003)
            return
        except PipelineError as e:
            await ws.send_json({"type": "error", "code": e.code, "message": e.message})
            await ws.close(code=1003)
            return
        await ws.send_json({"type": "ready", "update_hz": round(1 / UPDATE_SECONDS), "sample_rate":
                            session.buffer.sample_rate, "source": session.source_type,
                            "instrument": session.instrument})
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("text") is not None:
                    if json.loads(msg["text"]).get("type") == "stop":
                        await ws.send_json({"type": "stopped", "time": round(session.buffer.time, 3)})
                        await ws.close()
                        return
                    continue
                data = msg.get("bytes")
                if not data:
                    continue
                try:
                    frames = await run_in_threadpool(session.push, data)
                except PipelineError as e:
                    await ws.send_json({"type": "error", "code": e.code, "message": e.message})
                    continue
                for frame in frames:
                    await ws.send_text(json.dumps(frame))
                if session.expired:
                    await ws.send_json({"type": "error", "code": "session_too_long",
                                        "message": "Live sessions are limited to one hour. Start a new one."})
                    await ws.close()
                    return
        except WebSocketDisconnect:
            return

    return router
