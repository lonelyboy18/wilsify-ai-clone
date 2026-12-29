"""
Song analyses that go on when the page that started them is left or refreshed.

One worker takes them in turn, so a second song waits for the first (ANALYZE_WORKERS runs more at once). A job lives in
memory: after a restart its id is unknown, and the website then offers to try again. Who may ask about a job is decided
in public_gate.py.
"""
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)

KEEP_SECONDS = 2 * 60 * 60  # how long a finished job can still be opened
MAX_WAITING = 20
OVER = ("completed", "failed", "cancelled")


class Cancelled(Exception):
    """The user pressed Cancel, or left a page that waits for its own answer."""


class Full(Exception):
    def __init__(self):
        super().__init__("Too many songs are waiting. Please try again in a few minutes.")


@dataclass(eq=False)
class Job:
    name: str
    work: Callable[[Callable[[str, int], None]], dict]  # work(report) -> the finished analysis
    drop: Callable[[], None]  # deletes the upload of a job that never ran
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "queued"
    progress: int = 0
    result: Optional[dict] = None
    error: Optional[dict] = None  # {"status", "detail"}, safe to show
    seconds: float = 0.0
    ended: float = 0.0
    stop: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)


_jobs: dict[str, Job] = {}
_waiting: "queue.Queue[Job]" = queue.Queue()
_lock = threading.Lock()
_workers = 0


def _worker_count() -> int:
    try:
        return max(1, int(os.environ.get("ANALYZE_WORKERS", "1")))
    except ValueError:
        return 1


def start(job: Job) -> Job:
    """Puts the job in the queue. Raises Full, and then the caller still owns the upload."""
    global _workers
    now = time.time()
    with _lock:
        for old in [j for j in _jobs.values() if j.ended and now - j.ended > KEEP_SECONDS]:
            del _jobs[old.id]
        if sum(j.status == "queued" for j in _jobs.values()) >= MAX_WAITING:
            raise Full()
        _jobs[job.id] = job
        while _workers < _worker_count():
            _workers += 1
            threading.Thread(target=_work, daemon=True, name=f"song-worker-{_workers}").start()
    _waiting.put(job)
    return job


def get(job_id: str) -> Optional[Job]:
    return _jobs.get(job_id)


def forget(job_id: str) -> None:
    with _lock:
        _jobs.pop(job_id, None)


def cancel(job_id: str) -> Optional[Job]:
    """A waiting job is over at once. A running one stops at its next step."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job.status in OVER:
            return job
        job.stop.set()
        waiting = job.status == "queued"
        if waiting:
            _end(job, "cancelled")
    if waiting:
        job.drop()
    return job


def view(job: Job) -> dict:
    ahead = 0
    if job.status == "queued":
        with _lock:
            for other in _jobs.values():  # in the order they came
                if other is job:
                    break
                ahead += other.status in ("queued", "running")
    # A cancel that the running step hasn't noticed yet is already over for the user.
    status = "cancelled" if job.stop.is_set() and job.status == "running" else job.status
    return {"jobId": job.id, "name": job.name, "status": status, "stage": job.stage, "progress": job.progress, "ahead": ahead,
            "analysis": job.result if status == "completed" else None, "error": job.error}


def _end(job: Job, status: str) -> None:
    job.status, job.ended = status, time.time()
    job.done.set()


def _work() -> None:
    from fastapi import HTTPException

    while True:
        job = _waiting.get()
        with _lock:
            if job.status != "queued":
                continue
            job.status, job.stage = "running", "uploaded"

        def report(stage: str, percent: int) -> None:
            if job.stop.is_set():
                raise Cancelled()
            job.stage, job.progress = stage, percent

        began, status = time.perf_counter(), "failed"
        try:
            result = job.work(report)
            if not job.stop.is_set():
                job.result, job.stage, job.progress, status = result, "complete", 100, "completed"
            else:
                status = "cancelled"
        except Cancelled:
            status = "cancelled"
        except HTTPException as e:
            job.error = {"status": e.status_code, "detail": e.detail}
        except Exception:
            logger.exception("The analysis of %r failed", job.name)
            job.error = {"status": 500, "detail": "Analysis failed. Please try another file."}
        job.seconds = round(time.perf_counter() - began, 2)
        with _lock:
            _end(job, status)
        logger.info("Analysis job %s: %s in %.1f s", job.id, status, job.seconds)
