"""
Songs on the server in public mode: who owns them, and when they are deleted.

A song is one upload of one user's file (user id + SHA-256 of the file). Everything made from it hangs on it: the
upload, the WAV the player uses, stems, and the analysis and sheet jobs. All of it goes together:

    KEEP_SECONDS after the song was last used, MAX_SECONDS after it was uploaded, or when the user presses "Delete now".

A song that a job is working on is never deleted under it: "Delete now" hides it at once and the files go when the job
ends. A file Windows won't delete yet (still being played) is tried again on every round.

This lives in memory, like the app's jobs, so it is for one server process. After a restart nobody can open the old
files, and the cleaner removes them once they are KEEP_SECONDS old. Nothing here runs when public mode is off.
"""
import contextvars
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from services import audio_extract, public_mode

logger = logging.getLogger(__name__)

KEEP_SECONDS = 2 * 60 * 60
MAX_SECONDS = 6 * 60 * 60
CLEAN_EVERY_SECONDS = 5 * 60
UPLOADS_PER_USER = 20  # one more removes the user's least recently used upload, so nobody can fill the disk
LINK_SECONDS = 15 * 60
# Temporary files the services write straight into the system's temp folder.
TEMP_PREFIXES = ("wilsify-guitar-", "wilsify-vocals-", "wilsify-mono-", "wilsify_omr_")

current_user: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("public_user", default=None)
_link_secret = secrets.token_bytes(32)  # new on every start, so old links die with the old process


class SongDeleted(Exception):
    def __init__(self):
        super().__init__("You deleted this song. Upload it again to use it.")


@dataclass(eq=False)
class Song:
    user: str
    file_hash: str
    name: str
    created: float
    used: float
    files: set[str] = field(default_factory=set)  # files and folders to delete with the song
    held: dict[str, float] = field(default_factory=dict)  # input file of each running job -> when it started
    working: list[Callable[[], bool]] = field(default_factory=list)  # queued jobs: True while one still needs the files
    items: dict[tuple[str, str], Callable[[], None]] = field(default_factory=dict)  # (kind, id) -> forget it
    gone: bool = False  # the user deleted it, or its time is up: hidden now, files follow

    @property
    def busy(self) -> bool:
        self.working = [w for w in self.working if w()]
        return bool(self.held or self.working)


_lock = threading.RLock()
_songs: list[Song] = []


# ── uploads ────────────────────────────────────────────────────────────────

def rights_log_path() -> str:
    folder = os.environ.get("PIPELINE_DATA_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline_data")
    return os.environ.get("RIGHTS_LOG_PATH") or os.path.join(folder, "rights-log.jsonl")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def begin(path: str, name: str) -> None:
    """
    Called when an upload has been saved, before anything reads it: logs the rights tick, files the upload under the
    signed-in user and holds it until its job calls audio_extract.cleanup(path). Does nothing when public mode is off.
    """
    if not public_mode.on():
        return
    user = current_user.get()
    if not user:  # the gate lets nobody this far without signing in; refuse rather than keep an ownerless song
        raise PermissionError("An upload reached the server without a signed-in user.")
    file_hash = _sha256(path)
    now = time.time()
    log = rights_log_path()
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with _lock:
        # If this can't be written the upload fails: without the record there is no proof of the tick.
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"userId": user, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                                "fileHash": file_hash, "termsVersion": public_mode.TERMS_VERSION}) + "\n")
        mine = sorted((s for s in _songs if s.user == user and not s.gone), key=lambda s: s.used)
        for old in mine[:max(0, len(mine) - UPLOADS_PER_USER + 1)]:
            if not old.busy:
                _remove(old)
        # The same file sent again is a new song with its own clock, so the first one's hard limit still holds.
        _songs.append(Song(user, file_hash, name, now, now, files={path}, held={path: now}))


def song_of(path: str) -> Optional[Song]:
    with _lock:
        return next((s for s in _songs if path in s.files), None)


def _released(path: str) -> None:
    """audio_extract.cleanup() of a job's input: the job is over."""
    with _lock:
        for song in _songs:
            if song.held.pop(path, None) is not None:
                song.used = time.time()
                if song.gone:
                    _remove(song)
                return


audio_extract.on_cleanup.append(_released)


def attach(input_path: str, kind: str = "", item: str = "", files: tuple[str, ...] = (), forget: Callable[[], None] = lambda: None,
           working: Optional[Callable[[], bool]] = None) -> None:
    """Files something made from the upload `input_path` under the same song, e.g. ("audio", media_id) or ("sheet", job_id)."""
    if not public_mode.on():
        return
    with _lock:
        song = song_of(input_path)
        if song is None:
            raise SongDeleted()
        song.files.update(files)
        if kind:
            song.items[(kind, item)] = forget
        if working:
            song.working.append(working)


# ── who may open what ──────────────────────────────────────────────────────

def owns(user: Optional[str], kind: str, item: str, use: bool = False) -> bool:
    with _lock:
        song = next((s for s in _songs if (kind, item) in s.items and not s.gone), None)
        if song is None or (user is not None and song.user != user):
            return False
        if use:
            song.used = time.time()
        return True


def _signature(path: str, expires: int) -> str:
    return hmac.new(_link_secret, f"{path}\n{expires}".encode(), hashlib.sha256).hexdigest()


def sign(path: str) -> str:
    """
    A link a plain <audio> element can open: no sign-in token in it, only for this one file, dead after LINK_SECONDS.
    Only hand it to the owner. Deleting the song kills it at once.
    """
    expires = int(time.time()) + LINK_SECONDS
    return f"{path}?expires={expires}&signature={_signature(path, expires)}"


def link_is_valid(path: str, expires: str, signature: str) -> bool:
    if not (expires.isascii() and expires.isdigit() and len(expires) <= 12):
        return False
    if not hmac.compare_digest(_signature(path, int(expires)).encode(), signature.encode("utf-8", "replace")):
        return False
    return int(expires) > time.time()


def hide_signatures(record: logging.LogRecord) -> bool:
    """Log filter: uvicorn writes the whole address of each request, and a signed link still works for a few minutes."""
    if isinstance(record.args, tuple):
        record.args = tuple(re.sub(r"signature=[^&\s]*", "signature=hidden", a) if isinstance(a, str) else a for a in record.args)
    return True


# ── what the user sees ─────────────────────────────────────────────────────

def list_for(user: str) -> list[dict]:
    """One entry per file, the last used first."""
    with _lock:
        found: dict[str, dict] = {}
        for s in sorted(_songs, key=lambda s: -s.used):
            if s.user != user or s.gone:
                continue
            ends = min(s.used + KEEP_SECONDS, s.created + MAX_SECONDS)
            entry = found.setdefault(s.file_hash, {"fileHash": s.file_hash, "name": s.name, "uploadedAt": s.created, "busy": False, "deletedBy": ends})
            entry.update(busy=entry["busy"] or s.busy, deletedBy=max(entry["deletedBy"], ends))
        return list(found.values())


def delete_now(user: str, file_hash: str) -> Optional[str]:
    """"deleted", "deleting" (a job is still using it, or Windows is still playing it), or None if the user has no such song."""
    with _lock:
        mine = [s for s in _songs if s.user == user and s.file_hash == file_hash and not s.gone]
        if not mine:
            return None
        return "deleted" if all([_remove(s) for s in mine]) else "deleting"


# ── deleting ───────────────────────────────────────────────────────────────

def _delete(path: str) -> bool:
    try:
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return not os.path.exists(path)


def _remove(song: Song) -> bool:
    """Hides the song at once and deletes what no job is using. True when nothing is left."""
    song.gone = True
    if song.busy:
        return False
    for forget in song.items.values():
        forget()
    song.items.clear()
    song.files = {p for p in song.files if not _delete(p)}
    if song.files:
        return False
    if song in _songs:
        _songs.remove(song)
    return True


def _leftovers() -> list[str]:
    """Every file and folder of ours in the temp folders, whoever made it."""
    from services import stem_separation

    found: list[str] = []
    folders = {audio_extract.PLAYBACK_DIR, stem_separation.STEMS_DIR, os.path.join(stem_separation.STEMS_DIR, "uploads")}
    for folder in {audio_extract.TMP_DIR, *folders}:
        if os.path.isdir(folder):
            found += [p for p in (os.path.join(folder, n) for n in os.listdir(folder)) if p not in folders and not p.endswith(".jsonl")]
    temp = tempfile.gettempdir()
    found += [os.path.join(temp, n) for n in os.listdir(temp) if n.startswith(TEMP_PREFIXES)]
    return found


def clean(now: Optional[float] = None) -> None:
    """One round: songs whose time is up, then files no song knows (a crash, a restart, a download that was cut off)."""
    now = time.time() if now is None else now
    with _lock:
        for song in list(_songs):
            if song.gone or now - song.used > KEEP_SECONDS or now - song.created > MAX_SECONDS:
                if song.gone or not song.busy:
                    _remove(song)
        known = {p for s in _songs for p in s.files}
        # A running job's own temporary files are never older than the job itself.
        oldest_job = min((t for s in _songs for t in s.held.values()), default=now)
        queued = any(s.busy and not s.held for s in _songs)
        for path in _leftovers():
            try:
                changed = os.path.getmtime(path)
            except OSError:
                continue
            if path not in known and now - changed > KEEP_SECONDS and changed < oldest_job and not queued:
                _delete(path)


def start_cleaner(every: float = CLEAN_EVERY_SECONDS) -> threading.Event:
    """Cleans now and then every few minutes, until the returned event is set."""
    stop = threading.Event()

    def run() -> None:
        while True:
            try:
                clean()
            except Exception:
                logger.exception("Cleaning up old songs failed; trying again in %s s", every)
            if stop.wait(every):
                return

    threading.Thread(target=run, daemon=True, name="song-cleaner").start()
    return stop
