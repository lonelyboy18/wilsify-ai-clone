"""
The door in front of every route when public mode is on.

RULES names each route of the app once. A route that isn't named is refused, so a new one stays shut until someone has
decided who may use it (tests/test_public_mode.py also fails until then). The gate runs before the route reads anything,
so a refused upload is never stored. It also stops bodies that are too big and callers that ask too often.
When public mode is off the gate does nothing at all.

Limits count per signed-in user, else per network address. Behind a proxy the server has to be told to trust it (uvicorn
--proxy-headers --forwarded-allow-ips=<proxy>), or every visitor looks like the same address.
"""
import re
import threading
import time
from collections import deque
from typing import Callable, NamedTuple, Optional

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, QueryParams
from starlette.responses import JSONResponse

from services import private_media, public_mode, stem_separation

RIGHTS_HEADER = "x-rights-confirmed"  # the terms version the user ticked
TOO_BIG = "That is too large for this server."
TOO_MANY = "Too many requests. Please wait a minute and try again."
MB = 1024 * 1024
UPLOAD_BYTES = 110 * MB  # the 100 MB file limit of main.py, plus the form around it and the saved analysis
WINDOW_SECONDS = 60
TICK_FIRST = "Please tick \"I have the right to use this file\" before uploading."


class Rule(NamedTuple):
    access: str  # open | sign-in | owner | blocked | socket (the route checks the sign-in in its first message)
    rights: bool = False  # takes a user's song or sheet photo: the tick is needed too
    kind: str = ""  # owner: what the id in the address names
    link: bool = False  # owner: a short-lived signed link works as well, for <audio>
    message: str = public_mode.NOT_AVAILABLE
    stems: bool = False  # blocked until the stems page is switched on, then this rule
    body: int = MB  # the most bytes a request may send
    per_minute: int = 0  # requests per user (or address) and minute; 0 = no limit here. main.py limits the song routes.


OPEN, SIGN_IN, UPLOAD = Rule("open"), Rule("sign-in"), Rule("sign-in", rights=True, body=UPLOAD_BYTES)
OFF, NO_LINKS, NO_LYRICS = Rule("blocked"), Rule("blocked", message=public_mode.LINKS_OFF), Rule("blocked", message=public_mode.LYRICS_OFF)

RULES: dict[tuple[str, str], Rule] = {
    ("GET", "/api/health"): OPEN,
    ("GET", "/api/config"): OPEN,
    ("GET", "/api/pipeline/info"): OPEN,  # tells the website which engine to use
    # These work on what the browser sends (chord names, notes) and keep nothing.
    ("POST", "/api/export/midi"): Rule("open", body=2 * MB, per_minute=30),
    ("POST", "/api/export/pdf"): Rule("open", body=4 * MB, per_minute=30),
    # The sheet editor calls these after every change.
    ("POST", "/api/sheet/render"): Rule("open", body=4 * MB, per_minute=120),
    ("POST", "/api/sheet/transpose"): Rule("open", body=12 * MB, per_minute=60),
    ("POST", "/api/sheet/edit"): Rule("open", body=12 * MB, per_minute=120),
    # Both can ask Google's paid AI. They share one daily limit per user, see ai_tutor.PUBLIC_QUOTA.
    ("POST", "/api/tutor/ask"): Rule("sign-in", per_minute=20),
    ("POST", "/api/assistant"): Rule("sign-in", per_minute=20),
    ("GET", "/api/tutor/quota"): SIGN_IN,
    # Songs and sheet photos.
    ("POST", "/api/analyze"): UPLOAD,
    ("POST", "/api/analyze/stream"): UPLOAD,
    ("POST", "/api/pitch-shift"): UPLOAD,
    ("POST", "/api/sheet/generate"): UPLOAD,  # the route refuses its link field
    ("POST", "/api/sheet/scan"): UPLOAD,
    ("POST", "/api/timeline/file"): UPLOAD,  # the route refuses its lyrics field
    ("POST", "/api/sheet/audio"): Rule("sign-in", body=UPLOAD_BYTES, per_minute=10),  # the app's own sheet playback, WAV to MP3, kept only while it converts
    ("WEBSOCKET", "/ws/live-analyze"): Rule("socket"),  # microphone: nothing is stored
    # What was made from them.
    ("GET", "/api/uploads"): SIGN_IN,
    ("DELETE", "/api/uploads/{file_hash}"): SIGN_IN,  # looks only among the user's own songs
    ("POST", "/api/audio/{media_id}/link"): Rule("owner", kind="audio"),
    ("GET", "/api/audio/{media_id}"): Rule("owner", kind="audio", link=True),
    ("GET", "/api/analyze/jobs/{job_id}"): Rule("owner", kind="analysis"),
    ("DELETE", "/api/analyze/jobs/{job_id}"): Rule("owner", kind="analysis"),
    ("GET", "/api/sheet/progress/{job_id}"): Rule("owner", kind="sheet"),
    ("DELETE", "/api/sheet/progress/{job_id}"): Rule("owner", kind="sheet"),
    ("GET", "/api/timeline/jobs/{job_id}"): Rule("owner", kind="timeline"),
    ("GET", "/api/timeline/jobs/{job_id}/events"): Rule("owner", kind="timeline"),
    # Links.
    ("POST", "/api/fetch-media"): NO_LINKS,
    ("GET", "/api/youtube/search"): NO_LINKS,
    ("POST", "/api/timeline/url"): NO_LINKS,
    # Lyrics and translations.
    ("POST", "/api/lyrics/transcribe"): NO_LYRICS,
    ("POST", "/api/lyrics/transcribe/upload"): NO_LYRICS,
    ("GET", "/api/lyrics/job/{job_id}"): NO_LYRICS,
    ("DELETE", "/api/lyrics/job/{job_id}"): NO_LYRICS,
    ("POST", "/api/lyrics/translate"): NO_LYRICS,
    ("POST", "/api/audio/change-language"): NO_LYRICS,
    # The stems page: PUBLIC_STEMS=1 brings it back once an approved splitter is in place.
    ("POST", "/api/stems/analyze"): Rule("sign-in", rights=True, stems=True, body=UPLOAD_BYTES),
    ("POST", "/api/stems/separate"): Rule("sign-in", stems=True),  # the route checks who owns the upload
    ("GET", "/api/stems/job/{job_id}"): Rule("owner", kind="stems", stems=True),
    ("DELETE", "/api/stems/job/{job_id}"): Rule("owner", kind="stems", stems=True),
    ("GET", "/api/stems/job/{job_id}/stems"): Rule("owner", kind="stems", stems=True),
    ("GET", "/api/stems/job/{job_id}/file/{stem}"): Rule("owner", kind="stems", stems=True),  # the page loads it with the sign-in
    # Built on models that may not be used commercially.
    ("POST", "/api/pipeline/jobs"): OFF,
    ("GET", "/api/pipeline/jobs/{job_id}"): OFF,
    ("GET", "/api/pipeline/health"): OFF,
    # Uploads are logged by private_media.begin() instead, with the file's hash and the user.
    ("POST", "/api/rights-attestation"): OFF,
}
_PATTERNS = [(method, re.compile(re.sub(r"\{\w+\}", "([^/]+)", path) + r"\Z"), rule) for (method, path), rule in RULES.items()]


def rule_for(method: str, path: str) -> tuple[Optional[Rule], str]:
    """(rule in force now, the id in the address)."""
    for m, pattern, rule in _PATTERNS:
        if m == method and (found := pattern.match(path)):
            if rule.stems and not stem_separation.page_on():
                rule = OFF
            return rule, found.group(1) if found.groups() else ""
    return None, ""


_asked: dict[tuple[str, str], deque] = {}
_asked_lock = threading.Lock()


def _too_often(path: str, who: str, limit: int) -> bool:
    now = time.time()
    with _asked_lock:
        if len(_asked) > 10_000:  # forget callers whose minute is over
            for k in [k for k, times in _asked.items() if now - times[-1] > WINDOW_SECONDS]:
                del _asked[k]
        times = _asked.setdefault((path, who), deque())
        while times and now - times[0] > WINDOW_SECONDS:
            times.popleft()
        if len(times) >= limit:
            return True
        times.append(now)
        return False


def _capped(receive, limit: int):
    """`receive` that stops a body at `limit` bytes, also when it came without a (true) Content-Length."""
    seen = 0

    async def read():
        nonlocal seen
        message = await receive()
        seen += len(message.get("body") or b"")
        if seen > limit:
            raise HTTPException(status_code=413, detail=TOO_BIG)
        return message
    return read


def _refuse(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse({"detail": message, "code": code}, status_code=status)


class PublicGate:
    """`user_of` turns a sign-in token into a user id, or raises HTTPException. It is the only source of user ids."""

    def __init__(self, app, user_of: Callable[[str], str]):
        self.app, self.user_of = app, user_of

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not public_mode.on():
            return await self.app(scope, receive, send)
        method = "WEBSOCKET" if scope["type"] == "websocket" else scope["method"]
        rule, item = rule_for(method, scope["path"])
        if method == "WEBSOCKET":
            if rule is None or rule.access != "socket":
                return await send({"type": "websocket.close", "code": 1008})
            return await self.app(scope, receive, send)

        if rule is None:
            return await _refuse(404, "Not found.", "not_found")(scope, receive, send)
        if rule.access == "blocked":
            return await _refuse(403, rule.message, "not_available")(scope, receive, send)
        headers = Headers(scope=scope)
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > rule.body:
            return await _refuse(413, TOO_BIG, "too_big")(scope, receive, send)
        receive = _capped(receive, rule.body)
        if rule.access == "open":
            address = f"address:{(scope.get('client') or ('unknown',))[0]}"
            if rule.per_minute and _too_often(scope["path"], address, rule.per_minute):
                return await _refuse(429, TOO_MANY, "too_many")(scope, receive, send)
            return await self.app(scope, receive, send)

        if rule.link:
            query = QueryParams(scope.get("query_string", b""))
            if "signature" in query:
                if not private_media.link_is_valid(scope["path"], query.get("expires", ""), query["signature"]):
                    return await _refuse(403, "This link has expired.", "link_expired")(scope, receive, send)
                if not private_media.owns(None, rule.kind, item, use=True):
                    return await _refuse(404, "Not found.", "not_found")(scope, receive, send)
                return await self.app(scope, receive, send)

        scheme, _, token = headers.get("authorization", "").partition(" ")
        try:
            user = await run_in_threadpool(self.user_of, token.strip() if scheme.lower() == "bearer" else "")
        except HTTPException as e:
            return await _refuse(e.status_code, e.detail, "sign_in")(scope, receive, send)
        if rule.rights and headers.get(RIGHTS_HEADER) != public_mode.TERMS_VERSION:
            return await _refuse(428, TICK_FIRST, "rights")(scope, receive, send)
        # The same answer for "not yours" and "doesn't exist", so ids can't be tried out.
        if rule.access == "owner" and not private_media.owns(user, rule.kind, item, use=rule.link or rule.stems):
            return await _refuse(404, "Not found.", "not_found")(scope, receive, send)
        if rule.per_minute and _too_often(scope["path"], user, rule.per_minute):
            return await _refuse(429, TOO_MANY, "too_many")(scope, receive, send)
        scope.setdefault("state", {})["user_id"] = user
        private_media.current_user.set(user)
        await self.app(scope, receive, send)
