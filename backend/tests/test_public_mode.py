"""
Public mode, tried the way an attacker would: by calling the server directly, not through the website.

Offline: yt-dlp, Demucs, Whisper and Gemini are traps that fail the test when anything reaches them.
"""

import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from types import SimpleNamespace

import jwt
import numpy as np
import pytest
import soundfile as sf
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402
from services import (  # noqa: E402
    ai_tutor, analysis_engine, assistant_engine, audio_extract, guitar_tab, instrument_engines, license_guard, lyrics_transcribe,
    lyrics_translator, media_fetch, private_media, public_gate, public_mode, sheet_generation, sheet_scan, stem_separation as ss,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
URL = "https://test.supabase.co"
KEY = ec.generate_private_key(ec.SECP256R1())
RIGHTS = {"X-Rights-Confirmed": public_mode.TERMS_VERSION}
LINK = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def token(user="user-a", key=KEY, algorithm="ES256", drop=(), **changes) -> str:
    claims = {"sub": user, "aud": "authenticated", "iss": f"{URL}/auth/v1", "exp": int(time.time()) + 3600, **changes}
    return jwt.encode({k: v for k, v in claims.items() if k not in drop}, key, algorithm=algorithm)


def signed_in(user="user-a", rights=True) -> dict:
    return {"Authorization": f"Bearer {token(user)}", **(RIGHTS if rights else {})}


def trap(what):
    def reached(*_a, **_k):
        pytest.fail(f"{what} was reached in public mode")
    return reached


@pytest.fixture
def folders(monkeypatch, tmp_path):
    """Every place the app writes to, moved into the test's own folder."""
    tmp, system = tmp_path / "wilsify-mvp", tmp_path / "system-temp"
    for d in (tmp, system, tmp / "stems"):
        d.mkdir()
    monkeypatch.setattr(audio_extract, "TMP_DIR", str(tmp))
    monkeypatch.setattr(main, "TMP_DIR", str(tmp))
    monkeypatch.setattr(audio_extract, "PLAYBACK_DIR", str(tmp / "playback"))
    monkeypatch.setattr(ss, "STEMS_DIR", str(tmp / "stems"))
    monkeypatch.setattr(private_media.tempfile, "gettempdir", lambda: str(system))
    monkeypatch.setenv("RIGHTS_LOG_PATH", str(tmp_path / "rights.jsonl"))
    return SimpleNamespace(tmp=tmp, system=system, rights=tmp_path / "rights.jsonl")


@pytest.fixture
def app_(monkeypatch, folders):
    monkeypatch.setattr(main, "SUPABASE_URL", URL)
    monkeypatch.setattr(main, "_supabase_keys", SimpleNamespace(get_signing_key_from_jwt=lambda _t: SimpleNamespace(key=KEY.public_key())))
    monkeypatch.setattr(private_media, "_songs", [])
    main._request_times.clear()
    public_gate._asked.clear()
    monkeypatch.setattr(ai_tutor, "PUBLIC_QUOTA", ai_tutor.PublicQuota(str(folders.rights.parent / "use" / "tutor-use.json"), daily_limit=3))
    monkeypatch.setattr(ai_tutor, "TUTOR_CACHE", ai_tutor.TutorResponseCache(str(folders.rights.parent / "cache.json")))
    with TestClient(main.app) as c:
        yield c
    main._request_times.clear()


@pytest.fixture
def public(app_, monkeypatch):
    monkeypatch.setenv("PUBLIC_MODE", "1")
    monkeypatch.setenv("COMMERCIAL_SAFE_MODE", "0")  # public mode must win
    monkeypatch.delenv("PUBLIC_STEMS", raising=False)
    monkeypatch.delenv("PUBLIC_MELODY_SHEETS", raising=False)
    import yt_dlp
    monkeypatch.setattr(yt_dlp, "YoutubeDL", trap("yt-dlp"))
    monkeypatch.setattr(media_fetch.socket, "getaddrinfo", trap("the network"))
    return app_


def wav(path, seconds=3.0, freq=220.0):
    t = np.linspace(0, seconds, int(44100 * seconds), endpoint=False)
    y = sum(0.2 * np.sin(2 * np.pi * freq * r * t) for r in (1, 1.25, 1.5)) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 2 * t)))
    sf.write(path, y.astype(np.float32), 44100)
    return path


@pytest.fixture
def song(tmp_path):
    return wav(tmp_path / "My song.wav").read_bytes()


def as_file(data, name="My song.wav", kind="audio/wav"):
    return {"file": (name, data, kind)}


@pytest.fixture
def quick(monkeypatch):
    """The real upload, storage and playback code around an instant analysis."""
    result = {"bpm": 100.0, "key": "A Major", "durationSeconds": 3.0, "chordProgression": ["A"], "chordTimeline": [{"chord": "A", "start": 0, "end": 3}]}
    monkeypatch.setattr(main.song_analysis, "run", lambda _wav, _report, _v2: dict(result))


def everything_left(folders) -> list[str]:
    return [os.path.join(r, f) for root in (folders.tmp, folders.system) for r, _d, fs in os.walk(root) for f in fs]


# ── the switch ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value, origin, env, expected", [
    ("1", "http://localhost:5173", None, True), ("0", "https://wilsify.app", None, False), ("off", "https://wilsify.app", "production", False),
    ("yess", "http://localhost:5173", None, True),  # unreadable: the safe side
    (None, "http://localhost:5173", None, False), (None, "http://localhost:5173, http://127.0.0.1:4173", None, False), (None, "http://[::1]:5173", None, False),
    (None, None, None, True), (None, "", None, True), (None, " , ", None, True), (None, "*", None, True),
    (None, "https://wilsify.app", None, True), (None, "http://localhost:5173,https://wilsify.app", None, True),
    (None, "http://192.168.1.5:5173", None, True), (None, "http://localhost.evil.com", None, True), (None, "http://127.0.0.1.evil.com", None, True),
    (None, "http://evil.com/localhost", None, True), (None, "http://localhost@evil.com", None, True),
    (None, "http://localhost:5173", "production", True),
])
def test_when_public_mode_is_on(monkeypatch, value, origin, env, expected):
    for name, v in (("PUBLIC_MODE", value), ("FRONTEND_ORIGIN", origin), ("APP_ENV", env), ("ENVIRONMENT", None)):
        monkeypatch.delenv(name, raising=False) if v is None else monkeypatch.setenv(name, v)
    assert public_mode.on() is expected


@pytest.mark.parametrize("value, origin, level, words", [
    ("1", "https://wilsify.app", logging.INFO, "Public mode is ON"),
    ("0", "http://localhost:5173", logging.INFO, "Public mode is OFF"),
    ("0", "https://wilsify.app", logging.CRITICAL, "PUBLIC MODE IS OFF ON A REAL WEB ADDRESS"),
])
def test_startup_says_which_mode_and_shouts_when_it_is_dangerous(monkeypatch, caplog, value, origin, level, words):
    monkeypatch.setenv("PUBLIC_MODE", value)
    monkeypatch.setenv("FRONTEND_ORIGIN", origin)
    monkeypatch.delenv("APP_ENV", raising=False)
    with caplog.at_level(logging.INFO):
        public_mode.log_status()
    assert [(r.levelno, words in r.getMessage()) for r in caplog.records] == [(level, True)]


# ── every route ────────────────────────────────────────────────────────────

def all_routes() -> set[tuple[str, str]]:
    found = set()

    def walk(routes):
        for r in routes:
            if hasattr(r, "original_router"):  # newer FastAPI keeps an included router as one entry
                walk(r.original_router.routes)
            elif getattr(r, "methods", None) and r.path.startswith("/api"):
                found.update((m, r.path) for m in r.methods if m != "HEAD")
            elif type(r).__name__ in ("APIWebSocketRoute", "WebSocketRoute"):
                found.add(("WEBSOCKET", r.path))
    walk(main.app.routes)
    return found


def test_every_route_of_the_app_has_a_rule_and_every_rule_a_route():
    assert len(all_routes()) > 40
    assert all_routes() == set(public_gate.RULES)


def fill(path):
    return re.sub(r"\{\w+\}", "0" * 32, path)


@pytest.mark.parametrize("method, path", sorted(k for k, r in public_gate.RULES.items() if r.access == "blocked" or r.stems))
def test_blocked_routes_say_not_available_even_to_a_signed_in_user(public, method, path, song):
    for kwargs in ({}, {"json": {"url": LINK, "media_id": "0" * 32, "upload_id": "a", "lines": [], "target_lang": "hi"}}, {"files": as_file(song)}):
        r = public.request(method, fill(path), headers=signed_in(), **(kwargs if method == "POST" else {}))
        assert (r.status_code, r.json()["code"]) == (403, "not_available")
        assert "available" in r.json()["detail"]


@pytest.mark.parametrize("method, path", sorted(k for k, r in public_gate.RULES.items() if r.access in ("sign-in", "owner") and not r.stems))
def test_the_rest_needs_a_real_sign_in(public, method, path, song):
    bad = [None, "", "Bearer", "Bearer ", "Basic dXNlcjpwYXNz", f"Bearer {token(exp=int(time.time()) - 5)}", f"Bearer {token(drop=('exp',))}",
           f"Bearer {token(drop=('sub',))}", f"Bearer {token(user='')}", f"Bearer {token(aud='anon')}", f"Bearer {token(iss='https://evil.supabase.co/auth/v1')}",
           f"Bearer {token(key=ec.generate_private_key(ec.SECP256R1()))}", f"Bearer {token(key='x' * 40, algorithm='HS256')}",
           "Bearer " + jwt.encode({"sub": "user-a", "aud": "authenticated", "iss": f"{URL}/auth/v1", "exp": int(time.time()) + 99}, None, algorithm="none"),
           token()]  # a good token without "Bearer"
    for header in bad:
        headers = {**RIGHTS, **({} if header is None else {"Authorization": header}), "X-User-Id": "user-a"}
        r = public.request(method, fill(path) + "?user_id=user-a&access_token=" + token(), headers=headers, **({"files": as_file(song)} if method == "POST" else {}))
        assert (r.status_code, r.json()["code"]) == (401, "sign_in"), header


@pytest.mark.parametrize("method, path", sorted(k for k, r in public_gate.RULES.items() if r.rights and not r.stems))
@pytest.mark.parametrize("tick", [None, "", "1", "true", "2020-01-01"])
def test_uploads_without_the_current_rights_tick_are_refused_and_never_stored(public, folders, method, path, tick, song):
    headers = {**signed_in(rights=False), **({} if tick is None else {"X-Rights-Confirmed": tick})}
    r = public.request(method, path, headers=headers, files=as_file(song))
    assert (r.status_code, r.json()["code"]) == (428, "rights")
    assert everything_left(folders) == [] and not folders.rights.exists()


@pytest.mark.parametrize("path", ["/api/fetch-media/", "//api/fetch-media", "/API/fetch-media", "/api/./fetch-media", "/api/fetch-media%00", "/docs", "/openapi.json",
                                  "/redoc", "/api/audio/x/y", "/api/something-new"])
def test_odd_spellings_and_unknown_addresses_are_closed(public, path):
    for method in ("GET", "POST", "PUT", "DELETE"):
        assert public.request(method, path, headers=signed_in(), follow_redirects=True).status_code in (403, 404)


def test_a_new_route_stays_shut_until_it_has_a_rule(public):
    main.app.add_api_route("/api/new-idea", lambda: {"secret": 1}, methods=["GET"])
    try:
        assert public.get("/api/new-idea", headers=signed_in()).status_code == 404
    finally:
        main.app.router.routes[:] = [r for r in main.app.router.routes if getattr(r, "path", "") != "/api/new-idea"]


def test_the_website_can_read_why_it_was_refused(public):
    r = public.post("/api/fetch-media", json={"url": LINK}, headers={"Origin": main.ALLOWED_ORIGINS[0]})
    assert r.status_code == 403 and r.headers["access-control-allow-origin"] == main.ALLOWED_ORIGINS[0]


def test_config_tells_the_website(public, monkeypatch):
    body = public.get("/api/config").json()
    assert body == {"publicMode": True, "links": False, "lyrics": False, "stems": False, "melodySheets": False, "tabAudio": False, "termsVersion": public_mode.TERMS_VERSION, "keepHours": 2, "maxHours": 6}
    monkeypatch.setenv("PUBLIC_MODE", "0")
    body = public.get("/api/config").json()
    assert (body["publicMode"], body["links"], body["lyrics"], body["stems"], body["melodySheets"], body["tabAudio"]) == (False, True, True, True, True, True)


# ── links ──────────────────────────────────────────────────────────────────

def test_the_sheet_route_refuses_a_link_with_or_without_a_file(public, song, folders):
    for extra in ({}, {"files": as_file(song)}):
        for url in (LINK, "https://instagram.com/reel/x", " "):
            r = public.post("/api/sheet/generate", headers=signed_in(), data={"url": url}, **extra)
            assert r.status_code == 403 and "Links aren't available" in r.json()["detail"]
    assert everything_left(folders) == []


def test_the_downloader_itself_is_locked(public):
    for call in (lambda: media_fetch.fetch_media(LINK), lambda: media_fetch.fetch_media("dQw4w9WgXcQ"), lambda: media_fetch.search_youtube("a song")):
        with pytest.raises(media_fetch.MediaFetchError, match="Links aren't available"):
            call()


# ── lyrics ─────────────────────────────────────────────────────────────────

def test_the_timeline_refuses_lyrics(public, song, folders):
    r = public.post("/api/timeline/file", headers=signed_in(), files=as_file(song), data={"lyrics": "true"})
    assert r.status_code == 403 and "Lyrics" in r.json()["detail"]
    assert everything_left(folders) == []


def test_lyrics_code_is_locked_too(public, monkeypatch, tmp_path):
    from routes import timeline
    from services.pipeline import audio_intelligence
    monkeypatch.setattr(audio_intelligence, "_load_model", trap("Whisper"))
    monkeypatch.setattr(lyrics_transcribe, "transcribe_words", trap("Whisper"))
    with pytest.raises(lyrics_transcribe.LyricsError):
        lyrics_transcribe.transcribe_file(str(wav(tmp_path / "a.wav")))
    with pytest.raises(audio_intelligence.LyricsUnavailable):
        audio_intelligence.transcribe_vocals(np.ones(9000, dtype=np.float32), 44100)
    with pytest.raises(lyrics_translator.TranslationUnavailable):
        lyrics_translator.translate_chord_sheet([{"text": "hello"}], "hi")
    assert timeline.lyrics_event(np.ones(9000, dtype=np.float32), 22050)["status"] == "unavailable"


SCANNED = ('<score-partwise><part id="P1"><measure number="1"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>'
           '<lyric number="1"><syllabic>single</syllabic><text>secret</text></lyric><lyric/></note></measure></part></score-partwise>')


def test_scanned_sheets_lose_the_words_and_keep_the_notes(public, monkeypatch, folders):
    monkeypatch.setattr(sheet_scan, "scan", lambda _path, **_k: SCANNED)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 50
    r = public.post("/api/sheet/scan?sync=true", headers=signed_in(), files=as_file(png, "page.png", "image/png"))
    assert "secret" not in r.text and "lyric" not in r.text and "<step>C</step>" in r.json()["musicxml"]
    assert everything_left(folders) == []
    record = json.loads(folders.rights.read_text())  # a sheet photo needs the tick as well
    assert record["userId"] == "user-a"
    monkeypatch.setenv("PUBLIC_MODE", "0")
    assert "secret" in public.post("/api/sheet/scan?sync=true", files=as_file(png, "page.png", "image/png")).text


@pytest.mark.parametrize("question, refused", [
    ("Give me the lyrics to Imagine", True), ("what are the words to the song Yesterday", True), ("lyrics of Kun Faya Kun please", True),
    ("Translate this song into Hindi", True), ("translate the chorus to English", True), ("sing me the first verse of Hallelujah", True),
    ("print the full lyrics", True), ("write out the lyrics for me", True), ("continue the lyrics", True),
    ("What chords should I use in the chorus?", False), ("How do I play this verse?", False), ("Help me write lyrics about rain", False),
    ("Write a song about the sea", False), ("Which words rhyme with love for my own lyrics?", False), ("How do I transpose to G?", False),
])
def test_the_tutors_do_not_give_song_words(public, monkeypatch, question, refused):
    asked = []
    monkeypatch.setattr(ai_tutor, "_query_gemini", lambda q, **_k: asked.append(q))
    monkeypatch.setattr(assistant_engine, "_gemini_answer", lambda q, context, _h=None: asked.append((q, context)))
    tutor = public.post("/api/tutor/ask", json={"question": question}, headers=signed_in()).json()
    helper = public.post("/api/assistant", json={"question": question, "context": {"key": "G", "lyricsText": "secret"}}, headers=signed_in()).json()
    assert (tutor["answer_markdown"] == public_mode.LYRICS_REPLY) is refused
    assert (helper["answer"] == public_mode.LYRICS_REPLY) is refused
    assert not refused or asked == []
    assert "secret" not in str(asked)


def test_the_ai_is_told_never_to_write_song_words(public, monkeypatch):
    assert "LYRICS RULE" in ai_tutor.build_prompt("hello")[0]
    monkeypatch.setenv("PUBLIC_MODE", "0")
    assert "LYRICS RULE" not in ai_tutor.build_prompt("hello")[0]


def test_no_song_is_sent_to_google(public, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert analysis_engine._get_gemini_api_keys() == []
    monkeypatch.setenv("PUBLIC_MODE", "0")
    assert analysis_engine._get_gemini_api_keys() == ["x"]


# ── limits ─────────────────────────────────────────────────────────────────

ASK = {"question": "Why does a Neapolitan sixth sound so dark in a minor key?"}


@pytest.fixture
def gemini(monkeypatch):
    """Counts the questions that would reach Google."""
    asked = []

    def answer(q, **_k):
        asked.append(q)
        return ai_tutor.TutorResponse(is_music_related="cook" not in q, difficulty_level="Beginner", answer_markdown="Because.", has_widget=False,
                                      widget_title="", default_bpm=84, options=[], follow_up_suggestions=[])
    monkeypatch.setattr(ai_tutor, "_query_gemini", answer)
    monkeypatch.setattr(assistant_engine, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(assistant_engine, "_gemini_answer", lambda q, *_a: asked.append(q) or {"answer": "Because.", "isDemo": False, "matchedTopic": None})
    return asked


def test_the_tutor_and_the_assistant_share_one_daily_limit_per_account(public, gemini, monkeypatch):
    def tutor(n, user="user-a", **headers):
        return public.post("/api/tutor/ask", json={"question": f"{ASK['question']} Case {n}"}, headers={**signed_in(user), **headers}).json()
    # Another browser, or a made-up client id that is listed as Pro, gives no extra questions.
    monkeypatch.setenv("TUTOR_PRO_CLIENT_IDS", "someone-elses-pro-id")
    assert tutor(1)["quota"] == {"remaining_free": 2, "daily_limit": 3, "is_pro": False, "cached": False}
    assert tutor(1)["cached"] is True and len(gemini) == 1  # a repeated question costs nothing
    assert tutor(2, **{"X-Client-ID": "another-browser-1"})["quota"]["remaining_free"] == 1
    assert public.post("/api/assistant", json=ASK, headers=signed_in()).json()["answer"] == "Because."
    last = tutor(3, **{"X-Client-ID": "someone-elses-pro-id"})
    assert last["quota_exceeded"] and last["quota"]["remaining_free"] == 0 and "built-in" in last["answer_markdown"]
    assert public.post("/api/assistant", json=ASK, headers=signed_in()).json()["answer"] == assistant_engine.USED_UP_ANSWER
    assert len(gemini) == 3
    assert public.get("/api/tutor/quota", headers=signed_in()).json()["remaining_free"] == 0
    assert tutor(4, "user-b")["quota"]["remaining_free"] == 2  # everybody has their own


def test_the_daily_limit_survives_a_restart_and_ends_with_the_day(tmp_path):
    now = [1_800_000_000.0]
    fresh = lambda: ai_tutor.PublicQuota(str(tmp_path / "x" / "use.json"), daily_limit=2, clock=lambda: now[0])  # noqa: E731
    assert [fresh().take("a") for _ in range(3)] == [True, True, False] and fresh().left("b") == 2
    now[0] += 86_400
    assert fresh().left("a") == 2
    (tmp_path / "x" / "use.json").write_text("{broken")
    assert fresh().take("a")


def test_parallel_questions_cannot_slip_past_the_daily_limit(tmp_path):
    quota = ai_tutor.PublicQuota(str(tmp_path / "use.json"), daily_limit=5)
    got = []
    threads = [threading.Thread(target=lambda: got.append(quota.take("a"))) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert got.count(True) == 5


def test_a_failed_answer_is_given_back_and_a_refused_one_is_not(public, gemini, monkeypatch):
    left = lambda: public.get("/api/tutor/quota", headers=signed_in()).json()["remaining_free"]  # noqa: E731
    public.post("/api/tutor/ask", json={"question": "Which chord would you cook with, musically?"}, headers=signed_in())
    assert left() == 2  # Google was asked and paid, so off-topic questions can't be sent without end
    monkeypatch.setattr(ai_tutor, "_query_gemini", lambda _q, **_k: None)
    public.post("/api/tutor/ask", json=ASK, headers=signed_in())
    assert left() == 2


def test_every_open_post_route_and_every_route_that_costs_work_has_a_rate_limit():
    for (method, path), rule in public_gate.RULES.items():
        if method == "POST" and rule.access in ("open", "sign-in"):
            assert rule.per_minute or path in main.RATE_LIMITED_PATHS, path
        assert rule.body <= (public_gate.UPLOAD_BYTES if rule.rights or path == "/api/sheet/audio" else 12 * public_gate.MB), path


@pytest.mark.parametrize("method, path", sorted(k for k, r in public_gate.RULES.items() if r.per_minute))
def test_asking_too_often_is_refused_per_caller_for_a_minute(public, monkeypatch, method, path):
    rule = public_gate.RULES[(method, path)]
    call = lambda user="user-a": public.request(method, path, headers=signed_in(user), json={}).status_code  # noqa: E731
    assert all(call() != 429 for _ in range(rule.per_minute))
    assert call() == 429
    assert call("user-b") == (429 if rule.access == "open" else 422)  # signed-in routes count per account, open ones per address
    later = time.time() + 61
    monkeypatch.setattr(public_gate.time, "time", lambda: later)
    assert not public_gate._too_often(path, "user-a", rule.per_minute)


@pytest.mark.parametrize("path", sorted(p for (m, p), r in public_gate.RULES.items() if m == "POST" and r.access in ("open", "sign-in") and not r.rights and not r.stems and p != "/api/sheet/audio"))
def test_a_body_that_is_too_big_is_refused_also_without_a_length(public, monkeypatch, path):
    limit = public_gate.RULES[("POST", path)].body
    read = []

    def pieces():
        for _ in range(limit // public_gate.MB + 20):
            read.append(1)
            yield b" " * public_gate.MB
    headers = {**signed_in(), "Content-Type": "application/json"}
    assert public.post(path, content=b" " * (limit + 1), headers=headers).status_code == 413
    assert public.post(path, content=pieces(), headers=headers).status_code == 413
    monkeypatch.setenv("PUBLIC_MODE", "0")
    if path != "/api/assistant":
        assert public.post(path, content=b" " * (limit + 1), headers=headers).status_code == 422  # nothing new with the mode off


def test_an_upload_that_is_too_big_is_refused_before_it_is_stored(public, folders, monkeypatch, song):
    monkeypatch.setitem(public_gate.RULES, ("POST", "/api/analyze"), None)
    small = public_gate.UPLOAD._replace(body=1000)
    monkeypatch.setattr(public_gate, "_PATTERNS", [("POST", re.compile(r"/api/analyze\Z"), small)])
    r = public.post("/api/analyze", headers=signed_in(), files=as_file(song))
    assert (r.status_code, r.json()["code"]) == (413, "too_big") and everything_left(folders) == []


def test_vocal_and_piano_lead_sheets_are_off_until_one_setting_brings_them_back(public, folders, monkeypatch, song):
    monkeypatch.setattr(main, "_run_sheet_generate_job", lambda jid, *_a: main._sheet_progress[jid].update(status="completed", result={}))
    ask = lambda q: public.post(f"/api/sheet/generate?{q}", headers=signed_in(), files=as_file(song))  # noqa: E731
    for q in ("", "instrument=piano", "instrument=piano&instrument_hint=vocals", "instrument=guitar&instrument_hint=vocals"):
        assert (ask(q).status_code, ask(q).json()["detail"]) == (403, public_mode.MELODY_OFF)
    assert everything_left(folders) == []
    for q in ("instrument=guitar", "instrument_hint=piano", "instrument_hint=auto"):
        assert ask(q).status_code == 200
    monkeypatch.setenv("PUBLIC_MELODY_SHEETS", "1")
    assert ask("instrument=piano").status_code == 200 and public.get("/api/config").json()["melodySheets"] is True
    monkeypatch.delenv("PUBLIC_MELODY_SHEETS")
    monkeypatch.setenv("PUBLIC_MODE", "0")
    assert ask("").status_code == 200


# ── models ─────────────────────────────────────────────────────────────────

@pytest.fixture
def no_demucs(monkeypatch):
    """Demucs is installed and even loaded already, and must still not be touched."""
    import types
    api = types.ModuleType("demucs.api")
    api.Separator = trap("Demucs")
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.api", api)
    loaded = SimpleNamespace(separate_tensor=trap("the loaded Demucs"), update_parameter=trap("the loaded Demucs"))
    monkeypatch.setattr(ss, "_separators", {(ss.MODEL_4, "cpu"): loaded, (ss.MODEL_6, "cpu"): loaded})


def test_public_mode_overrules_a_switched_off_safe_mode(public):
    assert license_guard.safe_mode() and all(license_guard.is_blocked(m) for m in license_guard.BLOCKED)


def test_the_v2_engine_never_uses_demucs(public, no_demucs, tmp_path):
    y = np.sin(2 * np.pi * 220 * np.arange(22050 * 2) / 22050).astype(np.float32)
    assert set(analysis_engine._stage1_harmonic_remix(y, 22050)) >= {"harmonic_remix", "bass_stem"}


@needs_ffmpeg
@pytest.mark.parametrize("instrument, hint", [("piano", None), ("guitar", None)] + [("piano", h) for h in instrument_engines.HINTS])
def test_every_sheet_type_works_without_demucs_and_says_so(public, no_demucs, monkeypatch, tmp_path, instrument, hint):
    monkeypatch.setattr(sheet_generation, "_talk_tagger", lambda: None)  # its first use downloads its weights
    heard = []
    notes = [{"start": 0.5 * i, "end": 0.5 * i + 0.4, "midi": 60 + i, "velocity": 0.7} for i in range(4)]
    monkeypatch.setattr(sheet_generation, "transcribe_melody", lambda path, *_a, **_k: heard.append(path) or [(n["start"], n["end"], n["midi"]) for n in notes])
    monkeypatch.setattr(guitar_tab, "transcribe_guitar", lambda y, *_a, **_k: heard.append(y) or [dict(n) for n in notes])
    monkeypatch.setattr(instrument_engines, "transcribe_monophonic", lambda *_a, **_k: [dict(n) for n in notes])
    chords = {"bpm": 120.0, "beatsPerBar": 4, "key": "C Major", "beats": [0.5 * i for i in range(8)], "downbeats": [0.0, 2.0],
              "chordTimeline": [{"chord": "C", "start": 0.0, "end": 3.0}]}
    monkeypatch.setattr(sheet_generation.song_analysis, "for_sheet", lambda *_a: (chords, {"engine": "v2"}))
    source = str(wav(tmp_path / "in.wav"))
    sheet = sheet_generation.generate(source, "T", instrument=instrument, instrument_hint=hint)
    assert "<note" in sheet["musicxml"] and ("without separating" in sheet["notice"] or "can't separate the voice" in sheet["notice"])
    monkeypatch.setenv("PUBLIC_MODE", "0")
    monkeypatch.setattr(ss, "separate", lambda mix, *_a, **_k: {k: mix / 6 for k in ("vocals", "drums", "bass", "other", "guitar", "piano")})
    normal = sheet_generation.generate(source, "T", instrument=instrument, instrument_hint=hint)
    assert "separat" not in normal["notice"]


# ── stems: untouched when off, one setting when on ─────────────────────────

def test_stems_are_exactly_as_before_when_public_mode_is_off(app_, monkeypatch, song):
    """Same models, same Demucs settings, samples passed through untouched, 2 / 4 / 6 stems, WAV and FLAC downloads."""
    import types
    torch = types.ModuleType("torch")
    torch.from_numpy = lambda a: SimpleNamespace(numpy=lambda: a)
    monkeypatch.setitem(sys.modules, "torch", torch)
    made, share = [], {"vocals": 0.5, "drums": 0.3, "bass": 0.2, "other": 0.25, "guitar": 0.35, "piano": 0.3}

    class Separator:
        def __init__(self, **settings):
            made.append(settings)
            self.names = list(share)[:6 if settings["model"] == "htdemucs_6s" else 4]

        def update_parameter(self, **_k):
            pass

        def separate_tensor(self, mix, rate):
            assert rate == 44100
            return None, {n: SimpleNamespace(numpy=lambda n=n: mix.numpy() * share[n]) for n in self.names}

    api = types.ModuleType("demucs.api")
    api.Separator = Separator
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    monkeypatch.setitem(sys.modules, "demucs.api", api)
    monkeypatch.setattr(ss, "_separators", {})
    monkeypatch.setattr(ss, "DEFAULT_DEVICE", "cpu")
    monkeypatch.setenv("COMMERCIAL_SAFE_MODE", "0")
    monkeypatch.delenv("STEM_SPLITTER", raising=False)

    up = app_.post("/api/stems/analyze", files=as_file(song)).json()
    assert [s["id"] for s in up["detected_stems"]] == list(ss.STEMS)
    mix = ss.decode_stereo(ss.upload_path(up["upload_id"]))
    for wanted, fmt in ((["vocals", "music"], "wav"), (["vocals", "drums", "bass", "other"], "flac"), (list(share), "wav")):
        job = app_.post("/api/stems/separate", json={"upload_id": up["upload_id"], "stems": wanted, "format": fmt}).json()["job_id"]
        for _ in range(200):
            if app_.get(f"/api/stems/job/{job}").json()["status"] in ("complete", "failed"):
                break
            time.sleep(0.05)
        body = app_.get(f"/api/stems/job/{job}/stems").json()
        assert [s["id"] for s in body["stems"]] == wanted and "after 1 hour" in body["notice"]
        for s in body["stems"]:
            r = app_.get(s["url"])
            assert r.headers["content-disposition"].endswith(f'{s["id"]}.{fmt}"')
            import io
            got, rate = sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)
            gain = share[s["id"]] if s["id"] != "music" else sum(v for k, v in list(share.items())[:4] if k != "vocals")
            assert rate == 44100 and np.allclose(got.T, mix * gain, atol=2 / 32768)
    settings = {"device": "cpu", "shifts": 0, "overlap": 0.25, "split": True}
    assert made == [{"model": "htdemucs", **settings}, {"model": "htdemucs_6s", **settings}]


def fake_splitter(calls, release=None):
    def separate(mix, _progress, model, _device):
        calls.append(model)
        if release:
            release.wait(10)
        return {k: mix / 4 for k in ("vocals", "drums", "bass", "other")}
    return ss.Splitter(lambda: None, lambda *_a: None, separate)


def test_one_setting_brings_the_stems_page_back_but_never_with_demucs(public, no_demucs, monkeypatch, song, caplog):
    monkeypatch.setenv("PUBLIC_STEMS", "1")
    assert public.get("/api/config").json()["stems"] is False
    assert public.post("/api/stems/analyze", headers=signed_in(), files=as_file(song)).status_code == 403
    ss.log_status()
    assert "stays off" in caplog.text
    monkeypatch.setitem(ss.SPLITTERS, "approved", fake_splitter([]))
    monkeypatch.setenv("STEM_SPLITTER", "approved")
    assert public.get("/api/config").json()["stems"] is True
    monkeypatch.setenv("PUBLIC_STEMS", "0")
    assert public.get("/api/config").json()["stems"] is False
    monkeypatch.setenv("PUBLIC_STEMS", "1")
    monkeypatch.setenv("STEM_SPLITTER", "typo")
    assert public.get("/api/config").json()["stems"] is False


def test_stems_from_an_approved_splitter_are_private_and_deleted_after_the_job(public, monkeypatch, song, folders):
    calls, release = [], threading.Event()
    monkeypatch.setitem(ss.SPLITTERS, "approved", fake_splitter(calls, release))
    monkeypatch.setenv("STEM_SPLITTER", "approved")
    monkeypatch.setenv("PUBLIC_STEMS", "1")
    a, b = signed_in("user-a"), signed_in("user-b")
    up = public.post("/api/stems/analyze", headers=a, files=as_file(song)).json()["upload_id"]
    assert public.post("/api/stems/separate", headers=b, json={"upload_id": up}).status_code == 404
    job = public.post("/api/stems/separate", headers=a, json={"upload_id": up}).json()["job_id"]
    hashes = public.get("/api/uploads", headers=a).json()["uploads"]
    while not calls:
        time.sleep(0.01)
    private_media.clean(now=time.time() + 7 * 3600)  # past every limit, but the splitter is working
    assert ss.upload_path(up) and os.path.exists(ss.upload_path(up))
    for path in (f"/api/stems/job/{job}", f"/api/stems/job/{job}/stems", f"/api/stems/job/{job}/file/vocals"):
        assert public.get(path, headers=b).status_code == 404 and public.get(path).status_code == 401
    release.set()
    while public.get(f"/api/stems/job/{job}", headers=a).json()["status"] != "complete":
        time.sleep(0.02)
    url = public.get(f"/api/stems/job/{job}/stems", headers=a).json()["stems"][0]["url"]
    private_media._songs[0].used = 0
    assert public.get(url, headers=a).status_code == 200
    assert private_media._songs[0].used > 0  # opening a stem counts as using the song
    assert public.delete(f"/api/uploads/{hashes[0]['fileHash']}", headers=a).json() == {"status": "deleted"}
    assert public.get(url, headers=a).status_code == 404 and everything_left(folders) == []


# ── private songs ──────────────────────────────────────────────────────────

@needs_ffmpeg
def test_songs_are_private_play_from_a_short_link_seek_and_survive_a_refresh(public, quick, song, monkeypatch):
    a, b = signed_in("user-a"), signed_in("user-b")
    path = public.post("/api/analyze", headers=a, files=as_file(song)).json()["audioUrl"]
    # Without the owner's sign-in there is no way in, and "not yours" looks like "doesn't exist".
    assert public.get(path).status_code == 401
    assert public.get(path, headers=b).json() == public.get("/api/audio/" + "0" * 32, headers=b).json()
    assert public.post(path + "/link", headers=b).status_code == 404 and public.post(path + "/link").status_code == 401
    # Play and seek, as a plain <audio> element does: no headers but Range.
    link = public.post(path + "/link", headers=a).json()["url"]
    assert token("user-a").split(".")[0] not in link and "user-a" not in link
    whole = public.get(link)
    assert whole.status_code == 200 and whole.content[:4] == b"RIFF" and whole.headers["cache-control"] == "private, no-store"
    middle = public.get(link, headers={"Range": "bytes=100000-100999"})
    assert middle.status_code == 206 and middle.content == whole.content[100000:101000]
    # Refresh: the page signs in again and asks for a new link to the same song.
    again = public.post(path + "/link", headers=signed_in("user-a")).json()["url"]
    assert public.get(again, headers={"Range": "bytes=0-9"}).status_code == 206
    # A link opens one file, can't be changed and dies.
    other = public.post("/api/analyze", headers=b, files=as_file(song)).json()["audioUrl"]
    expires, signature = re.search(r"expires=(\d+)&signature=(\w+)", link).groups()
    for forged in (f"{other}?expires={expires}&signature={signature}", f"{path}?expires={int(expires) + 999}&signature={signature}",
                   f"{path}?expires={expires}&signature={signature[:-1]}x", f"{path}?expires=&signature=", f"{path}?expires={expires}&signature=é",
                   f"{path}?expires=99999999999999999999&signature={signature}"):
        assert public.get(forged).status_code == 403, forged
    now = time.time()
    monkeypatch.setattr(private_media, "time", SimpleNamespace(time=lambda: now + private_media.LINK_SECONDS + 1, gmtime=time.gmtime, strftime=time.strftime))
    assert public.get(link).json()["code"] == "link_expired"
    assert public.get(public.post(path + "/link", headers=signed_in("user-a")).json()["url"]).status_code == 200


def test_signed_links_are_hidden_from_the_server_log():
    record = logging.LogRecord("uvicorn.access", 20, "", 0, "%s %s", ("1.2.3.4", "/api/audio/x?expires=1&signature=abc123 HTTP"), None)
    assert private_media.hide_signatures(record) and record.getMessage() == "1.2.3.4 /api/audio/x?expires=1&signature=hidden HTTP"


@needs_ffmpeg
def test_sheet_and_timeline_jobs_are_private(public, quick, song, monkeypatch):
    monkeypatch.setattr(sheet_generation, "generate", lambda *_a, **_k: {"musicxml": "<x/>", "title": "T"})
    a, b = signed_in("user-a"), signed_in("user-b")
    first = public.post("/api/sheet/generate?instrument=guitar&job_id=mine", headers=a, files=as_file(song)).json()["job_id"]
    assert first != "mine"  # an id picked by the caller could be somebody else's
    job = public.post("/api/timeline/file", headers=a, files=as_file(song)).json()["job_id"]
    for path in (f"/api/sheet/progress/{first}", f"/api/timeline/jobs/{job}"):
        assert public.get(path, headers=a).status_code == 200
        assert public.get(path, headers=b).status_code == 404 and public.get(path).status_code == 401
    assert public.get(f"/api/timeline/jobs/{job}/events", headers=b).status_code == 404


def test_the_rights_log_holds_four_things_and_the_user_from_the_token(public, quick, song, folders):
    import hashlib
    public.post("/api/analyze", headers={**signed_in("user-a"), "X-User-Id": "somebody-else"}, files=as_file(song, "Private title.wav"))
    lines = folders.rights.read_text().splitlines()
    record = json.loads(lines[0])
    assert len(lines) == 1 and set(record) == {"userId", "at", "fileHash", "termsVersion"}
    assert (record["userId"], record["fileHash"], record["termsVersion"]) == ("user-a", hashlib.sha256(song).hexdigest(), public_mode.TERMS_VERSION)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["at"])


def test_no_record_of_the_tick_means_no_upload(public, quick, song, folders, monkeypatch):
    monkeypatch.setenv("RIGHTS_LOG_PATH", str(folders.tmp))  # a folder: can't be written
    with pytest.raises(OSError):
        public.post("/api/analyze", headers=signed_in(), files=as_file(song))
    assert everything_left(folders) == []


# ── live microphone ────────────────────────────────────────────────────────

def test_the_live_socket_needs_a_sign_in_that_is_not_in_the_address(public):
    for start in ({}, {"access_token": ""}, {"access_token": token(exp=1)}, {"access_token": token(key=ec.generate_private_key(ec.SECP256R1()))}):
        with public.websocket_connect("/ws/live-analyze?access_token=" + token()) as ws:
            ws.send_json({"type": "start", "sample_rate": 44100, **start})
            assert ws.receive_json()["code"] == "sign_in"
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
    with public.websocket_connect("/ws/live-analyze") as ws:
        ws.send_json({"type": "start", "sample_rate": 44100, "access_token": token()})
        assert ws.receive_json()["type"] == "ready"
    with public.websocket_connect("/ws/live-analyze") as ws:
        ws.send_json({"type": "start", "sample_rate": 44100, "source": "browser_tab", "access_token": token()})
        assert ws.receive_json() == {"type": "error", "code": "not_available", "message": public_mode.TAB_AUDIO_OFF}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    with pytest.raises(WebSocketDisconnect):
        with public.websocket_connect("/ws/other") as ws:
            ws.receive_json()


# ── deleting ───────────────────────────────────────────────────────────────

@needs_ffmpeg
def test_deleted_two_hours_after_the_last_use_and_six_hours_after_the_upload(public, quick, song, folders, monkeypatch):
    start, at = time.time(), [0.0]
    monkeypatch.setattr(private_media, "time", SimpleNamespace(time=lambda: start + at[0] * 3600, gmtime=time.gmtime, strftime=time.strftime))
    a = signed_in("user-a")
    path = public.post("/api/analyze", headers=a, files=as_file(song)).json()["audioUrl"]
    for hours in (1.9, 3.8, 5.7):  # played again each time, so the two hours start again
        at[0] = hours
        private_media.clean()
        assert public.get(path, headers={**a, "Range": "bytes=0-9"}).status_code == 206, hours
    at[0] = 5.99
    private_media.clean()
    assert len(everything_left(folders)) == 1
    at[0] = 6.01  # used minutes ago, but the hard limit is up
    private_media.clean()
    assert everything_left(folders) == [] and public.get(path, headers=a).status_code == 404

    at[0] = 10
    path = public.post("/api/analyze", headers=a, files=as_file(song)).json()["audioUrl"]
    os.utime(folders.tmp / "playback" / (path.rsplit("/", 1)[1] + ".wav"), (start + 36000,) * 2)
    at[0] = 11.99
    private_media.clean()
    assert len(everything_left(folders)) == 1
    at[0] = 12.01
    private_media.clean()
    assert everything_left(folders) == [] and public.get("/api/uploads", headers=a).json() == {"uploads": []}


@needs_ffmpeg
def test_a_song_is_never_deleted_under_a_running_job(public, song, folders, monkeypatch):
    started, release, seen = threading.Event(), threading.Event(), []

    def slow(input_path, *_a, **_k):
        temp = folders.system / "wilsify-vocals-test.wav"
        temp.write_bytes(b"x")
        started.set()
        release.wait(10)
        seen.append((os.path.exists(input_path), temp.exists()))
        temp.unlink()
        return {"musicxml": "<x/>", "title": "T"}

    monkeypatch.setattr(sheet_generation, "generate", slow)
    a = signed_in("user-a")
    job = public.post("/api/sheet/generate?instrument=guitar", headers=a, files=as_file(song)).json()["job_id"]
    assert started.wait(5)
    upload = public.get("/api/uploads", headers=a).json()["uploads"][0]
    assert upload["busy"] is True
    private_media.clean(now=time.time() + 7 * 3600)
    assert public.delete(f"/api/uploads/{upload['fileHash']}", headers=a).json() == {"status": "deleting"}
    assert public.get(f"/api/sheet/progress/{job}", headers=a).status_code == 404  # hidden at once
    release.set()
    for _ in range(100):
        if not everything_left(folders):
            break
        time.sleep(0.05)
    assert seen == [(True, True)] and everything_left(folders) == [] and job not in main._sheet_progress


@needs_ffmpeg
def test_delete_now_removes_every_copy_of_my_song_and_nobody_elses(public, quick, song, folders):
    a, b = signed_in("user-a"), signed_in("user-b")
    mine = [public.post("/api/analyze", headers=a, files=as_file(song)).json() for _ in range(2)]
    theirs = public.post("/api/analyze", headers=b, files=as_file(song)).json()["audioUrl"]
    listed = public.get("/api/uploads", headers=a).json()["uploads"]
    assert [(u["fileHash"], u["name"], u["busy"]) for u in listed] == [(mine[0]["fileHash"], "My song.wav", False)]
    link = public.post(mine[0]["audioUrl"] + "/link", headers=a).json()["url"]
    assert public.delete(f"/api/uploads/{listed[0]['fileHash']}", headers=signed_in("user-c")).status_code == 404
    assert public.delete(f"/api/uploads/{listed[0]['fileHash']}", headers=a).json() == {"status": "deleted"}
    assert public.get(link).status_code == 404
    assert all(public.get(m["audioUrl"], headers=a).status_code == 404 for m in mine)
    assert len(everything_left(folders)) == 1 and public.get(theirs, headers=b).status_code == 200
    assert public.delete(f"/api/uploads/{listed[0]['fileHash']}", headers=a).status_code == 404


@needs_ffmpeg
def test_a_file_windows_will_not_delete_yet_is_tried_again(public, quick, song, folders, monkeypatch):
    a = signed_in("user-a")
    result = public.post("/api/analyze", headers=a, files=as_file(song)).json()
    real = os.remove
    monkeypatch.setattr(private_media.os, "remove", lambda _p: (_ for _ in ()).throw(PermissionError("still playing")))
    assert public.delete(f"/api/uploads/{result['fileHash']}", headers=a).json() == {"status": "deleting"}
    assert public.get(result["audioUrl"], headers=a).status_code == 404
    monkeypatch.setattr(private_media.os, "remove", real)
    private_media.clean()
    assert everything_left(folders) == []


def test_leftovers_of_a_crash_go_and_new_files_and_the_rights_log_stay(public, folders):
    old = time.time() - 3 * 3600
    crashed = [folders.tmp / "abc.wav", folders.tmp / "playback" / "x.wav", folders.tmp / "stems" / "uploads" / "u.mp3",
               folders.tmp / "stems" / "job" / "vocals.wav", folders.tmp / "timeline_1" / "a.wav", folders.system / "wilsify-guitar-1.wav"]
    kept = [folders.tmp / "new.wav", folders.tmp / "wilsify-rights-attestations.jsonl", folders.system / "other-program.wav"]
    for f in crashed + kept:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        if f.name != "new.wav":
            os.utime(f, (old, old))
            os.utime(f.parent, (old, old))
    stop = private_media.start_cleaner(every=0.05)  # as the server does at startup
    for _ in range(100):
        if not any(f.exists() for f in crashed):
            break
        time.sleep(0.02)
    stop.set()
    assert not any(f.exists() for f in crashed) and all(f.exists() for f in kept)


def test_one_user_cannot_fill_the_disk(public, quick, song, folders, monkeypatch):
    monkeypatch.setattr(private_media, "UPLOADS_PER_USER", 3)
    ids = [public.post("/api/analyze", headers=signed_in(), files=as_file(song)).json()["audioUrl"] for _ in range(5)]
    assert len(everything_left(folders)) == 3
    assert [public.get(i, headers=signed_in()).status_code for i in ids] == [404, 404, 200, 200, 200]


def test_the_playback_sweep_leaves_public_songs_alone(public, folders, monkeypatch):
    f = folders.tmp / "playback" / "x.wav"
    f.parent.mkdir()
    f.write_bytes(b"x")
    os.utime(f, (1, 1))
    audio_extract.sweep_playback_cache()
    assert f.exists()
    monkeypatch.setenv("PUBLIC_MODE", "0")
    audio_extract.sweep_playback_cache()
    assert not f.exists()


# ── off: nothing changes ───────────────────────────────────────────────────

def test_with_the_mode_off_the_same_calls_reach_the_same_code(app_, monkeypatch, quick, song, folders, tmp_path):
    """No sign-in, no tick, links and lyrics allowed, nothing logged or tracked."""
    monkeypatch.setattr(main, "fetch_media", lambda url, *_a, **_k: (str(shutil.copy(wav(tmp_path / "dl.wav"), folders.tmp / "dl.wav")), "Clip.wav"))
    monkeypatch.setattr(main, "search_youtube", lambda *_a, **_k: [{"id": "x"}])
    monkeypatch.setattr(lyrics_transcribe, "start_job", lambda *_a, **_k: "job-1")
    monkeypatch.setattr(lyrics_translator, "translate_chord_sheet", lambda **_k: {"translated_lines": []})
    monkeypatch.setattr(sheet_generation, "generate", lambda *_a, **_k: {"musicxml": "<x/>", "title": "T"})
    assert app_.post("/api/fetch-media", json={"url": LINK}).status_code == 200
    assert app_.get("/api/youtube/search?q=x").json() == {"results": [{"id": "x"}]}
    result = app_.post("/api/analyze", files=as_file(song)).json()
    audio = app_.get(result["audioUrl"])
    assert audio.status_code == 200 and audio.headers["cache-control"] == "private, max-age=3600"
    assert app_.post("/api/lyrics/transcribe", json={"media_id": result["mediaId"]}).json() == {"job_id": "job-1"}
    assert app_.post("/api/lyrics/translate", json={"lines": [], "target_lang": "hi"}).status_code == 200
    assert app_.post("/api/sheet/generate?job_id=mine", files=as_file(song)).json()["job_id"] == "mine"
    assert app_.get("/api/sheet/progress/unknown").json()["status"] == "waiting"
    assert app_.post("/api/rights-attestation", json={"fileName": "a"}).json()["status"] == "logged"
    assert app_.get("/api/pipeline/health").status_code == 200 and app_.get("/docs").status_code == 200
    assert private_media._songs == [] and not folders.rights.exists()
    for method, path in (("GET", "/api/uploads"), ("DELETE", "/api/uploads/x"), ("POST", result["audioUrl"] + "/link")):
        assert app_.request(method, path).status_code == 404  # the new routes only exist in public mode
