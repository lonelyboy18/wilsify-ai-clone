"""
Phase 3: the TimelineOrchestrator (schema, 20 ms columns, progressive chunks, BTC hook),
the timeline REST/SSE API, and the live WebSocket. Offline, synthetic audio, no models.
"""

import io
import json
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from audio_synth import music
from instrument_synth import GUITAR_G, SR, place, strum
from services.pipeline.audio_ingest import resample
from services.pipeline.chord_engine import decode
from services.pipeline.dsp_pipeline import analyze_signal
from services.pipeline.live import LiveTimelineSession
from services.pipeline.timeline import (SYNC_WINDOW, TimelineChunk, TimelineOrchestrator, TimelineResult,
                                        build_slices)

ORIGIN = "http://localhost:5173"


def song(seconds=36.0):
    return np.tile(music(12.0, sr=SR), int(np.ceil(seconds / 12.0)))[: int(seconds * SR)].astype(np.float32)


def strummed(seconds=6.5):
    pattern = ["down", "up"] * int(seconds * 2)
    return place([(0.3 + 0.25 * i, strum(GUITAR_G, direction=d, level=1.0 if d == "down" else 0.6))
                  for i, d in enumerate(pattern) if 0.3 + 0.25 * i < seconds - 0.7], seconds)


# ── orchestrator ─────────────────────────────────────────────────────────

def test_full_result_matches_the_schema_and_the_song():
    result = TimelineOrchestrator().analyze(song(24.0), SR)
    assert isinstance(result, TimelineResult)
    TimelineResult.model_validate(result.model_dump())  # round-trips through JSON-able data
    meta = result.metadata
    assert meta.initial_key == "C Major" and abs(meta.bpm - 120) < 3 and meta.time_signature == "4/4"
    assert abs(meta.tuning_hz - 440) < 2 and abs(meta.duration - 24.0) < 0.05
    symbols = []
    for s in result.timeline_slices:
        if s.chord and s.chord.changed:
            symbols.append(s.chord.symbol)
    assert symbols[:6] == ["C", "G", "Am", "F", "C", "G"]
    times = [s.time for s in result.timeline_slices]
    assert times == sorted(times) and all(b - a > SYNC_WINDOW for a, b in zip(times, times[1:]))
    assert all(s.active_key == "C Major" for s in result.timeline_slices)
    assert any(s.beat_position == "1.1" for s in result.timeline_slices)


def test_a_slice_holds_chord_strum_and_every_instruments_notes_in_one_column():
    result = TimelineOrchestrator().analyze(song(12.0), SR)
    full = [s for s in result.timeline_slices if s.chord and s.chord.changed and s.strum
            and {"guitar", "bass", "ukulele", "piano"} <= set(s.instruments)]
    assert full, "no slice had a chord change, its strum and notes for all four instruments"
    for s in full:
        for inst in ("guitar", "bass", "ukulele"):
            strings = [n.string for n in s.instruments[inst]]
            assert len(strings) == len(set(strings))  # parallel rule holds inside a column
        assert {n.hand for n in s.instruments["piano"]} <= {"left", "right"}


def test_build_slices_merges_events_within_20_ms():
    chords = [{"start": 1.0, "end": 2.0, "symbol": "G", "root": "G", "quality": "maj", "bass": None,
               "is_passing": False, "confidence": 0.9, "type": "chord"}]
    strums = [{"time": 1.012, "strength": 0.8, "articulation": "down_heavy", "direction": "down",
               "direction_source": "audio"}]
    notes = {"guitar": [{"start": 1.018, "end": 1.5, "midi": 43, "note": "G2", "role": "chord_bass", "string": 6,
                         "string_name": "E", "fret": 3},
                        {"start": 1.019, "end": 1.2, "midi": 69, "note": "A4", "role": "melody", "string": 1,
                         "string_name": "E", "fret": 5},
                        {"start": 1.05, "end": 1.3, "midi": 71, "note": "B4", "role": "melody", "string": 1,
                         "string_name": "E", "fret": 7}]}
    slices = build_slices(start=0.0, end=2.0, chords=chords, strums=strums, placed=notes,
                          key_segments=[{"start": 0, "end": 2, "key": "G Major", "confidence": 0.9}],
                          capo_chords={"G": "E"})
    assert [s.time for s in slices] == [1.0, 1.05]
    first = slices[0]
    assert first.chord.symbol == "G" and first.chord.changed and first.strum.direction == "down"
    assert [n.role for n in first.instruments["guitar"]] == ["chord_bass", "melody"]
    assert slices[1].chord.symbol == "G" and not slices[1].chord.changed and slices[1].strum is None
    assert first.duration == pytest.approx(0.05) and first.active_key == "G Major"
    assert first.chord.capo_chord_symbol == "E" and first.beat_position is None


def test_progressive_chunks_arrive_first_15_s_first_and_join_seamlessly():
    y = song(60.0)
    orch = TimelineOrchestrator()
    next(TimelineOrchestrator().stream(y[: SR * 20], SR))  # warm-up, as on a running server
    started = time.perf_counter()
    chunks = []
    for c in orch.stream(y, SR):
        if not chunks:
            first_seconds = time.perf_counter() - started
        chunks.append(c)
    assert isinstance(chunks[0], TimelineChunk)
    assert (chunks[0].start, chunks[0].end) == (0.0, 15.0)
    assert [(c.start, c.end) for c in chunks[1:]] == [(15.0, 45.0), (45.0, 60.0)]
    assert chunks[-1].is_last and not chunks[0].is_last
    assert first_seconds < 4.0  # ~1 s on a laptop; generous for slow CI machines
    for c in chunks:
        assert all(c.start <= s.time < c.end for s in c.timeline_slices)
    final = orch.finish()
    stitched = [(round(c["start"], 1), c["symbol"]) for c in final["chords"]]
    one_pass = [(round(c["start"], 1), c["symbol"]) for c in decode(analyze_signal(y, SR)).to_dicts()]
    assert stitched == one_pass  # chunk edges change nothing
    assert final["key"] == "C Major" and len(final["downbeats"]) >= 25


def test_btc_hook_is_used_after_the_first_chunk_and_failures_fall_back():
    calls = []

    def fake_btc(mono, sr):
        calls.append(mono.size / sr)
        return [{"start": 0.0, "end": mono.size / sr, "chord": "C:maj"}]

    orch = TimelineOrchestrator(btc_provider=fake_btc)
    chunks = list(orch.stream(song(36.0), SR))
    assert len(calls) == len(chunks) - 1  # not on the first chunk: it must stay fast
    assert chunks[-1].metadata.engines.get("chord_prior") == "btc"

    def broken(mono, sr):
        raise RuntimeError("no GPU")
    orch = TimelineOrchestrator(btc_provider=broken)
    result = orch.analyze(song(24.0), SR)
    assert result.timeline_slices and any("BTC" in w for w in result.warnings)


# ── live session ─────────────────────────────────────────────────────────

def test_live_session_streams_25_frames_per_second_with_strums_and_chord():
    y = resample(strummed(6.5), SR, 48000)
    session = LiveTimelineSession(48000, sample_format="s16", instrument="guitar")
    frames = []
    block = int(0.02 * 48000)
    for i in range(0, y.size, block):
        frames += session.push((y[i:i + block] * 32767).astype("<i2").tobytes())
    rate = len(frames) / (y.size / 48000)
    assert 24 <= rate <= 26
    assert [f["seq"] for f in frames] == list(range(len(frames)))
    json.dumps(frames)  # every frame is plain JSON
    strums = [s for f in frames for s in f["strums"]]
    assert len(strums) >= 20
    last = frames[-1]
    assert last["key"] == "G Major" and last["chord"]["symbol"] == "G" and last["bpm"] is not None
    notes = [n for f in frames for n in f["notes"]]
    assert notes and all(n["string"] in range(1, 7) for n in notes)
    lag = [f["time"] - s["time"] for f in frames for s in f["strums"]]
    assert float(np.median(lag)) < 0.45  # reported within half a second of the attack


def test_live_session_keeps_up_with_real_time():
    y = resample(strummed(4.0), SR, 48000)
    session = LiveTimelineSession(48000)
    started = time.perf_counter()
    for i in range(0, y.size, 960):
        session.push(y[i:i + 960].astype("<f4").tobytes())
    assert time.perf_counter() - started < 4.0  # less CPU time than audio time


# ── API ──────────────────────────────────────────────────────────────────

@pytest.fixture
def api(tmp_path):
    from fastapi import HTTPException, UploadFile
    from routes.timeline import create_timeline_router

    def validate(file: UploadFile) -> str:
        ext = "." + (file.filename or "").rsplit(".", 1)[-1].lower()
        if ext not in (".wav", ".mp3", ".flac"):
            raise HTTPException(status_code=415, detail="Unsupported file type.")
        return ext

    async def save(file: UploadFile, ext: str):
        path = tmp_path / f"upload{ext}"
        data = await file.read()
        path.write_bytes(data)
        return str(path), len(data)

    app = FastAPI()
    router = create_timeline_router(validate, save, lambda n: n or "upload", [ORIGIN])
    app.include_router(router)
    client = TestClient(app)
    client.jobs = router.jobs
    return client


def wav_bytes(y, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def wait_job(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/timeline/jobs/{job_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(0.2)
    raise AssertionError("timeline job did not finish")


def test_file_upload_returns_the_first_chunk_and_streams_the_rest(api):
    r = api.post("/api/timeline/file", files={"file": ("song.wav", wav_bytes(song(30.0)), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    first = TimelineChunk.model_validate(body["first_chunk"])
    assert first.index == 0 and first.end == 15.0 and first.timeline_slices
    done = wait_job(api, body["job_id"])
    assert done["status"] == "completed"
    kinds = [e["type"] for e in done["events"]]
    assert kinds == ["chunk", "chunk", "complete"]
    assert done["events"][1]["start"] == 15.0 and done["events"][-1]["key"] == "C Major"
    # SSE replays the same events, resumable with ?after=
    with api.stream("GET", f"/api/timeline/jobs/{body['job_id']}/events?after=1") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        text = "".join(resp.iter_text())
    assert "event: chunk" in text and "event: complete" in text and text.count("event: chunk") == 1
    assert api.get(f"/api/timeline/jobs/{body['job_id']}?after=2").json()["events"][0]["type"] == "complete"


def test_short_file_completes_in_one_response(api):
    body = api.post("/api/timeline/file", files={"file": ("s.wav", wav_bytes(song(8.0)), "audio/wav")}).json()
    assert body["status"] == "completed" and body["first_chunk"]["is_last"]


def test_lyrics_event_comes_before_complete_when_asked(api, monkeypatch):
    import routes.timeline as rt

    seen = {}

    def fake_lyrics(mono, sr):
        seen["seconds"] = mono.size / sr
        return {"type": "lyrics", "status": "ok", "language": "en", "words": [{"word": "la", "start": 1.0, "end": 1.3}]}
    monkeypatch.setattr(rt, "lyrics_event", fake_lyrics)
    body = api.post("/api/timeline/file", data={"lyrics": "true"},
                    files={"file": ("s.wav", wav_bytes(song(8.0)), "audio/wav")}).json()
    done = wait_job(api, body["job_id"])
    assert [e["type"] for e in done["events"]] == ["chunk", "lyrics", "complete"]
    assert done["events"][1]["words"][0]["word"] == "la" and abs(seen["seconds"] - 8.0) < 0.1


def test_lyrics_report_unavailable_without_faster_whisper(monkeypatch):
    import sys

    import routes.timeline as rt
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    ev = rt.lyrics_event(np.zeros(SR, np.float32), SR)
    assert ev["type"] == "lyrics" and ev["status"] == "unavailable" and ev["words"] == []


def test_bad_files_and_unknown_jobs(api):
    assert api.post("/api/timeline/file", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    r = api.post("/api/timeline/file", files={"file": ("bad.wav", b"RIFF0000WAVEnot audio", "audio/wav")})
    assert r.status_code in (422, 500) and "Traceback" not in r.text
    assert api.get("/api/timeline/jobs/nope").status_code == 404


def test_url_job_fails_cleanly_on_a_refused_link(api, monkeypatch):
    from services import media_fetch

    def refuse(url, client_key="global", request_id=None):
        raise media_fetch.MediaFetchError("That link points to a private or local address, which isn't allowed.")
    monkeypatch.setattr(media_fetch, "fetch_media", refuse)
    r = api.post("/api/timeline/url", json={"url": "http://127.0.0.1/a.mp3"})
    assert r.status_code == 202
    done = wait_job(api, r.json()["job_id"])
    assert done["status"] == "failed" and done["error"]["code"] == "media_fetch_failed"


def test_url_job_plays_and_analyses_the_same_audio(api, monkeypatch, tmp_path):
    from services import audio_extract, media_fetch
    download = tmp_path / "dl.wav"
    sf.write(str(download), song(20.0), SR)
    playback = tmp_path / "play.wav"
    sf.write(str(playback), song(20.0), SR)
    monkeypatch.setattr(media_fetch, "fetch_media", lambda url, client_key="global": (str(download), "Song"))
    monkeypatch.setattr(audio_extract, "normalize_for_playback", lambda p: ("abc123", str(playback)))
    r = api.post("/api/timeline/url", json={"url": "https://youtu.be/dQw4w9WgXcQ"})
    done = wait_job(api, r.json()["job_id"])
    assert done["status"] == "completed", done
    media = done["events"][0]
    assert media == {"type": "media", "title": "Song", "playback_url": "/api/audio/abc123"}
    assert [e["type"] for e in done["events"][1:]] == ["chunk", "chunk", "complete"]


def test_websocket_live_frames(api):
    y = resample(strummed(3.0), SR, 48000)
    with api.websocket_connect("/ws/live-analyze", headers={"origin": ORIGIN}) as ws:
        ws.send_text(json.dumps({"type": "start", "sample_rate": 48000, "format": "f32", "channels": 1,
                                 "source": "browser_tab", "instrument": "ukulele"}))
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["update_hz"] == 25 and ready["instrument"] == "ukulele"
        for i in range(0, y.size, 960):
            ws.send_bytes(y[i:i + 960].astype("<f4").tobytes())
        ws.send_text(json.dumps({"type": "stop"}))
        frames = []
        while True:
            msg = ws.receive_json()
            if msg["type"] == "stopped":
                break
            frames.append(msg)
    assert all(f["type"] == "frame" for f in frames)
    assert 70 <= len(frames) <= 76  # 3 s at 25 frames per second
    assert any(f["strums"] for f in frames) and frames[-1]["chord"] is not None


def test_websocket_rejects_foreign_origins_and_bad_starts(api):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with api.websocket_connect("/ws/live-analyze", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with api.websocket_connect("/ws/live-analyze", headers={"origin": ORIGIN}) as ws:
        ws.send_text(json.dumps({"type": "start", "sample_rate": 1000}))
        err = ws.receive_json()
        assert err["type"] == "error"
    with api.websocket_connect("/ws/live-analyze", headers={"origin": ORIGIN}) as ws:
        ws.send_text(json.dumps({"type": "start", "sample_rate": 48000, "format": "f32"}))
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x00\x01\x02")  # a partial sample
        err = ws.receive_json()
        assert err["type"] == "error" and err["code"] == "live_format_invalid"


def test_main_app_mounts_the_timeline_routes():
    import main
    client = TestClient(main.app)
    assert client.get("/api/timeline/jobs/0").status_code == 404  # the route exists (404 = no such job)
