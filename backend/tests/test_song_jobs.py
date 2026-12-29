"""An analysis goes on by itself, waits its turn, can be stopped, and belongs to one user in public mode."""
import threading
import time

import pytest

import main
from services import lyrics_transcribe, private_media, song_jobs, stem_separation as ss
from tests.test_public_mode import app_, as_file, everything_left, folders, public, signed_in, song, wav  # noqa: F401

RESULT = {"bpm": 100.0, "key": "A Major", "durationSeconds": 3.0, "chordProgression": ["A"], "chordTimeline": [{"chord": "A", "start": 0, "end": 3}]}
GO = {"X-Background": "1"}


@pytest.fixture
def held(monkeypatch):
    """Analyses that wait at a step until the test lets them go on."""
    monkeypatch.setattr(song_jobs, "_jobs", {})
    gate = {"go": threading.Event(), "ran": [], "steps": 0}
    started, start = [], song_jobs.start
    monkeypatch.setattr(song_jobs, "start", lambda job: started.append(start(job)) or job)

    def run(_wav, report, _v2):
        gate["ran"].append(threading.current_thread().name)
        report("beats", 40)
        while not gate["go"].wait(0.02):
            gate["steps"] += 1
            report("beats", 41)
        return dict(RESULT)
    monkeypatch.setattr(main.song_analysis, "run", run)
    yield gate
    gate["go"].set()
    assert all(job.done.wait(20) for job in started)  # nothing of this test may run in the next one


def until(check, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if value := check():
            return value
        time.sleep(0.02)
    pytest.fail("it never happened")


def send(client, data, name="one.wav", headers=None):
    r = client.post("/api/analyze/stream", files=as_file(data, name), headers={**GO, **(headers or {})})
    assert r.status_code == 200, r.text
    return r.json()["jobId"]


def ask(client, job, headers=None):
    return client.get(f"/api/analyze/jobs/{job}", headers=headers)


def test_the_answer_comes_at_once_and_the_analysis_goes_on(app_, held, song):  # noqa: F811
    job = send(app_, song)
    now = until(lambda: (v := ask(app_, job).json())["status"] == "running" and v["stage"] == "beats" and v)
    assert now["name"] == "one.wav" and now["progress"] >= 40 and now["analysis"] is None
    held["go"].set()
    done = until(lambda: (v := ask(app_, job).json())["status"] == "completed" and v)
    assert done["analysis"]["chordProgression"] == ["A"] and done["analysis"]["fileName"] == "one.wav" and done["analysis"]["fileHash"]
    assert ask(app_, job).json() == done  # it can be asked again, after a refresh


def test_a_second_song_waits_and_neither_is_lost(app_, held, song):  # noqa: F811
    first, second = send(app_, song, "first.wav"), send(app_, song, "second.wav")
    until(lambda: held["ran"])
    waiting = ask(app_, second).json()
    assert (waiting["status"], waiting["ahead"]) == ("queued", 1) and len(held["ran"]) == 1
    held["go"].set()
    for job, name in ((first, "first.wav"), (second, "second.wav")):
        assert until(lambda: (v := ask(app_, job).json())["status"] == "completed" and v)["analysis"]["fileName"] == name


def test_cancel_stops_a_running_song_and_a_waiting_one_never_starts(app_, held, song, folders):  # noqa: F811
    first, second, third = (send(app_, song, f"{n}.wav") for n in "abc")
    until(lambda: held["steps"])
    assert app_.delete(f"/api/analyze/jobs/{second}").json()["status"] == "cancelled"
    assert app_.delete(f"/api/analyze/jobs/{first}").json()["status"] == "cancelled"
    until(lambda: len(held["ran"]) == 2)
    assert ask(app_, third).json()["status"] == "running"  # the second one was never analysed
    held["go"].set()
    until(lambda: ask(app_, third).json()["status"] == "completed")
    assert ask(app_, first).json()["analysis"] is None
    assert app_.delete(f"/api/analyze/jobs/{third}").json()["status"] == "completed"  # too late: the song is kept
    until(lambda: not [f for f in everything_left(folders) if "playback" not in f])


def test_a_song_that_cannot_be_read_says_why_and_the_next_one_still_runs(app_, held, song, monkeypatch):  # noqa: F811
    held["go"].set()
    real = main.song_analysis.run
    monkeypatch.setattr(main.song_analysis, "run", lambda *_: (_ for _ in ()).throw(main.AnalysisInputError("That file appears to be silent.")))
    bad = send(app_, song)
    failed = until(lambda: (v := ask(app_, bad).json())["status"] == "failed" and v)
    assert failed["error"] == {"status": 400, "detail": "That file appears to be silent."}
    monkeypatch.setattr(main.song_analysis, "run", real)
    good = send(app_, song)
    until(lambda: ask(app_, good).json()["status"] == "completed")


def test_after_a_restart_the_job_is_unknown(app_, held, song, monkeypatch):  # noqa: F811
    job = send(app_, song)
    monkeypatch.setattr(song_jobs, "_jobs", {})
    assert ask(app_, job).status_code == 404 and app_.delete(f"/api/analyze/jobs/{job}").status_code == 404


def test_the_queue_has_an_end_and_leaves_nothing_behind(app_, held, song, monkeypatch, folders):  # noqa: F811
    monkeypatch.setattr(song_jobs, "MAX_WAITING", 1)
    first = send(app_, song)
    until(lambda: ask(app_, first).json()["status"] == "running")
    send(app_, song)
    before = set(everything_left(folders))
    r = app_.post("/api/analyze/stream", files=as_file(song), headers=GO)
    assert r.status_code == 503 and "Too many" in r.json()["detail"] and set(everything_left(folders)) <= before


def test_finished_jobs_are_forgotten_after_a_while(monkeypatch):
    monkeypatch.setattr(song_jobs, "_jobs", {})
    old = song_jobs.start(song_jobs.Job("a", lambda _r: {"x": 1}, lambda: None))
    assert old.done.wait(5)
    old.ended -= song_jobs.KEEP_SECONDS + 1
    new = song_jobs.start(song_jobs.Job("b", lambda _r: {}, lambda: None))
    assert song_jobs.get(old.id) is None and new.done.wait(5)


def test_in_public_mode_only_the_owner_sees_or_cancels_and_a_running_song_keeps_its_file(public, held, song):  # noqa: F811
    mine, other = signed_in("user-a"), signed_in("user-b")
    job = send(public, song, headers=mine)
    until(lambda: ask(public, job, mine).json()["status"] == "running")
    assert ask(public, job, other).status_code == 404 and ask(public, job).status_code == 401
    assert public.delete(f"/api/analyze/jobs/{job}", headers=other).status_code == 404
    [kept] = private_media._songs
    private_media.clean(time.time() + private_media.MAX_SECONDS + 60)
    assert kept in private_media._songs and kept.files  # its time is up, but a job is still using it
    held["go"].set()
    until(lambda: ask(public, job, mine).json()["status"] == "completed")
    private_media.clean(time.time() + private_media.MAX_SECONDS + 60)
    assert private_media._songs == [] and song_jobs.get(job) is None


def test_a_sheet_can_be_cancelled(app_, song, monkeypatch):  # noqa: F811
    at = threading.Event()

    def slow(*_a, on_progress=None, **_k):
        at.set()
        for _ in range(500):
            on_progress("notes", 50)
            time.sleep(0.02)
        pytest.fail("it went on")
    monkeypatch.setattr(main.sheet_generation, "generate", slow)
    job = app_.post("/api/sheet/generate?instrument=guitar", files=as_file(song)).json()["job_id"]
    assert at.wait(5) and app_.delete(f"/api/sheet/progress/{job}").json()["status"] == "cancelled"
    until(lambda: app_.get(f"/api/sheet/progress/{job}").json()["status"] == "cancelled")
    assert app_.delete("/api/sheet/progress/unknown").status_code == 404


def test_cancelled_stems_and_lyrics_stop(app_, monkeypatch, tmp_path):  # noqa: F811
    lyric = tmp_path / "x.wav"
    lyric.write_bytes(b"x")
    monkeypatch.setattr(lyrics_transcribe, "_jobs", {"L": {"status": "running", "progress": 1, "message": "", "error": None, "result": None, "source": str(lyric), "owns_source": True, "created": time.time()}})
    monkeypatch.setattr(lyrics_transcribe, "transcribe_file", lambda _p, report, **_k: (app_.delete("/api/lyrics/job/L"), report(50, "x"), pytest.fail("it went on")))
    lyrics_transcribe.run_job("L")
    assert app_.get("/api/lyrics/job/L").json()["error"] == "Cancelled." and not lyric.exists()

    monkeypatch.setattr(ss, "_jobs", {"S": {"status": "queued", "progress": 0, "message": "", "error": None, "source": "", "model": "m", "stems": [], "format": "wav", "files": {}, "silent": [], "folded": [], "created": time.time()}})
    monkeypatch.setattr(ss, "decode_stereo", lambda _p: None)
    monkeypatch.setattr(ss, "separate", lambda _w, report, _m: (app_.delete("/api/stems/job/S"), report(50), pytest.fail("it went on")))
    with pytest.raises(song_jobs.Cancelled):
        ss._run_job("S")
    assert app_.get("/api/stems/job/S").json()["status"] == "failed"
