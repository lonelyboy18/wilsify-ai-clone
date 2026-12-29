"""The page for recording chords (ml_training/recorder): the shapes it shows, the patterns it asks for, what it hears and what it saves."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ml_training.data import theory as T  # noqa: E402
from ml_training.recorder import plan as P, shapes as S  # noqa: E402

EVERY = [(position, s) for position in S.POSITIONS for root in range(12) for kind in S.KINDS for third in (True, False)
         for s in S.find(root, kind, position, third)]


def test_every_shape_sounds_exactly_the_notes_of_its_chord():
    assert len(EVERY) > 200
    for _, s in EVERY:
        label = S.name(s["root"], s["kind"], False, s["bass"])
        root, q, bass = T.parse(label)
        played = S.notes(s["frets"])
        assert {(n - root) % 12 for n in played} == {i % 12 for i in T.Q_INTERVALS[q]}, (label, s)
        assert played[0] == min(played) and played[0] % 12 == bass, (label, s)


def test_every_shape_can_be_held_by_one_hand_and_marks_the_note_that_names_it():
    for _, s in EVERY:
        fretted = [f for f in s["frets"] if f]
        assert max(fretted) - min(fretted) <= 3, s
        assert s["names_it"], s


def test_every_chord_type_is_there_in_every_key():
    for kind in S.KINDS:
        assert {s["root"] for _, s in EVERY if s["kind"] == kind} == set(range(12)), kind


def record(role, minutes, skipped=frozenset()):
    """Plays the plan perfectly and returns the takes and the seconds of each chord type."""
    seconds, used, takes = Counter(), {k: Counter() for k in ("key", "bpm", "style", "position")}, []
    while sum(seconds.values()) < minutes * 60:
        t = P.next_take(role, seconds, used, set(skipped), len(takes))
        takes.append(t)
        for c in t["chords"]:
            seconds[c["kind"]] += 240 / t["bpm"]
        for k, v in (("key", t["key_number"]), ("bpm", t["bpm"]), ("style", t["style"]), ("position", t["position"])):
            used[k][v] += 1
    return takes, seconds


@pytest.mark.parametrize("role,minutes", [("train", 40), ("test", 20)])
def test_the_mix_is_what_was_asked_for(role, minutes):
    takes, s = record(role, minutes)
    total = sum(s.values())
    share = lambda *kinds: sum(s[k] for k in kinds) / total
    assert share("maj7", "m7") == pytest.approx(.45, abs=.03)
    assert share("7", "sus2", "sus4", "add9", "slash") == pytest.approx(.35, abs=.03)
    assert share("maj", "m") == pytest.approx(.20, abs=.03)
    assert min(s[k] for k in P.SHARE) > .05 * total
    assert {t["key_number"] for t in takes} == set(range(12))
    assert {t["style"] for t in takes} == set(P.STYLES) and {t["position"] for t in takes} == set(S.POSITIONS)
    assert {t["bpm"] for t in takes} == set(P.TEMPOS)
    assert all(38 <= len(t["chords"]) * 240 / t["bpm"] <= 52 for t in takes)


def test_close_pairs_share_the_root_and_the_part_of_the_neck():
    takes, _ = record("train", 40)
    pairs = Counter()
    for t in takes:
        by_root = {}
        for c in t["chords"]:
            by_root.setdefault(c["root"], set()).add(c["kind"])
        assert any(len(k) > 1 for k in by_root.values())
        for k in by_root.values():
            pairs.update([p for p in (("maj", "maj7"), ("maj7", "7"), ("m", "m7")) if set(p) <= k])
    assert all(pairs[p] >= 5 for p in (("maj", "maj7"), ("maj7", "7"), ("m", "m7"))), pairs


def test_the_same_chord_never_comes_twice_in_a_row():
    for t in record("train", 40)[0]:
        assert all(a["id"] != b["id"] for a, b in zip(t["chords"], t["chords"][1:]))


def test_the_friend_never_plays_a_training_pattern_or_rhythm():
    train, test = record("train", 120)[0], record("test", 40)[0]
    assert not {t["pattern"] for t in train} & {t["pattern"] for t in test}
    assert not {tuple(t["rhythm"]) for t in train} & {tuple(t["rhythm"]) for t in test}


def test_skipped_shapes_never_come_back_and_the_mix_holds():
    skipped = {s["id"] for position, s in EVERY if s["kind"] == "maj7" and position == "high"} | {s["id"] for _, s in EVERY if s["kind"] == "sus2" and s["root"] < 6}
    takes, s = record("train", 40, skipped)
    assert not skipped & {c["id"] for t in takes for c in t["chords"]}
    assert (s["maj7"] + s["m7"]) / sum(s.values()) == pytest.approx(.45, abs=.04)


def test_no_note_is_asked_for_just_before_the_chord_changes():
    for r in P.RHYTHMS.values():
        for rhythm in [*r["strum"], *r["fingerstyle"]]:
            assert rhythm[0] == 0 and rhythm[-1] <= 3


# --- what it hears -------------------------------------------------------------------------------------------------
from ml_training.recorder import hearing as H  # noqa: E402

SR = 48000


def pluck(hz, seconds, rng):
    """A string (Karplus-Strong)."""
    n = int(SR / hz)
    buf, out = rng.uniform(-1, 1, n), np.zeros(int(seconds * SR))
    for i in range(0, len(out), n):
        out[i:i + n] = buf[:len(out[i:i + n])]
        buf = .996 * .5 * (buf + np.roll(buf, 1))
    return out


def play(plan, offsets, delay=.08, lead=.5, bleed=0.0, gain=.12, seed=0):
    """A take as the page would send it, with each strum `offsets` seconds off the click. Returns audio, clicks and true strum times."""
    rng, beat = np.random.default_rng(seed), 60 / plan["bpm"]
    clicks = [[lead + (b + 4) * beat, H.CLICK_HZ[0 if b % 4 == 0 else 1], b] for b in range(-4, len(plan["chords"]) * 4)]
    start = lead + 4 * beat
    y = rng.normal(0, 2e-4, int((start + len(plan["chords"]) * 4 * beat + 1.2) * SR))
    true = []
    for b, c in enumerate(plan["chords"]):
        for r in plan["rhythm"]:
            t = start + delay + (b * 4 + r) * beat + offsets[len(true) % len(offsets)]
            true.append(t)
            notes = S.notes(c["frets"])
            if plan["style"] == "fingerstyle":
                notes = [notes[len(true) % len(notes)]]
            for k, m in enumerate(notes):
                s = pluck(440 * 2 ** ((m - 69) / 12), .9 * beat, rng)
                a = int((t + k * .009) * SR)
                y[a:a + len(s)] += gain * s[:len(y) - a]
    for t, hz, _ in clicks:
        a, n = int((t + delay) * SR), int(.03 * SR)
        y[a:a + n] += bleed * np.sin(2 * np.pi * hz * np.arange(n) / SR) * np.hanning(n)
    return y.astype(np.float32), clicks, true


@pytest.mark.parametrize("seed", range(6))
def test_each_strum_is_found_where_it_was_played_not_where_the_click_was(seed):
    plan = P.next_take("train", {}, {}, set(), seed)
    offsets = list(np.random.default_rng(seed).uniform(-.12, .12, 50))
    y, clicks, true = play(plan, offsets, seed=seed)
    chords = H.look(y, SR, plan, clicks, 80)["chords"]
    hits = [s for c in chords for s in c["strums"]]
    err = [abs(h["played"] - t) for h, t in zip(hits, true) if h["played"] is not None]
    assert len(err) >= .97 * len(true)
    assert np.percentile(err, 90) < .015
    assert not any(c["flag"] for c in chords)
    assert [c["end"] for c in chords[:-1]] == [c["start"] for c in chords[1:]]


def test_a_strum_more_than_150_ms_off_the_click_is_flagged():
    plan = {**P.next_take("train", {}, {}, set(), 1), "rhythm": [0, 2], "bpm": 74, "style": "pick"}
    offsets = [0.0] * 200
    offsets[6], offsets[10], offsets[14] = .2, -.19, .13  # the first strums of chords 3, 5 and 7
    y, clicks, true = play(plan, offsets)
    chords = H.look(y, SR, plan, clicks, 80)["chords"]
    assert [(i, c["flag"]) for i, c in enumerate(chords) if c["flag"]] == [(3, "late"), (5, "early")]
    assert chords[3]["start"] == pytest.approx(true[6], abs=.015) and chords[3]["off_ms"] == pytest.approx(200, abs=15)


def test_a_chord_that_was_not_played_is_flagged():
    plan = {**P.next_take("train", {}, {}, set(), 1), "rhythm": [0], "bpm": 80, "style": "pick"}
    y, clicks, true = play(plan, [0.0])
    a = int((true[4] - .1) * SR)
    y[a:int((true[5] - .3) * SR)] = 1e-5
    chords = H.look(y, SR, plan, clicks, 80)["chords"]
    assert chords[4]["flag"] == "no strum found" and not chords[5]["flag"]


def test_too_quiet_distorted_and_click_leaking_in_are_said():
    plan = {**P.next_take("train", {}, {}, set(), 2), "style": "pick"}
    say = lambda **kw: " ".join(H.look(*(lambda a: (np.clip(a[0], -1, 1), SR, plan, a[1], 80))(play(plan, [0.0], **kw)))["level"]["warnings"])
    assert say() == ""
    assert "too quiet" in say(gain=.004)
    assert "distorted" in say(gain=1.5)
    assert "click can be heard" in say(bleed=.02)


@pytest.mark.parametrize("ms", [12, 65, 140, 260])
def test_the_delay_between_click_and_recording_is_measured(ms):
    rng, clicks = np.random.default_rng(ms), [[.5 + i * .7, H.CLICK_HZ[0], i] for i in range(8)]
    y = rng.normal(0, .001, 7 * SR)
    n = int(.03 * SR)
    for t, hz, _ in clicks:
        a = int((t + ms / 1000) * SR)
        y[a:a + n] += .05 * np.sin(2 * np.pi * hz * np.arange(n) / SR) * np.hanning(n)
    r = H.delay(y, SR, [c[:2] for c in clicks])
    assert r["ok"] and r["delay_ms"] == pytest.approx(ms, abs=2)
    assert bool(r["warning"]) == (ms > 180)
    assert not H.delay(rng.normal(0, .001, 7 * SR), SR, [c[:2] for c in clicks])["ok"]


# --- what it saves -------------------------------------------------------------------------------------------------
import http.client  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import wave  # noqa: E402
from datetime import date  # noqa: E402

from ml_training.recorder import server as V, store as D  # noqa: E402

FORM = {"role": "training", "name": "Test Player", "player_contact": "one@example.test", "project_contact": "Owner, owner@example.test", "adult": True, "agrees": True, "paid_app": True}
HOW = {"guitar": "Test guitar", "distance": "close", "tuned": True}


class Day:
    now = date(2026, 12, 28)

    def __call__(self):
        return self.now


@pytest.fixture
def page(tmp_path):
    """The real server, and a way to talk to it as the page does."""
    day = Day()
    server = V.serve(tmp_path / "wilsify-recordings", 0, day)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(name, data=None, headers=None, method="POST", raw=False):
        body = data if isinstance(data, bytes) else json.dumps(data or {}).encode()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request(method, name if name.startswith("/") else f"/api/{name}", body if method == "POST" else None, {"X-Recorder": "1", **(headers or {})})
        r = c.getresponse()
        out = r.read()
        return (r, out) if raw else (r.status, json.loads(out))
    ask.folder, ask.day, ask.port = tmp_path / "wilsify-recordings", day, port
    yield ask
    server.shutdown()
    server.server_close()


def packed(info, y):
    head = json.dumps(info).encode()
    return struct.pack("<I", len(head)) + head + (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def one_take(page, pid, kind="training", offsets=(0.0,), again=0, lost=0.0):
    code, plan = page("next", {"player": pid, "kind": kind, "again": again})
    assert code == 200, plan
    y, clicks, true = play(plan, list(offsets))
    code, take = page("take", packed({"rate": SR, "player": pid, "kind": kind, "plan": plan, "clicks": clicks, "delay_ms": 80, "details": HOW, "browser_sound": {}, "lost": lost}, y))
    return code, take, true


def test_nothing_is_recorded_without_a_form(page):
    assert page("next", {"player": "p01", "kind": "training"})[0] == 400
    for missing in ("name", "player_contact", "project_contact", "agrees", "paid_app", "adult"):
        assert page("consent", {k: v for k, v in FORM.items() if k != missing})[0] == 400, missing
    assert page("consent", {**FORM, "adult": False})[0] == 400
    assert not list(page.folder.rglob("*.json"))
    assert page("consent", {**FORM, "adult": False, "parent": "A Parent", "parent_contact": "1", "parent_agrees": True}) == (200, {"player": "p01"})


def test_a_take_is_saved_by_itself_with_the_real_chord_times_and_without_the_name(page):
    page("consent", FORM)
    code, take, true = one_take(page, "p01", offsets=(.03, -.05, .06))
    assert code == 200 and take["id"] == "training/p01/2026-12-28/take-001"
    wav, notes = page.folder / f"{take['id']}.wav", page.folder / f"{take['id']}.json"
    with wave.open(str(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2) and w.getnframes() / SR == pytest.approx(take["seconds"], abs=.01)
    saved = json.loads(notes.read_text(encoding="utf-8"))
    n = len(saved["plan"]["rhythm"])
    assert [c["start"] for c in saved["chords"]] == pytest.approx(true[::n], abs=.03)
    assert saved["details"]["guitar"] == "Test guitar" and saved["details"]["distance"] == "close" and saved["delay_ms"] == 80
    assert "Test Player" not in notes.read_text(encoding="utf-8")
    form = json.loads((page.folder / "consent" / "p01.json").read_text(encoding="utf-8"))
    assert form["date"] == "2026-12-28" and form["project_contact"] and any("deleted at any time before training" in t for t in form["text"])


def test_the_friend_and_the_trainer_never_share_a_folder(page):
    page("consent", FORM)
    page("consent", {**FORM, "role": "test", "name": "Friend"})
    for pid, kind in (("p02", "training"), ("p02", "choosing"), ("p01", "test")):
        assert page("next", {"player": pid, "kind": kind})[0] == 400
        assert page("setup", {"player": pid, "kind": kind, "details": HOW})[0] == 400
    assert one_take(page, "p02", "test")[1]["id"].startswith("test/p02/")
    # a training pattern can't be sent in as a test
    plan = page("next", {"player": "p01", "kind": "training"})[1]
    y, clicks, _ = play(plan, [0.0])
    assert page("take", packed({"rate": SR, "player": "p02", "kind": "test", "plan": plan, "clicks": clicks, "delay_ms": 80, "details": HOW}, y))[0] == 400
    assert page("consent", {**FORM, "role": "test"})[0] == 400  # the same person again, for testing


def test_recordings_for_choosing_come_from_another_day(page):
    page("consent", FORM)
    one_take(page, "p01")
    assert "different day" in page("setup", {"player": "p01", "kind": "choosing", "details": HOW})[1]["problem"]
    page.day.now = date(2026, 12, 29)
    assert page("setup", {"player": "p01", "kind": "choosing", "details": HOW})[0] == 200


def test_a_wrong_chord_and_a_redone_take_no_longer_count(page):
    page("consent", FORM)
    take = one_take(page, "p01")[1]
    seconds = lambda: sum(page("state")[1]["players"][0]["seconds"].values())
    full = seconds()
    assert full == pytest.approx(len(take["chords"]) * 240 / take["plan"]["bpm"], rel=.02)
    changed = page("change", {"id": take["id"], "wrong": [0, 3]})[1]
    assert [i for i, c in enumerate(changed["chords"]) if c["wrong"]] == [0, 3]
    assert seconds() < full - 2
    page("change", {"id": take["id"], "used": False})
    assert seconds() == 0 and (page.folder / f"{take['id']}.wav").exists()
    assert page("change", {"id": take["id"], "wrong": [99]})[0] == 400


def test_a_take_with_sound_missing_is_kept_but_does_not_count(page):
    page("consent", FORM)
    assert one_take(page, "p01", lost=.02)[1]["used"] is True
    before = page("state")[1]["players"][0]["seconds"]
    take = one_take(page, "p01", lost=.4)[1]
    assert take["used"] is False and "missing" in take["level"]["warnings"][0]
    assert page("state")[1]["players"][0]["seconds"] == before


def test_practice_takes_do_not_count(page):
    page("consent", FORM)
    assert one_take(page, "p01", "practice")[1]["id"].startswith("practice/p01/")
    me = page("state")[1]["players"][0]
    assert me["takes"] == 0 and not me["seconds"]
    assert page("next", {"player": "p01", "kind": "practice"})[1]["pattern"] != page("next", {"player": "p01", "kind": "training"})[1]["pattern"]


def test_a_skipped_shape_is_listed_and_can_come_back(page):
    page("consent", FORM)
    chord = page("next", {"player": "p01", "kind": "training"})[1]["chords"][0]
    page("skip", {"player": "p01", "chord": chord})
    assert [s["label"] for s in page("state")[1]["players"][0]["skipped"]] == [chord["label"]]
    assert chord["id"] not in {c["id"] for i in range(20) for c in page("next", {"player": "p01", "kind": "training", "again": i})[1]["chords"]}
    page("skip", {"player": "p01", "chord": chord, "back": True})
    assert page("state")[1]["players"][0]["skipped"] == []
    assert page("skip", {"player": "p01", "chord": {"id": "x", "root": 1, "kind": "maj"}})[0] == 400


def test_only_this_page_can_talk_to_the_recorder(page):
    page("consent", FORM)
    for headers in ({"Origin": "https://evil.example"}, {"Host": "evil.example"}, {"X-Recorder": "0"}):
        assert page("state", headers=headers, raw=True)[0].status == 403, headers
    assert page("/", headers={"Host": "evil.example"}, method="GET", raw=True)[0].status == 403
    take = one_take(page, "p01")[1]["id"]
    assert page(f"/audio/{take}", method="GET", raw=True)[1][:4] == b"RIFF"
    r, part = page(f"/audio/{take}", headers={"Range": "bytes=10-19"}, method="GET", raw=True)
    assert r.status == 206 and len(part) == 10
    for bad in ("/audio/../consent/p01", "/audio/consent/p01", "/store.py", "/audio/training/p01/2026-12-28/take-009"):
        assert page(bad, method="GET", raw=True)[0].status == 404, bad


def test_the_backup_is_the_same_and_says_so(page, monkeypatch, tmp_path):
    usb = tmp_path / "usb"
    usb.mkdir()
    monkeypatch.setattr(D, "drives", lambda _: [{"path": str(usb), "name": "USB", "usb": True, "free_gb": 9}])
    page("consent", FORM)
    take = one_take(page, "p01")[1]["id"]
    assert page("backup", {"drive": "C:\\Windows"})[0] == 400
    first = page("backup", {"drive": str(usb)})[1]
    assert first["matches"] and first["files"] == first["copied"] == 3
    copy = usb / D.BACKUP
    assert {p.relative_to(copy): p.read_bytes() for p in copy.rglob("*") if p.is_file()} == {p.relative_to(page.folder): p.read_bytes() for p in page.folder.rglob("*") if p.is_file()}
    assert page("backup", {"drive": str(usb)})[1]["copied"] == 0
    (copy / f"{take}.wav").write_bytes(b"broken")  # a damaged copy is found and replaced
    again = page("backup", {"drive": str(usb)})[1]
    assert again["copied"] == 1 and again["matches"]
    monkeypatch.setattr(D.shutil, "copyfileobj", lambda a, b, n=0: b.write(b"half"))
    (copy / f"{take}.wav").write_bytes(b"broken")
    assert page("backup", {"drive": str(usb)})[1]["matches"] is False


def test_permission_can_be_taken_back(page, monkeypatch, tmp_path):
    usb = tmp_path / "usb"
    usb.mkdir()
    monkeypatch.setattr(D, "drives", lambda _: [{"path": str(usb), "name": "USB", "usb": True, "free_gb": 9}])
    page("consent", FORM)
    one_take(page, "p01")
    page("backup", {"drive": str(usb)})
    assert page("withdraw", {"player": "p01", "name": "Someone"})[0] == 400 and list(page.folder.rglob("*.wav"))
    assert page("withdraw", {"player": "p01", "name": "test player"})[1] == {"deleted": 1}
    assert not list(page.folder.rglob("*.wav")) and page("next", {"player": "p01", "kind": "training"})[0] == 400
    assert page("backup", {"drive": str(usb)})[1]["delete_by_hand"] == [str(usb / D.BACKUP / "training" / "p01")]


def test_recordings_never_go_into_git_or_the_cloud(tmp_path):
    (tmp_path / "project" / ".git").mkdir(parents=True)
    for place in (tmp_path / "project" / "x", tmp_path / "OneDrive" / "x", tmp_path / "OneDrive - School" / "x"):
        with pytest.raises(D.Problem):
            D.Store(place)
        assert not place.exists()


@pytest.mark.parametrize("path", ["wilsify-recordings/consent/p01.json", "wilsify-recordings/training/p01/2026-12-29/take-001.wav", "wilsify-recordings-backup/consent/p01.json",
                                  "ml_training/recorder/wilsify-recordings/test/p02/2026-12-29/take-001.json", "backend/take-001.wav", "take-012.json"])
def test_git_ignores_recordings_forms_and_backups_wherever_they_land(path):
    git = shutil.which("git")
    if not git or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert subprocess.run([git, "check-ignore", "-q", path], cwd=ROOT).returncode == 0


def test_the_sound_clock_is_kept_awake_between_takes():
    """Without a sound to play for 30 seconds, Chrome's clock loses up to a third of the time: 10 of 10 takes after a pause were damaged."""
    js = (ROOT / "ml_training/recorder/recorder.js").read_text(encoding="utf-8")
    setup = js[js.index("async function openMic"):js.index("function touched")]
    assert "createConstantSource" in setup and "awake.start()" in setup and "awake.connect(A.ctx.destination)" in setup
