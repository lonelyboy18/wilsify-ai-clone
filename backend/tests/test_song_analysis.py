"""services/song_analysis.py: one engine choice for every page, and sheets that reuse the user's own analysis."""

import copy
import json
import os
import re
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import guitar_tab, instrument_engines, sheet_generation, song_analysis, stem_separation  # noqa: E402
from services.song_analysis import Rejected, Saved, check, for_sheet, run, sha256_file  # noqa: E402

SECONDS = 8.0
# Corrected by the user: Bb/D, Ebmaj9 and C/Bb are names the engines never write.
SAVED = {
    "fileHash": None, "durationSeconds": SECONDS, "key": "Bb Major", "bpm": 120.0, "timeSignature": "4/4", "beatsPerBar": 4,
    "beats": [i * 0.5 for i in range(16)], "downbeats": [0.0, 2.0, 4.0, 6.0], "engine": "wavo", "engineVersion": "1.2",
    "engineFallback": False,
    "chordTimeline": [{"chord": "Bb/D", "start": 0.0, "end": 2.0}, {"chord": "Ebmaj9", "start": 2.0, "end": 4.0},
                      {"chord": "C/Bb", "start": 4.0, "end": 6.0}, {"chord": "F7", "start": 6.0, "end": 8.0}],
}
NAMES = [c["chord"] for c in SAVED["chordTimeline"]]


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    sf.write(path, 0.1 * np.sin(2 * np.pi * 220 * np.arange(int(SECONDS * 22050)) / 22050), 22050)
    return str(path)


def saved(path, current_song=False, **changes):
    data = {**copy.deepcopy(SAVED), "fileHash": sha256_file(path), **changes}
    return Saved(json.dumps(data), sha256_file(path), current_song)


def never(*_a, **_k):
    raise AssertionError("the song was analysed again")


def fresh(_wav, _report=None):
    return {"key": "C Major", "bpm": 100.0, "beatsPerBar": 4, "beats": [i * 0.6 for i in range(13)], "downbeats": [0.0, 2.4, 4.8, 7.2],
            "chordTimeline": [{"chord": "C", "start": 0.0, "end": 8.0}], "analysisVersion": 2}


# ── which engine ───────────────────────────────────────────────────────────

def test_v2_is_named_and_is_not_a_fallback_when_it_was_chosen():
    r = run("x.wav", lambda *_: None, fresh)
    assert (r["engine"], r["engineVersion"], r["engineFallback"], r["engineWarning"]) == ("v2", "2", False, None)


def test_missing_wavo_model_uses_v2_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setenv("ANALYSIS_ENGINE", "wavo")
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "none.wavo"))
    r = run("x.wav", lambda *_: None, fresh)
    assert r["engine"] == "v2" and r["engineFallback"] is True
    assert "Wavo's model file is missing" in r["engineWarning"]
    assert str(tmp_path) not in r["engineWarning"]


def test_wavo_result_carries_its_version(monkeypatch, tmp_path):
    from services.wavo import engine

    monkeypatch.setenv("ANALYSIS_ENGINE", "wavo")
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "wavo_1_2.wavo"))
    monkeypatch.setattr(engine, "analyze", lambda wav, report=None: {"engine": "wavo"})
    r = run("x.wav", lambda *_: None, never)
    assert (r["engine"], r["engineVersion"], r["engineFallback"]) == ("wavo", "1.2", False)


# ── which song ─────────────────────────────────────────────────────────────

def test_two_files_with_the_same_name_and_size_do_not_match(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a, b = str(tmp_path / "a" / "song.wav"), str(tmp_path / "b" / "song.wav")
    for path, hz in ((a, 220), (b, 330)):
        sf.write(path, 0.1 * np.sin(2 * np.pi * hz * np.arange(int(SECONDS * 22050)) / 22050), 22050)
    assert os.path.getsize(a) == os.path.getsize(b)
    other = Saved(saved(a).raw, sha256_file(b), False)
    analysis, about = for_sheet(b, other, fresh)
    assert analysis["chordTimeline"][0]["chord"] == "C"
    assert about["analysisReused"] is False and "different file" in about["analysisNote"]
    # "Use my current song" doesn't get past a hash that says otherwise.
    assert for_sheet(b, other._replace(current_song=True), fresh)[1]["analysisReused"] is False


def test_a_renamed_copy_matches(song, tmp_path):
    copy_path = str(tmp_path / "new name.wav")
    with open(song, "rb") as src, open(copy_path, "wb") as dst:
        dst.write(src.read())
    analysis, about = for_sheet(copy_path, Saved(saved(song).raw, sha256_file(copy_path), False), never)
    assert about["analysisReused"] is True and [c["chord"] for c in analysis["chordTimeline"]] == NAMES


def test_an_old_save_without_a_hash_needs_the_current_song_button(song):
    old = {k: v for k, v in SAVED.items() if k not in ("fileHash", "engine", "engineVersion", "engineFallback")}
    raw, h = json.dumps(old), sha256_file(song)
    assert for_sheet(song, Saved(raw, h, False), fresh)[1]["analysisReused"] is False
    _, about = for_sheet(song, Saved(raw, h, True), never)
    assert about["analysisReused"] is True
    assert about["engine"] is None and about["engineVersion"] is None  # unknown, never guessed


def test_a_saved_v2_analysis_is_still_used_and_named(song):
    _, about = for_sheet(song, saved(song, engine="v2", engineVersion="2"), never)
    assert about["analysisReused"] is True and about["engine"] == "v2"


# ── is it sound ────────────────────────────────────────────────────────────

CH = SAVED["chordTimeline"]


@pytest.mark.parametrize("changes, reason", [
    ({"chordTimeline": [CH[1], CH[0]]}, "chord times are out of order"),
    ({"chordTimeline": [{"chord": "C", "start": 2.0, "end": 1.0}]}, "chord times are out of order"),
    ({"chordTimeline": [{"chord": "C", "start": 0.0, "end": 60.0}]}, "chord times don't fit"),
    ({"chordTimeline": [{"chord": "C", "start": -1.0, "end": 1.0}]}, "chord times don't fit"),
    ({"chordTimeline": [{"chord": "C", "start": float("nan"), "end": 1.0}]}, "chord times are damaged"),
    ({"chordTimeline": [{"chord": "C", "start": "0", "end": 1.0}]}, "chord times are damaged"),
    ({"chordTimeline": []}, "chords are missing"),
    ({"chordTimeline": [{"chord": "<b>", "start": 0.0, "end": 1.0}]}, "chords are damaged"),
    ({"beats": [0.0, 1.0, 0.5]}, "beat times are out of order"),
    ({"beats": [0.0, 1.0, 90.0]}, "beat times don't fit"),
    ({"beats": []}, "no beat times"),
    ({"beats": None}, "beat times are missing"),
    ({"downbeats": [4.0, 2.0]}, "bar times are out of order"),
    ({"bpm": 0}, "no usable tempo"),
    ({"beatsPerBar": 99}, "time signature is damaged"),
    ({"key": "nonsense"}, "key is damaged"),
    ({"durationSeconds": 200.0}, "length doesn't match"),
])
def test_unsound_analysis_is_redone_and_the_reason_is_told(song, changes, reason):
    with pytest.raises(Rejected, match=reason):
        check(saved(song, **changes), SECONDS)
    analysis, about = for_sheet(song, saved(song, **changes), fresh)
    assert analysis["chordTimeline"][0]["chord"] == "C"
    assert re.search(reason, about["analysisNote"]) and "analysed again" in about["analysisNote"]


@pytest.mark.parametrize("raw", ["", "not json", "[]", "null", "x" * (song_analysis.MAX_SAVED_BYTES + 1)],
                         ids=["empty", "not json", "list", "null", "too big"])
def test_unreadable_analysis_is_redone(song, raw):
    assert for_sheet(song, Saved(raw, "h", True), fresh)[1]["analysisReused"] is False


# ── all three sheet types ──────────────────────────────────────────────────

@pytest.fixture
def quick_sheets(monkeypatch):
    """The slow listening steps are replaced; the analysis, the grid and the drawing are real."""
    plucks = [{"start": s, "end": s + 0.4, "midi": 58 + i, "velocity": 0.6, "onset": 1.0, "brightness": 0.5} for i, s in enumerate((0.0, 2.0, 4.0, 6.0))]
    silent = np.zeros((2, 4410), dtype=np.float32)
    monkeypatch.setattr(sheet_generation, "analyze", never)
    monkeypatch.setattr("services.analysis_engine.analyze", never)
    monkeypatch.setattr(sheet_generation, "normalize_for_transcription", lambda p: _copy(p))
    monkeypatch.setattr("services.audio_extract.normalize_for_transcription", lambda p: _copy(p))
    monkeypatch.setattr(stem_separation, "decode_stereo", lambda _p: silent)
    monkeypatch.setattr(stem_separation, "separate", lambda *_a, **_k: {"vocals": silent})
    monkeypatch.setattr(sheet_generation, "transcribe_melody", lambda _p: [(s, s + 0.5, 62) for s in (0.0, 2.0, 4.0, 6.0)])
    monkeypatch.setattr(guitar_tab, "isolate_guitar", lambda m: m)
    monkeypatch.setattr(sheet_generation, "_talk_tagger", lambda: None)
    monkeypatch.setattr(guitar_tab, "transcribe_guitar", lambda *_a, **_k: copy.deepcopy(plucks))
    monkeypatch.setattr(instrument_engines, "route_sources", lambda *_a: [("piano", silent[0], None)])
    monkeypatch.setattr(instrument_engines, "profile_signal", lambda *_a: {})
    monkeypatch.setattr(instrument_engines, "transcribe_for", lambda *_a: copy.deepcopy(plucks))


def _copy(path):
    out = path + ".copy.wav"
    with open(path, "rb") as src, open(out, "wb") as dst:
        dst.write(src.read())
    return out


KINDS = {"vocals": {}, "guitar": {"instrument": "guitar"}, "detected": {"instrument_hint": "piano"}}


@pytest.mark.parametrize("kind", KINDS)
def test_every_sheet_uses_the_corrected_chords_tempo_meter_and_key(song, quick_sheets, kind):
    r = sheet_generation.generate(song, "Song", saved=saved(song, bpm=120.0), **KINDS[kind])
    assert [c["name"] for c in r["model"]["chords"]] == NAMES
    assert [c["start"] for c in r["model"]["chords"]] == [0.0, 4.0, 8.0, 12.0]
    assert (r["bpm"], r["timeSignature"], r["key"]) == (120.0, "4/4", "Bb Major")
    assert (r["engine"], r["engineVersion"], r["engineFallback"], r["analysisReused"]) == ("wavo", "1.2", False, True)
    assert r["musicxml"].count("<harmony") == len(NAMES)  # every chord is drawn, none dropped


@pytest.mark.parametrize("kind", KINDS)
def test_every_sheet_follows_a_corrected_meter(song, quick_sheets, kind):
    r = sheet_generation.generate(song, "Song", saved=saved(song, beatsPerBar=3, timeSignature="3/4", downbeats=[0.0, 1.5, 3.0, 4.5, 6.0]), **KINDS[kind])
    assert r["timeSignature"] == "3/4"


@pytest.mark.parametrize("kind", KINDS)
def test_every_fresh_sheet_uses_the_selected_engine_and_names_it(song, quick_sheets, monkeypatch, tmp_path, kind):
    monkeypatch.setenv("ANALYSIS_ENGINE", "wavo")
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "none.wavo"))
    monkeypatch.setattr(sheet_generation, "analyze", fresh)
    monkeypatch.setattr("services.analysis_engine.analyze", fresh)
    r = sheet_generation.generate(song, "Song", **KINDS[kind])
    assert r["engine"] == "v2" and r["engineFallback"] is True and "model file is missing" in r["engineWarning"]
    assert r["analysisReused"] is False and r["analysisNote"] is None


# ── API ────────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as c:
        yield c


def _post(client, song, data, name="song.wav", **params):
    with open(song, "rb") as fh:
        r = client.post("/api/sheet/generate", params={"sync": "true", **params}, files={"file": (name, fh, "audio/wav")}, data=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_api_analysis_saves_the_hash_of_the_uploaded_file(client, song, monkeypatch):
    import main

    monkeypatch.setattr(main, "analyze", lambda wav, report=None: {**fresh(wav), "chordProgression": ["C"], "durationSeconds": SECONDS})
    with open(song, "rb") as fh:
        body = client.post("/api/analyze", files={"file": ("song.wav", fh, "audio/wav")}).json()
    assert body["fileHash"] == sha256_file(song)
    assert (body["engine"], body["engineVersion"], body["engineFallback"]) == ("v2", "2", False)


@pytest.mark.parametrize("params", [{}, {"instrument": "guitar"}, {"instrument_hint": "piano"}])
def test_api_sheet_reuses_the_saved_analysis(client, song, quick_sheets, params):
    r = _post(client, song, {"saved_analysis": saved(song).raw}, name="renamed.wav", **params)
    assert r["analysisReused"] is True and [c["name"] for c in r["model"]["chords"]] == NAMES


def test_api_hashes_the_file_itself_and_does_not_believe_the_app(client, song, quick_sheets, monkeypatch):
    monkeypatch.setattr(sheet_generation, "analyze", fresh)
    r = _post(client, song, {"saved_analysis": json.dumps({**SAVED, "fileHash": "0" * 64}), "current_song": "true"})
    assert r["analysisReused"] is False and "different file" in r["analysisNote"]


def test_api_a_pasted_link_is_always_analysed_again(client, song, quick_sheets, monkeypatch):
    import main

    monkeypatch.setattr(main, "fetch_media", lambda *_a: (_copy(song), "clip.wav"))
    monkeypatch.setattr(sheet_generation, "analyze", fresh)
    r = client.post("/api/sheet/generate", params={"sync": "true"}, data={"url": "https://youtu.be/x", "saved_analysis": saved(song).raw}).json()
    assert r["analysisReused"] is False and r["engine"] == "v2"
