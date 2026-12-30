"""The live timeline uses Wavo's chords, key and beats when Wavo is the selected engine. No model file needed."""
import numpy as np
import pytest

from services.pipeline import live, timeline
from services.pipeline.beat_capo_tracker import solve_capo
from services.pipeline.dsp_pipeline import ANALYSIS_SR as SR
from services.pipeline.timeline import TimelineOrchestrator, song_chords, song_grid
from services.wavo import decode, features


def tone(seconds):
    t = np.arange(int(seconds * SR)) / SR
    return (0.2 * sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0)) * (0.6 + 0.4 * np.sign(np.sin(4 * np.pi * t)))).astype(np.float32)


def result(**changes):
    chord = {"confidence": 0.9, "alternative": "C", "role": "main"}
    return {"key": "Gb Major", "keyConfidence": 0.8, "bpm": 120.0, "timeSignature": "4/4", "beatsPerBar": 4,
            "beats": [i * 0.5 for i in range(40)], "downbeats": [i * 0.5 for i in range(2, 40, 4)],
            "chordTimeline": [{**chord, "chord": "Cb", "start": 0.0, "end": 4.0, "passing": False},
                              {**chord, "chord": "Ebm7/Db", "start": 4.0, "end": 17.013, "passing": False},
                              {**chord, "chord": "Dbsus4", "start": 17.013, "end": 17.4, "passing": True}], **changes}


def test_file_timeline_shows_song_analysis_chords_key_and_tempo():
    orch = TimelineOrchestrator(song_analyzer=lambda y, sr: result())
    chunks = list(orch.stream(tone(20), SR))
    final = orch.finish()
    assert [c["symbol"] for c in final["chords"]] == ["Cb", "Ebm7/Db", "Dbsus4", "N"]  # joined over the 15 s chunk edge
    assert [c["type"] for c in final["chords"]] == ["chord", "chord", "passing", "no_chord"]
    assert abs(final["chords"][2]["start"] - 17.013) <= timeline.ATTACK_SNAP
    assert final["chords"][1]["quality"] == "min7" and final["chords"][1]["root"] == "Eb"
    assert final["key"] == "Gb Major" and {s["key"] for s in final["key_segments"]} == {"Gb Major"}
    assert (final["bpm"], final["meter"], final["bar1_time"], final["pickup_beats"]) == (120.0, "4/4", 1.0, 2)
    assert chunks[0].metadata.current_key == "Gb Major" and chunks[-1].metadata.engines["chords"] == "wavo"


def test_wavo_failing_leaves_the_template_engine_in_charge():
    def broken(y, sr):
        raise RuntimeError("no model")

    orch = TimelineOrchestrator(song_analyzer=broken)
    list(orch.stream(tone(6), SR))
    assert orch.finish()["engines"]["chords"] == "templates+viterbi"


def test_six_eight_is_counted_in_eighths():
    beats, per_bar = song_grid(result(timeSignature="6/8", beatsPerBar=2, beats=[0.0, 0.9, 1.8]))
    assert per_bar == 6 and beats == pytest.approx([0, .3, .6, .9, 1.2, 1.5, 1.8])


def test_gaps_between_chords_become_no_chord():
    r = result()
    r["chordTimeline"] = r["chordTimeline"][1:2]
    assert [(c["symbol"], c["start"], c["end"]) for c in song_chords(r, 20.0)] == [
        ("N", 0.0, 4.0), ("Ebm7/Db", 4.0, 17.013), ("N", 17.013, 20.0)]


@pytest.mark.parametrize("symbol", ["Cb", "Fb", "E#", "B#", "Abm7/Cb"])
def test_capo_reads_every_spelling(symbol):
    assert solve_capo([{"start": 0, "end": 1, "symbol": symbol}], "Gb Major").to_dict()


class FakeWavo:
    """Always hears F# minor 7."""
    calls = 0

    def run_network(self, stored):
        FakeWavo.calls += 1
        n = stored.shape[1]
        def sure(classes, i):
            x = np.full((n, classes), -8.0)
            x[:, i] = -0.01
            return x
        return {"root": sure(13, 6), "quality": sure(11, 4), "bass": sure(13, 6), "change": np.zeros((n, 1)),
                "key": np.zeros(24), "meter": np.zeros(3)}


def test_microphone_uses_wavo_after_two_seconds(monkeypatch):
    monkeypatch.setattr(live, "wavo_engine", lambda: FakeWavo())
    session = live.LiveTimelineSession(SR)
    frames = session.push(tone(4).tobytes())
    assert frames[-1]["chord"]["symbol"] == "F#m7" and frames[-1]["chord"]["quality"] == "min7"
    assert frames[25]["chord"] is None or frames[25]["chord"]["symbol"] != "F#m7"  # 1 s: templates
    assert 1 <= FakeWavo.calls <= 6  # every 0.4 s or slower, not on every analysis


def test_microphone_survives_a_broken_wavo(monkeypatch):
    class Broken:
        def run_network(self, stored):
            raise RuntimeError("boom")

    monkeypatch.setattr(live, "wavo_engine", lambda: Broken())
    assert live.LiveTimelineSession(SR).push(tone(4).tobytes())[-1]["chord"]["symbol"].startswith("C")


def test_only_the_selected_engine_is_used(monkeypatch):
    monkeypatch.setenv("ANALYSIS_ENGINE", "v2")
    assert timeline.wavo_engine() is None and timeline.default_song_analyzer() is None
