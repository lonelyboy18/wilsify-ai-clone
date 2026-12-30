"""
v2 on instruments that aren't tuned to A440. It measures the tuning in semitones, but librosa.cqt wants it in bins, a third of a semitone here,
so only a third of the correction is made. V2_FULL_TUNING=1 makes all of it. Off unless it is set, so nothing changes by itself.
"""
import numpy as np
import pytest

from services import analysis_engine as v2

SR = v2.ANALYSIS_SR
SONG = [("C", (48, 52, 55, 60)), ("Am", (45, 52, 57, 60)), ("F", (41, 48, 53, 57)), ("G", (43, 50, 55, 59))]


def song(cents, bars=8, beat=0.6):
    t = np.arange(int(4 * beat * SR)) / SR
    out = []
    for i in range(bars):
        bar = np.zeros(len(t))
        for m in SONG[i % 4][1]:
            f = 440 * 2 ** ((m - 69 + cents / 100) / 12)
            for k in range(4):  # one strum on every beat
                u = np.clip(t - k * beat, 0, None)
                bar += (t >= k * beat) * np.exp(-3 * u) * sum(np.sin(2 * np.pi * f * h * u) / h ** 1.5 for h in range(1, 6))
        out.append(bar)
    y = np.concatenate(out)
    return (0.5 * y / np.abs(y).max()).astype(np.float32)


def right(cents):
    found, bar = v2.analyze_from_array(song(cents), SR)["chordTimeline"], 2.4
    good = sum(max(0, min(c["end"], (i + 1) * bar) - max(c["start"], i * bar)) for i in range(8) for c in found if v2.triad_of(c["chord"]) == v2.triad_of(SONG[i % 4][0]))
    return good / (8 * bar)


@pytest.mark.parametrize("cents", [-40, -30, 30, 40])
def test_with_the_setting_a_detuned_song_gets_the_chords_of_a_tuned_one(monkeypatch, cents):
    monkeypatch.setenv("V2_FULL_TUNING", "1")
    assert right(cents) >= right(0) - 0.03 and right(cents) > 0.9


@pytest.mark.parametrize("value", [None, "", "0", "false", "off", "nonsense"])
def test_it_is_off_unless_it_is_turned_on(monkeypatch, value):
    monkeypatch.delenv("V2_FULL_TUNING", raising=False)
    if value is not None:
        monkeypatch.setenv("V2_FULL_TUNING", value)
    used = []
    real = v2.librosa.cqt
    monkeypatch.setattr(v2.librosa, "cqt", lambda **k: used.append(k.get("tuning")) or real(**k))
    y = song(30, bars=1)
    v2._chroma_features(y, SR)
    assert used == [pytest.approx(float(v2.librosa.estimate_tuning(y=y, sr=SR)))] * 2  # exactly what is passed today


def test_when_it_is_on_the_tuning_is_given_in_bins(monkeypatch):
    monkeypatch.setenv("V2_FULL_TUNING", "1")
    used = []
    real = v2.librosa.cqt
    monkeypatch.setattr(v2.librosa, "cqt", lambda **k: used.append(k.get("tuning")) or real(**k))
    v2._chroma_features(song(30, bars=1), SR)
    assert used == [pytest.approx(0.9, abs=0.1)] * 2  # 0.3 of a semitone is 0.9 of a bin
