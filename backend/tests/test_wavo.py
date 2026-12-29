"""The opt-in wavo engine: feature layout, decoding, fallback. No trained model is needed."""

import numpy as np
import pytest

from services.wavo import decode, engine, features

FPS = features.FPS


def _tone(midi_notes, seconds=2.0, cents=0.0):
    t = np.arange(int(seconds * features.SR)) / features.SR
    return sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69 + cents / 100) / 12) * t) for m in midi_notes).astype(np.float32)


def _log_probs(index, classes, strength=4.0):
    x = np.zeros((len(index), classes))
    x[np.arange(len(index)), index] = strength
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def test_features_put_a_note_on_its_own_bin():
    _, stored = features.log_vqt(_tone([57]))  # A3 = 33 semitones above C1
    column = features.model_input(stored)[:, 40]
    assert column.shape == (features.N_BINS,)
    assert int(column.argmax()) == 33 * 3


@pytest.mark.parametrize("cents", [-35, -12, 0, 20, 35])
def test_tuning_is_measured_and_removed(cents):
    tuning, stored = features.log_vqt(_tone([57, 61, 64], cents=cents))
    assert tuning * 100 == pytest.approx(cents, abs=3)
    assert int(features.model_input(stored)[:120, 40].argmax()) % 3 == 0


def test_transposing_the_window_matches_transposing_the_audio():
    low = features.model_input(features.log_vqt(_tone([57, 61, 64]))[1], semitones=2)[:, 40]
    high = features.model_input(features.log_vqt(_tone([59, 63, 66]))[1])[:, 40]
    assert np.abs(low - high)[60:180].mean() < 0.05


def test_chords_slash_bass_and_no_chord_are_decoded():
    n = int(2 * FPS)
    root = np.repeat([0, 7, 9, 12], n)       # C, G/B, Am, nothing
    quality = np.repeat([0, 0, 1, 10], n)
    bass = np.repeat([0, 11, 9, 12], n)
    segs = decode.decode_chords(_log_probs(root, 13), _log_probs(quality, 11), _log_probs(bass, 13),
                                np.full(4 * n, -3.0), 0, "major", FPS)
    timeline = engine._timeline(segs, 0, "major", 4 * n / FPS, 0.5)
    assert [s["chord"] for s in timeline] == ["C", "G/B", "Am"]
    assert timeline[1]["start"] == pytest.approx(2.0, abs=0.05)
    assert segs[-1]["state"] == decode.NO_CHORD


def test_one_frame_flicker_does_not_become_a_chord():
    root = np.zeros(200, int)
    root[100] = 6
    segs = decode.decode_chords(_log_probs(root, 13), _log_probs(np.zeros(200, int), 11), _log_probs(root, 13),
                                np.full(200, -3.0), 0, "major", FPS)
    assert len(segs) == 1


def _heard(root, beats, noise=()):
    """A song at 120 BPM from one root per half beat; `noise`: (frame, frames, root) moments that sound like something else."""
    frames = np.repeat(root, int(round(0.25 * FPS)))
    for at, size, other in noise:
        frames[at: at + size] = other
    n = len(frames)
    return decode.decode_chords(_log_probs(frames, 13), _log_probs(np.zeros(n, int), 11), _log_probs(frames, 13),
                                np.full(n, -3.0), 0, "major", FPS, beats=beats)


def test_chords_change_on_half_beats_and_a_short_odd_moment_changes_nothing():
    roots = np.repeat([0, 5, 7, 0], 8)  # C F G C, two bars' worth of half beats each
    beats = np.arange(0, 8.01, 0.5) * round(0.25 * FPS) / FPS / 0.25
    segs = _heard(roots, beats, noise=[(20, 4, 1), (150, 5, 6)])
    assert [s["state"] // 10 for s in segs] == [0, 5, 7, 0]
    edges = decode.half_beats(beats, segs[-1]["end"], FPS)
    assert all(s["start"] in edges for s in segs)


def test_a_quick_chord_of_one_beat_is_kept():
    roots = np.array([0] * 8 + [5] * 2 + [0] * 8)
    beats = np.arange(0, 4.51, 0.5) * round(0.25 * FPS) / FPS / 0.25
    assert [s["state"] // 10 for s in _heard(roots, beats)] == [0, 5, 0]


@pytest.mark.parametrize("beats", [None, np.array([]), np.array([0.5, 1.0])])
def test_without_a_beat_the_chords_are_still_found(beats):
    assert [s["state"] // 10 for s in _heard(np.repeat([0, 5], 8), beats)] == [0, 5]


def test_every_part_keeps_its_three_likeliest_chords():
    segs = _heard(np.repeat([0, 5, 7], 8), np.arange(0, 6.01, 0.5) * round(0.25 * FPS) / FPS / 0.25)
    for s in segs:
        states, shares = zip(*s["options"])
        assert states[0] == s["state"] and states[1] == s["alternative"] and len(set(states)) == 3
        assert shares[1] >= shares[2] and sum(shares) <= 1.0 + 1e-6
    timeline = engine._timeline(segs, 0, "major", 6.0, 0.5)
    assert timeline[0]["options"][0] == {"chord": "C", "percent": round(100 * segs[0]["confidence"])}
    assert timeline[0]["options"][1]["chord"] == timeline[0]["alternative"]


@pytest.mark.parametrize("bpm,per_bar", [(72, 4), (120, 4), (96, 3)])
def test_beats_tempo_and_bar_length(bpm, per_bar):
    times = np.arange(0.5, 30, 60 / bpm)
    n = int(30 * FPS)
    beat, down = np.full(n, -4.0), np.full(n, -4.0)
    at = np.round(times * FPS).astype(int)
    beat[at[at < n]] = 3.0
    down[at[::per_bar][at[::per_bar] < n]] = 3.0
    beats = decode.track_beats(beat, FPS)
    assert decode.tempo_of(beats) == pytest.approx(bpm, rel=0.02)
    found, starts = decode.track_downbeats(down, beats, FPS)
    assert found == per_bar
    assert np.abs(beats[starts][1:-1][:, None] - times[None]).min(axis=1).max() < 0.05


def test_missing_model_is_reported_not_crashed(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "none.wavo"))
    assert engine.available() is False
    with pytest.raises(engine.ModelUnavailable):
        engine.analyze_from_array(_tone([57]), features.SR)


def test_the_newest_model_on_this_machine_is_used(monkeypatch, tmp_path):
    from services.wavo import engine as e

    monkeypatch.delenv("WAVO_MODEL", raising=False)
    monkeypatch.setattr(e, "ARTIFACTS", str(tmp_path))
    (tmp_path / "wavo_1_0.wavo").write_bytes(b"")
    assert e.model_path().endswith("wavo_1_0.wavo")
    (tmp_path / "wavo_1_1.wavo").write_bytes(b"")
    assert e.model_path().endswith("wavo_1_1.wavo")
    (tmp_path / "wavo_1_2.wavo").write_bytes(b"")
    assert e.model_path().endswith("wavo_1_2.wavo")
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "mine.wavo"))
    assert e.model_path().endswith("mine.wavo")


def test_the_model_version_comes_from_the_file_in_use(monkeypatch, tmp_path):
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "wavo_1_2.wavo"))
    assert engine.model_version() == "1.2"
    monkeypatch.setenv("WAVO_MODEL", str(tmp_path / "mine.wavo"))
    assert engine.model_version() == "mine"
