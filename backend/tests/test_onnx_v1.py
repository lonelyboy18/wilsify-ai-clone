"""The opt-in onnx_v1 engine: feature layout, decoding, fallback. No trained model is needed."""

import numpy as np
import pytest

from services.onnx_v1 import decode, engine, features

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
    monkeypatch.setenv("WILSIFY_ONNX_MODEL", str(tmp_path / "none.onnx"))
    assert engine.available() is False
    with pytest.raises(engine.ModelUnavailable):
        engine.analyze_from_array(_tone([57]), features.SR)


def test_api_falls_back_to_v2_when_the_model_is_missing(monkeypatch, tmp_path):
    main = pytest.importorskip("main")
    monkeypatch.setenv("ANALYSIS_ENGINE", "onnx_v1")
    monkeypatch.setenv("WILSIFY_ONNX_MODEL", str(tmp_path / "none.onnx"))
    monkeypatch.setattr(main, "analyze", lambda path, report: {"engine": "v2"})
    assert main._analyze_with_selected_engine("x.wav", lambda *_: None) == {"engine": "v2"}


def test_the_newest_model_on_this_machine_is_used(monkeypatch, tmp_path):
    from services.onnx_v1 import engine as e

    monkeypatch.delenv("WILSIFY_ONNX_MODEL", raising=False)
    monkeypatch.setattr(e, "ARTIFACTS", str(tmp_path))
    (tmp_path / "wilsify_audio_v1.onnx").write_bytes(b"")
    assert e.model_path().endswith("wilsify_audio_v1.onnx")
    (tmp_path / "wilsify_audio_v1_1.onnx").write_bytes(b"")
    assert e.model_path().endswith("wilsify_audio_v1_1.onnx")
    (tmp_path / "wilsify_audio_v1_2.onnx").write_bytes(b"")
    assert e.model_path().endswith("wilsify_audio_v1_2.onnx")
    monkeypatch.setenv("WILSIFY_ONNX_MODEL", str(tmp_path / "mine.onnx"))
    assert e.model_path().endswith("mine.onnx")
