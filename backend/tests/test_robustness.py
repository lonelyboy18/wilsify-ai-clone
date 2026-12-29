"""evaluation/robustness.py: rough versions of a clip change what they say they change, and nothing else."""
import json

import numpy as np
import pytest

pytest.importorskip("mir_eval")
from evaluation import robustness as R  # noqa: E402

SR = 22050


def tone(hz=440.0, seconds=6.0, start=2.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.4 * np.sin(2 * np.pi * hz * t) * (t >= start)).astype(np.float32)


def pitch(y):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    return s.argmax() * SR / (8 * len(y))


def begins(y, hz=440.0):
    """When the tone starts; listens around the tone, so that a pop of the record isn't taken for it."""
    n = SR // 50
    loud = np.abs(np.convolve(y * np.exp(-2j * np.pi * hz * np.arange(len(y)) / SR), np.ones(n) / n, "same"))
    return np.argmax(loud > 0.5 * np.percentile(loud, 90)) / SR


@pytest.mark.parametrize("cents", [-50, -10, 30, 50])
def test_a_shift_moves_the_pitch_by_that_much_and_the_labels_with_it(cents):
    y, stretch = R.make(f"{cents:+d} cents", tone(), SR, "x")
    assert 1200 * np.log2(pitch(y) / 440) == pytest.approx(cents, abs=0.5)
    assert begins(y) == pytest.approx(2.0 * stretch, abs=0.01)


@pytest.mark.parametrize("name", ["vinyl", "echo", "phone", "mp3_32"])
def test_rough_sound_keeps_pitch_and_time(name):
    if name.startswith("mp3") and not __import__("services.audio_extract", fromlist=["x"]).find_ffmpeg():
        pytest.skip("no ffmpeg")
    y, stretch = R.make(name, tone(), SR, "x")
    assert stretch == 1.0 and len(y) == len(tone()) and np.isfinite(y).all()
    assert abs(1200 * np.log2(pitch(y) / 440)) < (7 if name == "vinyl" else 2)  # a record sways by 6 cents
    assert begins(y) == pytest.approx(2.0, abs=0.04)
    assert np.array_equal(y, R.make(name, tone(), SR, "x")[0])  # the same clip, the same noise


def test_players_for_final_checks_are_refused(tmp_path):
    with pytest.raises(ValueError):
        R.run([{"id": "03_BN1-129-Eb_comp"}], str(tmp_path))
    with pytest.raises(ValueError):
        R.report([{"id": "05_BN1-129-Eb_comp"}], str(tmp_path))
    assert not set(R.PLAYERS) & {"03", "04", "05"}


def test_the_report_gives_drops_and_finds_whole_clips_a_semitone_away(tmp_path):
    labels = [(0.0, 4.0, "C:maj"), (4.0, 8.0, "Bb:min")]
    right = [{"start": 0, "end": 4, "chord": "C", "confidence": .9}, {"start": 4, "end": 8, "chord": "Bbm", "confidence": .4}]
    up = [{**right[0], "chord": "C#"}, {**right[1], "chord": "Bm"}]
    some = [{"id": f"00_{i}", "set": "guitar", "labels": labels} for i in range(12)]
    for c in some:
        (tmp_path / f"{c['id']}.json").write_text(json.dumps({f"{k}|v2": {"chords": x, "limit": .5, "stretch": 1.0} for k, x in (("clean", right), ("+50 cents", up))}))
    text = R.report(some, str(tmp_path), ("clean", "+50 cents"), ("v2",))
    assert "| clean (score, not a drop) | 100.0 | 100.0 | 100.0 | 100.0 | | 50% | 0 | |" in text
    assert "| +50 cents | -100.0 | -100.0 | -100.0 | -100.0 | -100.0 to -100.0 | 50% | 12 | **yes** |" in text
