"""The made songs in styles (ml_training/data/synth_dataset.py --styles): their facts have a source, and every chord label is what is played."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("numba")
from ml_training.data import synth_dataset as S  # noqa: E402

GUIDE = list(csv.DictReader(open(ROOT / "ml_training/data/style_guide.csv", encoding="utf-8")))


@pytest.fixture
def heard(monkeypatch):
    """Songs without making sound (the soundfont player isn't installed with the app); keeps what would be played."""
    played = {}

    def fake(parts, seconds, detune):
        played["parts"] = parts
        return np.ones(int(seconds * S.F.SR) + 1, np.float32)
    monkeypatch.setattr(S, "render_sf", fake)
    monkeypatch.setattr(S, "render_strings", lambda rng, ev, seconds, sr, detune: played.setdefault("strings", ev) and np.ones(int(seconds * sr) + 1, np.float32))
    monkeypatch.setattr(S, "render_voice", lambda rng, ev, seconds, sr, female, detune: np.ones(int(seconds * sr) + 1, np.float32))
    monkeypatch.setattr(S, "phone", lambda rng, y, sr, strength=1.0: y)
    return played


def test_every_fact_has_a_source_or_says_that_none_was_found():
    assert {row["style"] for row in GUIDE} == set(S.STYLES)
    for style in S.STYLES:
        assert {"chords", "tempo", "strumming", "fingerpicking", "instruments"} <= {row["topic"] for row in GUIDE if row["style"] == style}
    for row in GUIDE:
        assert row["url"].startswith("https://") != (row["source_type"] == "gap"), row


@pytest.mark.parametrize("style", ["pop", "rock", "blues", "funk", "konkani", "goan"])
def test_tempos_are_the_ones_in_the_guide(style):
    low, high = next((float(r["low"]), float(r["high"])) for r in GUIDE if r["style"] == style and r["topic"] == "tempo")
    assert S.STYLES[style]["bpm"] == (low, high)


@pytest.mark.parametrize("seed", range(36))  # every style with every texture
def test_the_labels_are_what_is_played(heard, seed):
    style, texture = S.style_of(seed)
    y, song = S.style_song(seed, "train", 16, style, texture)
    assert len(y) == 16 * S.F.SR and song["style"] == style and len(song["chords"]) >= 3
    guitar = heard.get("strings") or heard["parts"][0][0]
    chords = [e for e in guitar if e[1] > 0.05]
    named = [c for c in song["chords"] if c[3] in (5, 6) and min(c[1], 16) - c[0] > 0.3]
    for a, b, root, quality, _ in named:  # a sus never has its third, in the guitar's own notes
        notes = {(m - root) % 12 for t, d, m, _ in chords if a - 0.03 <= t < min(b, 16) - 0.05}
        assert not notes & {3, 4}, (style, texture, notes)
    again, _ = S.style_song(seed, "train", 16, style, texture)
    assert np.array_equal(y, again)


def test_wrong_labels_are_caught():
    song = {"chords": [[0.0, 2.0, 0, 6, 0]]}  # Csus4

    def play(*notes):
        return [w for _, w in S.check_labels(song, [(0.0, 1.9, m, 0.8) for m in notes], 2.0)]
    assert play(48, 53, 55) == []
    assert "missing" in play(48, 52, 55)[0]  # C major
    assert "third" in play(48, 52, 53, 55)[0]  # the third sounds as well
    assert "missing" in play(48, 55)[0]  # only a power chord
    song["chords"] = [[0.0, 2.0, 7, 5, 7]]
    assert "missing" in play(48, 53, 55)[0] and play(43, 45, 50) == []  # Gsus2 is G A D
    song["chords"] = [[0.0, 2.0, 0, 0, 0]]
    assert "other notes" in play(48, 52, 55, 58, 61)[0]


def test_bars_that_the_model_has_no_name_for_are_left_out_of_its_meter_lesson(tmp_path):
    pytest.importorskip("torch")
    from ml_training import train
    np.save(tmp_path / "x_0.npy", np.zeros((2, 4, 8), np.uint8))
    np.save(tmp_path / "y_0.npy", np.zeros((2, 6, 8), np.int8))
    np.savez(tmp_path / "meta_0.npz", key=np.array([0, 1]), meter=np.array(["6/4", "3/4"]))
    assert train.Clips(str(tmp_path)).meter.tolist() == [-1, 1]
