"""The rules that check GuitarSet's chord labels: only the notes and the chord sheet count, and unclear chords are left out."""
import ast
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("numba")
from ml_training.data import clean_guitarset as C  # noqa: E402

A, E = 9, 4


def ring(*midi, start=0.0, end=2.0):
    return [(start, end, m) for m in midi]


def judge(old, sheet, notes, end=2.0):
    new, decision, reason = C.decide(old, sheet, notes, 0.0, end)
    return C.name(new) if new else reason, decision


def test_a_label_that_fits_its_notes_stays():
    assert judge((0, 3, 0), 0, ring(48, 52, 55, 59)) == ("Cmaj7", "kept")
    assert judge((0, 0, 7), 0, ring(43, 48, 52)) == ("C/G", "kept")
    assert judge((9, 4, 9), 9, ring(45, 48, 52, 55)) == ("Am7", "kept")


def test_a_label_is_changed_when_the_notes_name_one_other_chord():
    assert judge((0, 2, 0), 0, ring(48, 52, 55)) == ("C", "changed")  # no seventh is played
    assert judge((0, 0, 0), 0, ring(48, 52, 55, 58)) == ("C7", "changed")
    assert judge((0, 0, 0), 0, ring(45, 48, 52)) == ("Am", "changed")  # another root, and it is the lowest note


@pytest.mark.parametrize("notes, why", [
    (ring(48, 55), "a note that names it is missing"),  # a power chord: major or minor?
    (ring(52, 55, 58), "the root is not played"),
    (ring(48, 52, 55, 61, 66), "other notes are played as well"),
    (ring(48, 52, 55) + ring(59, start=0.0, end=0.35), "sounds only a little"),
    ([], "almost nothing is played"),
])
def test_unclear_chords_are_left_out(notes, why):
    text, decision = judge((0, 0, 0), 0, notes)
    assert decision == "unsure" and why in text


def test_two_names_for_the_same_notes_need_the_lowest_note_and_the_sheet_to_agree():
    assert judge((A, 5, A), A, ring(45, 52, 59)) == ("Asus2", "kept")
    assert judge((A, 5, E), A, ring(40, 45, 52, 59))[1] == "unsure"  # A on the sheet, E at the bottom: Asus2 or Esus4
    assert judge((A, 5, E), E, ring(40, 45, 52, 59)) == ("Esus4", "changed")


def test_short_chords_and_notes_of_the_neighbours():
    assert judge((0, 0, 0), 0, ring(48, 52, 55, end=0.4), end=0.4)[1] == "unsure"
    before, after = [(-1.0, 0.25, 58)], [(1.95, 3.0, 53)]
    assert judge((0, 0, 0), 0, ring(48, 52, 55) + before + after) == ("C", "kept")


def test_no_model_is_asked():
    names = {n.name for x in ast.walk(ast.parse(Path(C.__file__).read_text(encoding="utf-8"))) if isinstance(x, (ast.Import, ast.ImportFrom)) for n in x.names}
    assert names == {"argparse", "csv", "glob", "json", "os", "Counter", "numpy", "guitarset", "synth_dataset", "theory"}


def test_the_originals_are_only_read(tmp_path, monkeypatch, capsys):
    def track(space, *rows):
        return {"namespace": space, "data": [{"time": a, "duration": b - a, "value": v} for a, b, v in rows]}
    song = tmp_path / "00_Test1-100-C_comp.jams"
    song.write_text(json.dumps({"annotations": [track("chord", (0, 2, "C:maj"), (2, 4, "A:min")), track("chord", (0, 2, "C:7/1"), (2, 4, "A:min7/1")),
                                                track("note_midi", *ring(48.1, 52.0, 55.2), *ring(45, 48, 52, 55, start=2.0, end=4.0))]}))
    before, out = song.read_bytes(), tmp_path / "new.csv"
    monkeypatch.setattr(sys, "argv", ["x", "--source", str(tmp_path), "--out", str(out)])
    C.main()
    rows = list(csv.DictReader(out.open()))
    assert [(r["sheet_label"], r["old_label"], r["new_label"], r["decision"]) for r in rows] == [("C:maj", "C7", "C", "changed"), ("A:min", "Am7", "Am7", "kept")]
    assert song.read_bytes() == before and "2 chords" in capsys.readouterr().out
