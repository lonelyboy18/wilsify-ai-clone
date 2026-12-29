"""evaluation/compare_engines.py: three engines, one measure."""
import json
from pathlib import Path

import pytest

pytest.importorskip("mir_eval")
from evaluation import compare_engines as X  # noqa: E402


def marks(found, truth):
    seconds, m = X.compare([{"start": 0, "end": 4, "chord": found}], [(0.0, 4.0, X.harte(truth))])
    return dict(zip(X.MEASURES, m[0]))


@pytest.mark.parametrize("a,b,same", [("Cmaj7", "C:maj7", "C:maj7"), ("F#m7/E", "F#:min7/b7", "F#:min7"), ("Bbm7b5", "Bb:hdim7", "Bb:dim"),
                                      ("Cadd9", "C:maj(9)", "C:maj(9)"), ("D7", "D:13", "D:7"), ("N", "N", "N"), ("Gsus4", "G:sus4(b7)", "G:sus4")])
def test_every_engine_is_read_by_the_same_rule(a, b, same):
    assert X.harte(a) == X.harte(b) == same


def test_an_unknown_name_is_an_error_not_a_plain_chord():
    with pytest.raises(ValueError):
        X.harte("C:weird")


def test_what_each_measure_asks():
    assert marks("C", "Cmaj7") == {"root": 1, "majmin": 1, "sevenths": 0, "full": 0}
    assert marks("Cm", "C") == {"root": 1, "majmin": 0, "sevenths": 0, "full": 0}
    assert marks("Db", "C#") == {"root": 1, "majmin": 1, "sevenths": 1, "full": 1}
    assert marks("C", "Csus4") == {"root": 1, "majmin": -1, "sevenths": -1, "full": 0}  # not a major or minor chord: not counted
    assert marks("C", "Cadd9")["full"] == 0 and marks("Cadd9", "C")["full"] == 0


def test_silence_and_missing_chords_count_as_wrong():
    seconds, m = X.compare([{"start": 1, "end": 2, "chord": "C"}], [(0.0, 4.0, "C:maj")])
    assert seconds.sum() == pytest.approx(4) and (seconds * m[:, 0]).sum() == pytest.approx(1)


def test_unclear_seconds_are_in_all_and_not_in_clear(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text("recording,start,end,sheet_label,played_label,old_label,new_label,decision,reason\n"
                 "03_X,0,2,C,C,C,Cmaj7,changed,\n03_X,2,5,C,C,G,unsure,unsure,\n", encoding="utf-8")
    labels = X.read_labels(str(f))["03_X"]
    assert labels == {"all": [(0, 2, "C:maj"), (2, 5, "G:maj")], "clear": [(0, 2, "C:maj7")]}
    found = [{"start": 0, "end": 5, "chord": "G"}]
    assert X.compare(found, labels["clear"])[0].sum() == pytest.approx(2)
    assert X.compare(found, labels["all"])[0].sum() == pytest.approx(5)


def test_only_recordings_every_engine_has_are_compared_and_overlap_is_said(tmp_path):
    for engine, clips in {"v2": ["03_A1-1", "00_A1-1"], "wavo": ["03_A1-1", "03_B1-1", "00_A1-1"]}.items():
        (tmp_path / engine).mkdir()
        for c in clips:
            (tmp_path / engine / f"{c}.json").write_text(json.dumps({"chords": [{"start": 0, "end": 2, "chord": "C"}]}))
    labels = {c: {"all": [(0.0, 2.0, "C:maj")], "clear": [(0.0, 1.0, "C:maj")]} for c in ("03_A1-1", "03_B1-1", "00_A1-1")}
    text = X.report(str(tmp_path), ("v2", "wavo"), labels)
    assert text.count("(1 recordings)") == 4 and "OVERLAP" in text and "ALL parts, old labels" in text


def test_lv_chordia_stays_blocked_in_the_product():
    from services import license_guard
    assert "lv-chordia" in license_guard.BLOCKED
    services = Path(X.BACKEND_DIR) / "services"
    assert "compare_engines" not in "".join(p.read_text(encoding="utf-8") for p in services.rglob("*.py"))
