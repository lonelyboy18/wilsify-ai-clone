"""The labels and scores of evaluation/open_music.py, on small made-up files."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import open_music as om  # noqa: E402


def jams(tmp_path):
    def item(t, d, value):
        return {"time": t, "duration": d, "value": value, "confidence": None}

    beats = [item(i * 0.5, 0, {"position": i % 4 + 1, "beat_units": 4, "measure": 1, "num_beats": 4}) for i in range(8)]
    kinds = [("beat_position", beats), ("tempo", [item(0, 4, 120.0)]), ("key_mode", [item(0, 4, "Eb:major")]),
             ("chord", [item(0, 1, "D#:maj"), item(1, 1, "D#:maj"), item(2, 2, "C:min")]), ("chord", [item(0, 4, "D#:sus2(7)/1")])]
    path = tmp_path / "00_BN1-120-Eb_comp.jams"
    path.write_text(json.dumps({"annotations": [{"namespace": k, "data": d} for k, d in kinds]}))
    return om.read_jams(str(path))


def test_guitarset_labels(tmp_path):
    truth = jams(tmp_path)
    assert truth["bpm"] == 120 and truth["key"] == "Eb major" and truth["time_signature"] == "4/4"
    assert truth["chords"] == [{"start": 0, "end": 2, "chord": "D#"}, {"start": 2, "end": 4, "chord": "Cm"}]  # the lead sheet's
    assert truth["downbeats"] == [0, 2]


@pytest.mark.parametrize("label,name,simple", [("C:hdim7", "Cm7b5", "Cm"), ("A#:7", "A#7", "A#"), ("F:maj7/3", "Fmaj7", "F"), ("N", "N", "N")])
def test_chord_names(label, name, simple):
    assert om.app_chord(label) == name and om._majmin(name) == simple


def test_a_perfect_a_half_speed_and_a_failed_answer(tmp_path):
    truth = jams(tmp_path)
    right = {**truth, "key": "D# Major"}
    assert set(om.score(right, truth).values()) == {1.0}
    slow = om.score({**right, "bpm": 60}, truth)
    assert (slow["tempo"], slow["tempo_or_double"]) == (0.0, 1.0)
    assert set(om.score({"error": "x"}, truth).values()) == {0.0}


def test_full_band_labels(tmp_path):
    folder = tmp_path / "aam" / "tinyAAM" / "annotations"
    folder.mkdir(parents=True)
    (folder / "0001_mix.mp3").write_bytes(b"")
    (folder / "0001_beatinfo.arff").write_text("@DATA\n0.0,1,1,'Fmaj'\n0.5,1,2,'Fmaj'\n1.0,1,3,'Dmin'\n1.5,1,4,'N.C.'\n")
    (folder / "0001_segments.arff").write_text("@DATA\n0.0,'A',120,'Fmaj','[]','[]'\n1.5,'B',120,'Gmin','[]','[]'\n2.0,'end',0,'','[]','[]'\n")
    truth = om.aam(str(tmp_path))[0]["truth"]
    assert (truth["bpm"], truth["key"], truth["time_signature"]) == (120, "F major", "4/4")
    assert [c["chord"] for c in truth["chords"]] == ["F", "Dm", "N"] and truth["chords"][-1]["end"] == 2.0
