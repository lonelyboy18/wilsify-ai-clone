"""benchmark_evaluator on hand-made GuitarSet-style JAMS and .lab files (no dataset needed)."""
import json

import pytest

import benchmark_evaluator as be


def jams(tmp_path):
    beats = [{"time": 0.5 * i, "duration": 0, "value": {"position": i % 4 + 1, "measure": i // 4, "num_beats": 4,
                                                        "beat_units": 4}, "confidence": None} for i in range(16)]
    doc = {"annotations": [
        {"namespace": "beat_position", "data": beats},
        {"namespace": "tempo", "data": [{"time": 0, "duration": 8, "value": 120.0}]},
        {"namespace": "key_mode", "data": [{"time": 0, "duration": 8, "value": "A:minor"}]},
        {"namespace": "chord", "annotation_metadata": {"data_source": "lead sheet"},
         "data": [{"time": 0, "duration": 8, "value": "A:min"}]},
        {"namespace": "chord", "annotation_metadata": {"data_source": "performed (inferred from notes)"},
         "data": [{"time": 0, "duration": 2, "value": "A:min"}, {"time": 2, "duration": 0.25, "value": "G:maj/3"},
                  {"time": 2.25, "duration": 1.75, "value": "C:maj7"}, {"time": 4, "duration": 4, "value": "N"}]},
        *[{"namespace": "note_midi", "annotation_metadata": {"data_source": str(s)},
           "data": [{"time": 0.5 * s, "duration": 0.4, "value": float(be.OPEN_STRINGS[s] + 2)}]} for s in range(6)],
    ]}
    path = tmp_path / "00_test_comp.jams"
    path.write_text(json.dumps(doc))
    return path


@pytest.mark.parametrize("harte,symbol", [("A:min7", "Am7"), ("G:maj/3", "G/B"), ("C", "C"), ("N", "N"),
                                          ("Bb:hdim7", "A#m7b5"), ("D:sus4(b7)", "Dsus4"), ("E:7/b7", "E7/D"),
                                          ("F#:min/A", "F#m/A")])
def test_harte_labels_become_app_symbols(harte, symbol):
    assert be.harte_to_symbol(harte) == symbol


def test_guitarset_jams_parse(tmp_path):
    t = be.load_guitarset_jams(jams(tmp_path))
    assert t["bpm"] == 120.0 and t["key"] == "A Minor" and t["time_signature"] == "4/4"
    assert t["downbeats"] == [0.0, 2.0, 4.0, 6.0] and len(t["beats"]) == 16
    assert [c["chord"] for c in t["chords"]] == ["Am", "G/B", "Cmaj7", "N"]  # the performed annotation
    assert t["notes"][0] == {"start": 0.0, "midi": 42, "string": 0, "fret": 2}


def test_lab_files_parse(tmp_path):
    p = tmp_path / "x.lab"
    p.write_text("0.0 1.5 C:maj\n1.5 3.0 A:min7\n3.0 4.0 N\n")
    assert be.load_lab(p) == [{"start": 0.0, "end": 1.5, "chord": "C"}, {"start": 1.5, "end": 3.0, "chord": "Am7"},
                              {"start": 3.0, "end": 4.0, "chord": "N"}]


def test_a_perfect_prediction_scores_perfectly(tmp_path):
    t = be.load_guitarset_jams(jams(tmp_path))
    pred = {"bpm": 120.0, "time_signature": "4/4", "beats": t["beats"], "downbeats": t["downbeats"],
            "key": "A Minor", "chords": [{**c, "is_passing": c["chord"] == "G/B"} for c in t["chords"]],
            "notes": [{**n} for n in t["notes"]]}
    s = be.score(pred, t)
    assert s["L1"] == {"bpm_error": 0.0, "meter_accuracy": 1.0, "beat_f_measure": 1.0, "downbeat_f_measure": 1.0}
    assert s["L2"]["concert_key"] == 1.0 and s["L2"]["capo_exact_match"] is None
    assert s["L3"] == {"root": 1.0, "maj_min": 1.0, "full_chord_CSR": 1.0, "passing_chord_precision": 1.0,
                       "false_chord_insertion_rate": 0.0}
    assert s["L4"] == {"note_onset_f1": 1.0, "string_fret_exact_match": 1.0}


def test_typical_mistakes_are_scored(tmp_path):
    t = be.load_guitarset_jams(jams(tmp_path))
    t["capo"] = 2
    pred = {"bpm": 60.0, "time_signature": "3/4", "beats": t["beats"][::2], "downbeats": [0.03, 2.08],
            "key": "C Major", "capo": 2,
            "chords": [{"start": 0, "end": 1.0, "chord": "Am", "is_passing": False},
                       {"start": 1.0, "end": 1.2, "chord": "E", "is_passing": True},  # inserted, wrong
                       {"start": 1.2, "end": 2.0, "chord": "Am", "is_passing": False},
                       {"start": 2.0, "end": 4.0, "chord": "C", "is_passing": False},  # Cmaj7 -> C (root, maj ok)
                       {"start": 4.0, "end": 8.0, "chord": "N", "is_passing": False}],
            "notes": [{"start": 0.01, "midi": 42, "string": 1, "fret": -3},  # right note, wrong place
                      {"start": 0.52, "midi": 47, "string": 1, "fret": 2}]}
    s = be.score(pred, t)
    assert s["L1"]["bpm_error"] == 60.0 and s["L1"]["meter_accuracy"] == 0.0
    assert s["L1"]["beat_f_measure"] == pytest.approx(2 * 0.5 / 1.5)
    assert s["L1"]["downbeat_f_measure"] == pytest.approx(2 * (1 / 2) * (1 / 4) / (1 / 2 + 1 / 4))  # 0.03 ok, 2.08 not
    assert s["L2"] == {"concert_key": 0.0, "relative_key": 1.0, "capo_exact_match": 1.0}
    assert s["L3"]["root"] == pytest.approx(7.55 / 8) and s["L3"]["passing_chord_precision"] == 0.0
    assert s["L3"]["maj_min"] == pytest.approx(7.55 / 8) and s["L3"]["full_chord_CSR"] < s["L3"]["root"]
    assert s["L3"]["false_chord_insertion_rate"] == pytest.approx(2 / 4)  # 1.0 and 1.2 match no reference change
    assert s["L4"]["note_onset_f1"] == pytest.approx(2 * 1 * (2 / 6) / (1 + 2 / 6))
    assert s["L4"]["string_fret_exact_match"] == 0.5


def test_aggregate_skips_unscorable_metrics():
    clips = [{"scores": {"L1": {"bpm_error": 1.0}, "L2": {"capo_exact_match": None}, "L3": {}, "L4": {}}},
             {"scores": {"L1": {"bpm_error": 3.0}, "L2": {"capo_exact_match": 1.0}, "L3": {}, "L4": {}}}]
    agg = be.aggregate(clips)
    assert agg["L1"]["bpm_error"] == {"mean": 2.0, "n": 2} and agg["L2"]["capo_exact_match"] == {"mean": 1.0, "n": 1}
