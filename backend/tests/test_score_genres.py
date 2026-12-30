"""evaluation/score_genres.py: what the genre table counts."""
import pytest

pytest.importorskip("mir_eval")
from evaluation import score_genres as G  # noqa: E402


def song(name, genre, font, chords, labels=((0.0, 4.0, "C:maj7"), (4.0, 8.0, "G:7"))):
    found = {"chords": chords, "limit": .5, "stretch": 1.0}
    return {"song": name, "genre": genre, "font": font, "labels": list(labels), "found": {"v2": found, "wavo": found}}


def test_shown_and_question_marks_add_up_and_only_shown_names_count_as_shown_right():
    row = song("a", "pop", "x.sf2", [{"start": 0, "end": 4, "chord": "C", "confidence": .8}, {"start": 4, "end": 6, "chord": "Dm", "confidence": .3}])
    cells = [c.strip() for c in G.line("pop", [row], "v2").strip("|").split("|")]
    assert cells[2:6] == ["50.0", "50.0", "0.0", "0.0"]  # C for Cmaj7: root and major right, the seventh missed
    assert cells[7:] == ["50%", "25%", "100"]  # a quarter of the song has no chord at all


def test_a_question_mark_is_scored_by_the_hidden_chord_or_as_wrong_for_both_engines():
    row = song("a", "pop", "x", [{"start": 0, "end": 4, "chord": "Cmaj7", "confidence": .8}, {"start": 4, "end": 8, "chord": "G7", "confidence": .3}])
    for e in ("v2", "wavo"):
        assert G.line("pop", [row], e).split("|")[3:7] == [" 100.0 "] * 4  # the G7 is hidden behind "?" and still counts
        assert f"| pop | {e} | 50.0 | 50.0 | 50.0 | 50.0 | 50% |" in G.strict([row])


def test_full_can_beat_7ths_because_7ths_leaves_out_sus_and_dim():
    found = {"chords": [{"start": 0, "end": 4, "chord": "C", "confidence": .8}, {"start": 4, "end": 8, "chord": "Gsus4", "confidence": .8}], "limit": .5, "stretch": 1.0}
    p = G.X.percent([G.R.marks(found, [(0.0, 4.0, "C:maj7"), (4.0, 8.0, "G:sus4")])])
    assert p["sevenths"] == (0.0, 4.0) and p["full"] == (50.0, 8.0)


def test_every_table_says_that_the_songs_are_made():
    rows = [song(f"{g}{f}", g, f, [{"start": 0, "end": 8, "chord": "Cmaj7", "confidence": .8}], [(0.0, 1.0 * i + 1, f"C:{k}") for i, k in enumerate(["maj", "min", "7", "maj7", "min7", "sus2", "sus4", "maj(9)", "dim"])])
            for g in ("pop", "jazz") for f in ("a", "b")]
    text = G.report(rows)
    assert text.count("made songs, not real songs") == 4
    assert all(f"| {g} | {e} |" in text for g in ("pop", "jazz") for e in ("v2", "wavo")) and "maj7 100% (16 s)" in text


def test_only_locked_songs_are_scored(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.setattr("sys.argv", ["x", "--music", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="not the locked file"):
        G.main()
