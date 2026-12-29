"""services/midi_export.py: the notes that are really in the downloaded MIDI file."""

import logging
import os
import sys
from io import BytesIO

import pytest
from mido import MidiFile, tempo2bpm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.analysis_engine import CHORD_QUALITIES  # noqa: E402
from services.midi_export import BEATS_PER_CHORD, TICKS_PER_BEAT, build_midi_bytes  # noqa: E402
from services.pipeline.chord_engine import QUALITIES  # noqa: E402
from services.pipeline.chords.harte import SUFFIXES  # noqa: E402
from services.wavo.decode import QUALITY_SUFFIX  # noqa: E402

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BAR = TICKS_PER_BEAT * BEATS_PER_CHORD


def every_bar(chords):
    """One 4-beat bar each at 120 BPM."""
    return [{"chord": c, "start": i * 2.0, "end": (i + 1) * 2.0} for i, c in enumerate(chords)]


def read(chords, bpm=120, timeline=None, seconds=None):
    """[(start tick, end tick, [midi notes low to high])] and the file's length in ticks."""
    return parse(build_midi_bytes(chords, bpm, every_bar(chords) if timeline is None else timeline, seconds))


def parse(data):
    midi = MidiFile(file=BytesIO(data))
    now, on, out = 0, {}, {}
    for m in midi.tracks[0]:
        now += m.time
        if m.type == "note_on" and m.velocity:
            assert m.note not in on, "a note started twice"
            on[m.note] = now
        elif m.type == "note_off":
            out.setdefault((on.pop(m.note), now), []).append(m.note)
    assert not on, "a note never ends"
    return [(s, e, sorted(n)) for (s, e), n in sorted(out.items())], now


def notes_of(chord):
    played, _ = read([chord])
    assert len(played) == 1
    return played[0][2]


@pytest.mark.parametrize("chord, tones, lowest", [
    ("G/B", "G B D", "B"), ("A/C#", "A C# E", "C#"), ("C/Bb", "C E G A#", "A#"), ("Eb/Bb", "D# G A#", "A#"),
    ("F#m7b5", "F# A C E", "F#"), ("Bdim7", "B D F G#", "B"), ("Am7/G", "A C E G", "G"), ("C/C", "C E G", "C"),
    ("Cb", "B D# F#", "B"), ("B♭", "A# D F", "A#"), ("Dm", "D F A", "D"),
])
def test_chord_tones_and_lowest_note(chord, tones, lowest):
    notes = notes_of(chord)
    assert {NAMES[n % 12] for n in notes} == set(tones.split())
    assert NAMES[notes[0] % 12] == lowest


def test_plain_chords_sound_as_before():
    assert [notes_of(c) for c in ("C", "Am", "G7", "Bb")] == [[48, 52, 55], [57, 60, 64], [55, 59, 62, 65], [58, 62, 65]]


# Every chord type an engine can name, with the engine's own notes for it.
@pytest.mark.parametrize("suffix, offsets", [*CHORD_QUALITIES.items(), *((q[1], q[0]) for q in QUALITIES.values())])
def test_every_chord_type_the_engines_detect_has_their_notes(suffix, offsets):
    for root in range(12):
        assert {n % 12 for n in notes_of(NAMES[root] + suffix)} == {(root + o) % 12 for o in offsets}


@pytest.mark.parametrize("suffix", sorted({*QUALITY_SUFFIX, *SUFFIXES.values()}))
def test_every_other_chord_name_is_known(suffix, caplog):
    assert notes_of("D" + suffix)[0] % 12 == 2
    assert not caplog.records


@pytest.mark.parametrize("suffix, tones", [
    ("sus2", "C D G"), ("sus4", "C F G"), ("add9", "C D E G"), ("aug", "C E G#"), ("6", "C E G A"), ("m6", "C D# G A"),
    ("maj7", "C E G B"), ("m7", "C D# G A#"), ("7", "C E G A#"), ("dim", "C D# F#"), ("9", "C D E G A#"), ("7sus4", "C F G A#"),
    ("mMaj7", "C D# G B"), ("7b9", "C C# E G A#"), ("7#5", "C E G# A#"),
])
def test_chord_types_by_hand(suffix, tones):
    assert {NAMES[n % 12] for n in notes_of("C" + suffix)} == set(tones.split())


@pytest.mark.parametrize("typed, same", [("Cmin", "Cm"), ("CM7", "Cmaj7"), ("C+", "Caug"), ("C\u00b07", "Cdim7"), ("Csus", "Csus4")])
def test_other_spellings_a_user_may_type(typed, same):
    assert notes_of(typed) == notes_of(same)


@pytest.mark.parametrize("silent", ["N.C.", "N", "NC"])
def test_no_chord_is_silent_and_keeps_its_time(silent, caplog):
    played, length = read(["G", silent, "D", silent])
    assert [(s, e) for s, e, _ in played] == [(0, BAR), (2 * BAR, 3 * BAR)]
    assert played[1][2][0] % 12 == 2
    assert length == 4 * BAR
    assert not caplog.records  # it was read, there is just nothing to play


@pytest.mark.parametrize("bad", ["", "H7", "Cweird", "G/X", "\nfake log line"])
def test_an_unreadable_name_is_logged_and_silent_never_c_major(bad, caplog):
    with caplog.at_level(logging.WARNING):
        played, length = read(["G", bad, "D"])
    assert [(s, e, n[0] % 12) for s, e, n in played] == [(0, BAR, 7), (2 * BAR, 3 * BAR, 2)]
    assert length == 3 * BAR
    assert [r.levelname for r in caplog.records] == ["WARNING"] and repr(bad) in caplog.text


def test_no_chords_at_all_is_an_empty_file_not_c_major():
    assert read([]) == ([], 0)


def test_times_lengths_and_tempo_are_as_before():
    played, _ = read(["C", "G/B", "Am", "F"])
    assert [(s, e) for s, e, _ in played] == [(i * BAR, (i + 1) * BAR) for i in range(4)]


# ── real times ─────────────────────────────────────────────────────────────

def timed(timeline, bpm=120, seconds=None):
    """[(start, end in seconds, notes)] as any player hears it, and the file's length in seconds."""
    data = build_midi_bytes([c["chord"] for c in timeline], bpm, timeline, seconds)
    midi = MidiFile(file=BytesIO(data))
    tempo = next(m.tempo for m in midi.tracks[0] if m.type == "set_tempo")
    sec = lambda t: t * tempo / 1e6 / midi.ticks_per_beat  # noqa: E731
    played, length = parse(data)
    return [(sec(s), sec(e), n) for s, e, n in played], sec(length)


def seg(chord, start, end):
    return {"chord": chord, "start": start, "end": end}


@pytest.mark.parametrize("bpm", [61.7, 122.1, 187.3, 300, 20, 400])
def test_a_long_song_does_not_drift(bpm):
    names, t, line = ["C", "G/B", "Am7", "Fmaj7", "D7"], 0.317, []
    for i in range(3000):  # about 50 minutes, chords from 0.2 to 1.8 seconds
        end = round(t + 0.2 + (i * 37 % 17) / 10, 3)
        line.append(seg(names[i % 5], t, end))
        t = end
    played, _ = timed(line, bpm)
    assert len(played) == len(line)
    assert max(max(abs(s - c["start"]), abs(e - c["end"])) for (s, e, _), c in zip(played, line)) < 0.02


def test_the_tempo_is_the_songs_own():
    midi = MidiFile(file=BytesIO(build_midi_bytes(["C"], 122.1, [seg("C", 0, 1)])))
    assert tempo2bpm(next(m.tempo for m in midi.tracks[0] if m.type == "set_tempo")) == pytest.approx(122.1, abs=0.01)


def test_gaps_and_no_chord_are_silent_for_their_real_length():
    played, length = timed([seg("G", 1.5, 2.0), seg("N.C.", 2.0, 5.25), seg("D", 5.25, 6.0), seg("A", 7.0, 8.0), seg("N.C.", 8.0, 9.5)])
    assert [(round(s, 2), round(e, 2)) for s, e, _ in played] == [(1.5, 2.0), (5.25, 6.0), (7.0, 8.0)]
    assert length == pytest.approx(9.5, abs=0.02)


def test_the_file_is_as_long_as_the_song():
    assert timed([seg("G", 0, 94.854)], 122.1, 97.25)[1] == pytest.approx(97.25, abs=0.02)


def test_quick_chords_are_kept_and_repeated_notes_do_not_overlap():
    line = [seg("C", 0, 0.5), seg("Am", 0.5, 0.56), seg("C", 0.56, 0.6), seg("C", 0.6, 1.0), seg("Cmaj7", 1.0, 1.001), seg("C", 1.001, 2.0)]
    played, _ = timed(line)  # `parse` fails when a note starts while it is still sounding
    assert len(played) == 6
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(played, played[1:]))


def test_a_tiny_overlap_from_rounding_is_closed():
    played, _ = timed([seg("C", 0, 1.01), seg("C", 1.0, 2.0)])
    assert played[0][1] == pytest.approx(played[1][0]) and abs(played[0][1] - 1.01) < 0.02


def test_the_timeline_is_what_is_played(caplog):
    """The progression can lack N.C. spans (pipeline songs): the timed list has them all."""
    played, _ = read(["C", "G"], timeline=[seg("C", 0, 2), seg("N.C.", 2, 4), seg("G", 4, 6)])
    assert [n[0] % 12 for *_, n in played] == [0, 7] and played[1][0] == 2 * BAR
    assert not caplog.records


@pytest.mark.parametrize("bad", [
    None, [], "x", [1], [{"chord": "C"}], [seg("C", 2, 1)], [seg("C", 1, 1)], [seg("C", -1, 1)], [seg("C", 0, float("nan"))],
    [seg("C", 0, float("inf"))], [seg("C", "0", 1)], [seg("C", True, 2)], [seg(5, 0, 1)], [seg("C", 0, 2), seg("G", 1, 3)],
    [seg("C", 4, 5), seg("G", 0, 1)], [seg("C", 0, 1e9)],
])
def test_missing_or_invalid_times_use_four_beats_and_are_logged(bad, caplog):
    with caplog.at_level(logging.WARNING):
        played, _ = parse(build_midi_bytes(["C", "G"], 120, bad))
    assert [(s, e, n[0] % 12) for s, e, n in played] == [(0, BAR, 0), (BAR, 2 * BAR, 7)]
    assert "4 beats" in caplog.text


def test_times_past_the_end_of_the_song_are_invalid(caplog):
    with caplog.at_level(logging.WARNING):
        played, _ = parse(build_midi_bytes(["C"], 120, [seg("C", 0, 300)], 97.25))
    assert played[0][:2] == (0, BAR) and "4 beats" in caplog.text


def test_api_uses_the_times_the_page_sends():
    from fastapi.testclient import TestClient

    import main

    line = [seg("C", 0.5, 1.25), seg("G/B", 1.25, 9.0)]
    with TestClient(main.app) as client:
        r = client.post("/api/export/midi", json={"chordProgression": ["C", "G/B"], "bpm": 120, "chordTimeline": line, "durationSeconds": 10})
        broken = client.post("/api/export/midi", json={"chordProgression": ["C", "G/B"], "bpm": 120, "chordTimeline": [{"chord": "C"}], "durationSeconds": "x"})
        huge = client.post("/api/export/midi", json={"chordProgression": ["C"], "bpm": 120, "chordTimeline": [seg("C", 0, 1)] * 5000})
    played, length = parse(r.content)
    assert [(s, e) for s, e, _ in played] == [(480, 1200), (1200, 8640)] and length == 9600
    assert broken.status_code == 200 and parse(broken.content)[0][1][0] == BAR
    assert huge.status_code == 422
