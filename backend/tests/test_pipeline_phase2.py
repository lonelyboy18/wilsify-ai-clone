"""
Phase 2 of the timeline engine: fast bass (dsp_pipeline), chord_engine, the chord prior in
key_tracker, strum_detector and instrument_mapper. Offline, synthetic audio, no models.
"""

from collections import defaultdict

import numpy as np
import pytest

from instrument_synth import GUITAR_G, SR, piano_chord, place, string, strum
from services.pipeline.chord_engine import (QUALITIES, analyze_harmony, beat_position, decode, persistence_mask,
                                            spell, viterbi)
from services.pipeline.dsp_pipeline import analyze_signal
from services.pipeline.instrument_mapper import (INSTRUMENTS, chord_shape, extract_notes, map_instruments,
                                                 piano_hands, place_on_fretboard)
from services.pipeline.key_tracker import apply_chord_prior, chord_key_evidence, track_keys
from services.pipeline.strum_detector import detect_strums, infer_from_grid


def tone(midi, seconds, harmonics=(1, .6, .4, .25), decay=1.0):
    t = np.arange(int(seconds * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    return sum(a * np.sin(2 * np.pi * f * k * t) for k, a in enumerate(harmonics, 1)) * np.exp(-t * decay)


def pad(notes, seconds):
    return sum(tone(m, seconds, decay=0.6) for m in notes)


def bass_line(seq):
    return np.concatenate([tone(m, d, harmonics=(1, .8, .6, .4, .3), decay=2.0) for m, d in seq])


def mix(*parts):
    n = min(p.size for p in parts)
    y = sum(p[:n] / np.abs(p).max() * w for p, w in zip(parts, (0.3, 0.4, 0.25)))
    return y.astype(np.float32)


def chords_of(y, **kw):
    return decode(analyze_signal(y, SR), **kw).to_dicts()


C, AM, G, F = [60, 64, 67], [57, 60, 64], [55, 59, 62], [53, 57, 60]


# ── fast bass and the chord engine ───────────────────────────────────────

@pytest.mark.parametrize("seconds", [0.15, 0.1])
def test_fast_bass_follows_quick_walks(seconds):
    seq = [36, 35, 33, 31, 29, 28, 31, 36] * 2
    b = bass_line([(m, seconds) for m in seq])
    y = mix(pad(C, b.size / SR), b)
    f = analyze_signal(y, SR)
    truth = np.repeat(seq, int(seconds * SR))
    idx = np.minimum((f.times * SR).astype(int), truth.size - 1)
    assert (f.bass_midi == truth[idx]).mean() > 0.8
    for i, m in enumerate(seq[1:], 1):  # every change is visible within 100 ms
        start = i * seconds
        hit = np.flatnonzero((f.times >= start) & (f.bass_midi == m))
        assert hit.size and f.times[hit[0]] - start < 0.1, (i, m)


def test_adaptive_bass_gate_keeps_a_quiet_passage_bass():
    """A loud verse, then fingerpicking at -30 dB: the quiet bass notes are still found."""
    loud = mix(pad(C, 4.0), bass_line([(48, 1.0)] * 4))
    quiet_mix = mix(pad(AM, 4.0), bass_line([(45, 1.0), (43, 1.0), (41, 1.0), (40, 1.0)]))
    y = np.concatenate([0.8 * loud / np.abs(loud).max(), 10 ** (-30 / 20) * quiet_mix / np.abs(quiet_mix).max()])
    f = analyze_signal(y.astype(np.float32), SR)
    for centre, midi in ((4.5, 45), (5.5, 43), (6.5, 41), (7.5, 40)):
        v = f.bass_midi[(f.times > centre - 0.2) & (f.times < centre + 0.2)]
        assert (v >= 0).mean() > 0.5 and np.bincount(v[v >= 0]).argmax() == midi, centre
    noise = analyze_signal((1e-4 * np.random.default_rng(0).standard_normal(SR * 2)).astype(np.float32), SR)
    assert not np.any(noise.bass_midi >= 0)  # the -48 dBFS floor: near-silence has no roots


def test_no_bass_under_a_bassless_pad():
    f = analyze_signal(mix(pad(C, 2.0)), SR)
    assert (f.bass_midi < 0).mean() > 0.9


@pytest.mark.parametrize("seconds", [0.5, 0.25])
def test_rapid_bass_walk_down_gives_slash_chords(seconds):
    """C -> C/B -> Am -> Am/G: the upper chord changes every two bass notes."""
    harmony = np.concatenate([pad(C, 2 * seconds), pad(AM, 2 * seconds)] * 2)
    b = bass_line([(48, seconds), (47, seconds), (45, seconds), (43, seconds)] * 2)
    spans = chords_of(mix(harmony, b))
    assert [s["symbol"] for s in spans] == ["C", "C/B", "Am", "Am/G"] * 2
    for i, s in enumerate(spans):
        assert abs(s["start"] - i * seconds) < 0.05, s
    assert spans[1]["chord"] == "C:maj/7" and spans[3]["bass"] == "G"


def test_a_short_neighbour_chord_is_kept_but_not_called_passing():
    """C -> F (0.2 s) -> C: a real, diatonic, attacked chord, but a neighbour chord, not one of the
    passing functions (no bass walk, no chromatic approach, not a dominant of what follows)."""
    y = np.concatenate([pad(C, 1.5), pad(F, 0.2), pad(C, 1.3), pad(G, 1.5)])
    spans = chords_of(mix(y))
    assert [s["symbol"] for s in spans] == ["C", "F", "C", "G"]
    assert abs(spans[1]["start"] - 1.5) < 0.05 and abs(spans[1]["end"] - 1.7) < 0.06
    assert not any(s["is_passing"] for s in spans) and spans[1]["type"] == "chord"


def test_fast_melody_over_a_held_chord_does_not_change_it():
    held = pad(G, 4.0)
    melody = np.concatenate([tone(m, 0.06, decay=3) for m in [69, 71, 72, 74, 76, 74, 72, 71] * 8])
    melody = np.pad(melody, (0, held.size - melody.size))  # ends while the chord still sounds
    y = 0.5 * held / np.abs(held).max() + 0.25 * melody / np.abs(melody).max()
    spans = chords_of(y.astype(np.float32))
    assert [s["symbol"] for s in spans] == ["G"]


def test_persistence_mask_damps_short_notes_only_over_a_sustained_chord():
    fr = 86.0
    chroma = np.zeros((12, 60))
    chroma[[7, 11, 2], :] = 1.0  # G B D held
    chroma[9, 20:24] = 1.0  # A for 4 frames (46 ms): melody
    chroma[0, 30:50] = 1.0  # C for 20 frames (232 ms): harmony
    out = persistence_mask(chroma, fr)
    assert out[9, 21] < 0.3 and out[0, 40] == 1.0 and out[7, 21] == 1.0
    lone = np.zeros((12, 60))
    lone[9, 20:24] = 1.0
    assert persistence_mask(lone, fr)[9, 21] == 1.0  # nothing sustained: not masked


def test_viterbi_switches_only_at_gates():
    scores = np.zeros((3, 40))
    scores[0, :20], scores[1, 20:] = 0.9, 0.9
    scores[1, 10:12] = 0.95  # a brief blip with no gate
    gates = np.zeros(40)
    gates[20] = 1.0
    path = viterbi(scores, gates)
    assert set(path[:20]) == {0} and set(path[21:]) == {1}


def test_all_19_qualities_have_a_symbol_and_harte_label():
    assert len(QUALITIES) == 19
    assert {"maj", "min", "7", "maj7", "min7", "6", "min6", "dim", "dim7", "m7b5", "aug", "sus2", "sus4",
            "7sus4", "add9", "9", "11", "13", "5"} == set(QUALITIES)
    assert spell(10, flats=True) == "Bb" and spell(10) == "A#"


def test_beat_position():
    beats = [0.5 * i for i in range(17)]
    downbeats = beats[::4]
    assert beat_position(0.0, beats, downbeats) == "1.1"
    assert beat_position(2.6, beats, downbeats) == "2.2"
    assert beat_position(1.0, [], []) is None


# ── chord prior on the key ───────────────────────────────────────────────

NATURAL_MINOR = {"Am": [45, 57, 60, 64], "F": [41, 53, 57, 60], "C": [48, 55, 60, 64], "G": [43, 55, 59, 62]}


def test_natural_minor_resolves_to_a_minor_from_the_chords():
    """Am F C G ... Am never plays G#: the profiles alone call it C major."""
    names = ["Am", "F", "C", "G"] * 4 + ["Am", "Am"]
    y = np.concatenate([pad(NATURAL_MINOR[c], 2.0) for c in names])
    f = analyze_signal(mix(y), SR)
    profiles_only = track_keys(f).key
    h = analyze_harmony(f)
    assert h.key["key"] == "A Minor"
    if profiles_only == "C Major":  # the profiles can go either way here; the chords settle it
        assert h.key["key_segments"][0]["key_source"] == "chords"
    assert [c["symbol"] for c in h.chords[:4]] == ["Am", "F", "C", "G"]


def test_chord_prior_flips_c_major_to_a_minor_for_an_aeolian_progression():
    from services.pipeline.key_tracker import KeyTrackResult
    result = KeyTrackResult("C Major", "C Major", 0.8, [{"start": 0.0, "end": 18.0, "key": "C Major", "confidence": 0.8}],
                            [], 0.6)
    names = [("A", "min"), ("F", "maj"), ("C", "maj"), ("G", "maj")] * 2 + [("A", "min")]
    chords = [{"start": i * 2.0, "end": i * 2.0 + 2, "root": r, "quality": q, "bass": None, "type": "chord"}
              for i, (r, q) in enumerate(names)]
    out = apply_chord_prior(result, chords)
    assert out.key == "A Minor" and out.key_segments[0]["key_source"] == "chords"


def test_a_major_song_stays_major():
    y = np.concatenate([pad(NATURAL_MINOR[c], 2.0) for c in ["C", "F", "G", "C"] * 4])
    assert analyze_harmony(analyze_signal(mix(y), SR)).key["key"] == "C Major"


def test_chord_evidence_uses_phrase_ends_and_cadences():
    def span(i, root, quality):
        return {"start": i * 2.0, "end": i * 2.0 + 2.0, "root": root, "quality": quality, "bass": None, "type": "chord"}
    minor = [span(i, *c) for i, c in enumerate([("A", "min"), ("F", "maj"), ("G", "maj"), ("A", "min")])]
    assert chord_key_evidence(minor, 9, "minor") > chord_key_evidence(minor, 0, "major")
    major = [span(i, *c) for i, c in enumerate([("C", "maj"), ("A", "min"), ("G", "maj"), ("C", "maj")])]
    assert chord_key_evidence(major, 0, "major") > chord_key_evidence(major, 9, "minor")


def test_chord_prior_only_switches_to_the_relative_key():
    from services.pipeline.key_tracker import KeyTrackResult
    result = KeyTrackResult("C Major", "C Major", 0.8, [{"start": 0.0, "end": 8.0, "key": "C Major", "confidence": 0.8}], [], 0.6)
    chords = [{"start": i * 2.0, "end": i * 2.0 + 2, "root": r, "quality": q, "bass": None, "type": "chord"}
              for i, (r, q) in enumerate([("E", "min"), ("B", "min"), ("E", "min"), ("E", "min")])]
    # E minor chords: E minor is not C major's relative, so the key is left alone.
    assert apply_chord_prior(result, chords).key == "C Major"


# ── strums ───────────────────────────────────────────────────────────────

def test_repeated_strums_on_a_held_chord_are_all_found():
    times = [0.2 + 0.5 * i for i in range(8)]
    pattern = ["down", "down", "up", "down", "up", "up", "down", "up"]
    y = place([(t, strum(GUITAR_G, direction=d, level=1.0 if d == "down" else 0.6)) for t, d in zip(times, pattern)], 4.8)
    events = detect_strums(y, SR, instrument="guitar").events
    assert len(events) == 8
    for e, t in zip(events, times):
        assert abs(e.time - t) < 0.03
        assert e.articulation in ("down_heavy", "up_light") and e.notes >= 3
    loud = [e.strength for e, d in zip(events, pattern) if d == "down"]
    soft = [e.strength for e, d in zip(events, pattern) if d == "up"]
    assert np.mean(loud) > np.mean(soft)


def test_eighth_note_strumming_gets_down_up_from_the_beat_grid():
    beats = [0.2 + 0.5 * i for i in range(10)]
    y = place([(0.2 + 0.25 * i, strum(GUITAR_G, direction="down" if i % 2 == 0 else "up",
                                      level=1.0 if i % 2 == 0 else 0.6)) for i in range(16)], 4.9)
    events = detect_strums(y, SR, instrument="guitar", beats=beats).events
    assert len(events) == 16
    assert [e.direction for e in events] == ["down", "up"] * 8
    assert [e.articulation for e in events] == ["down_heavy", "up_light"] * 8
    assert {e.direction_source for e in events} <= {"audio", "beat_grid"}


def test_single_plucks_and_piano_chords():
    plucks = place([(0.2 + 0.3 * i, string(m, 0.5)) for i, m in enumerate([43, 50, 55, 59, 55, 50])], 2.2)
    events = detect_strums(plucks, SR, instrument="guitar").events
    assert len(events) == 6 and all(e.articulation == "arpeggio_pluck" and e.direction is None for e in events)
    keys = place([(0.2 + 0.5 * i, piano_chord([55, 59, 62, 67])) for i in range(4)], 2.4)
    events = detect_strums(keys, SR).events
    assert len(events) == 4 and all(e.articulation == "key_strike" for e in events)


def test_a_full_mix_with_drums_does_not_crash_and_finds_the_beat():
    from audio_synth import music
    events = detect_strums(music(6.0, sr=SR), SR).events  # pads + kick/snare/hat at 120 BPM
    assert len(events) >= 8
    assert all(0.0 <= e.strength <= 1.0 and e.articulation in ("down_heavy", "up_light", "arpeggio_pluck",
                                                                "key_strike") for e in events)


def test_grid_inference_feels():
    beats = [0.0, 0.5, 1.0, 1.5, 2.0]
    assert infer_from_grid([0.0, 0.25, 0.5, 0.75], beats) == ["down", "up", "down", "up"]  # 8ths
    sixteenths = [0.0, 0.125, 0.25, 0.375, 0.5]
    assert infer_from_grid(sixteenths, beats) == ["down", "up", "down", "up", "down"]
    assert infer_from_grid([0.1], beats) == [None]


# ── instruments ──────────────────────────────────────────────────────────

HB_BEAT = 0.5
# Happy Birthday in G (3/4): (midi, start beat, beats)
HB_MELODY = [(62, 0, .75), (62, .75, .25), (64, 1, 1), (62, 2, 1), (67, 3, 1), (66, 4, 2),
             (62, 6, .75), (62, 6.75, .25), (64, 7, 1), (62, 8, 1), (69, 9, 1), (67, 10, 2),
             (62, 12, .75), (62, 12.75, .25), (74, 13, 1), (71, 14, 1), (67, 15, 1), (66, 16, 1), (64, 17, 1),
             (72, 18, .75), (72, 18.75, .25), (71, 19, 1), (67, 20, 1), (69, 21, 1), (67, 22, 2)]
HB_CHORDS = [("G", 0, 4), ("D", 4, 10), ("G", 10, 13), ("C", 13, 16), ("G", 16, 19), ("D", 19, 21), ("G", 21, 24)]
STRUMMED = {"G": [43, 47, 50, 55, 59, 67], "D": [50, 57, 62, 66], "C": [48, 52, 55, 60, 64]}


def happy_birthday():
    spans = [{"start": a * HB_BEAT, "end": b * HB_BEAT, "root": c, "quality": "maj", "bass": None, "type": "chord"}
             for c, a, b in HB_CHORDS]
    notes = [{"start": s * HB_BEAT, "end": (s + d) * HB_BEAT, "midi": m, "role": "melody"} for m, s, d in HB_MELODY]
    for c, a, b in HB_CHORDS:
        notes += [{"start": a * HB_BEAT, "end": b * HB_BEAT, "midi": m} for m in STRUMMED[c]]
    return notes, spans


def by_time(placed):
    out = defaultdict(list)
    for n in placed:
        out[n["start"]].append(n)
    return out


def test_happy_birthday_tab_chords_and_melody_never_share_a_string():
    notes, spans = happy_birthday()
    p = place_on_fretboard(notes, "guitar", chords=spans)
    tuning = INSTRUMENTS["guitar"]["open"]
    for t, group in by_time(p.notes).items():
        strings = [n["string"] for n in group]
        assert len(strings) == len(set(strings)), (t, group)  # the collision rule
        for n in group:
            assert tuning[n["string"] - 1] + n["fret"] == n["midi"]
        for a in group:  # no crossing: a higher note never sits on a thicker string
            for b in group:
                if a["midi"] > b["midi"]:
                    assert a["string"] < b["string"], (t, a, b)
    melody_placed = [n for n in p.notes if n["role"] == "melody"]
    assert len(melody_placed) == len(HB_MELODY)  # no melody note was dropped
    assert all(d["midi"] not in (43, 48, 50) for d in p.dropped)  # nor a chord's bass note
    for group in by_time(p.notes).values():  # every moment is playable: fretted notes within 5 frets
        fretted = [n["fret"] for n in group if n["fret"] > 0]
        assert not fretted or max(fretted) - min(fretted) <= 5
    # Open position for the first phrases; the tune's top note D5 only exists at the 10th fret
    # of the high e string (or higher on another string), so the hand moves up around it.
    assert all(n["fret"] <= 5 for n in p.notes if n["start"] < 3.0)
    assert {(n["string"], n["fret"]) for n in p.notes if n["midi"] == 74} == {(1, 10)}
    assert sum(n["fret"] == 0 for n in p.notes) >= 10  # open strings are used
    # The first G is the open G shape (with the melody's D4 on the B string).
    g = {(n["string"], n["fret"]) for n in by_time(p.notes)[0.0] if n["role"] != "melody"}
    assert {(4, 0), (5, 2), (6, 3)} <= g
    # The D chord is the open D shape (D string open, then 2-3-2 on G-B-e).
    d = {(n["string"], n["fret"]) for n in by_time(p.notes)[4 * HB_BEAT] if n["role"] != "melody"}
    assert {(4, 0), (3, 2), (2, 3)} <= d
    # Hand never jumps more than 4 frets within 150 ms.
    starts = sorted(by_time(p.notes))
    for a, b in zip(starts, starts[1:]):
        fa = [n["fret"] for n in by_time(p.notes)[a] if n["fret"] > 0]
        fb = [n["fret"] for n in by_time(p.notes)[b] if n["fret"] > 0]
        if fa and fb and b - a < 0.15:
            assert abs(np.mean(fa) - np.mean(fb)) <= 4


def test_seven_notes_on_six_strings_drop_a_doubling_not_the_melody():
    notes = [{"start": 0.0, "end": 1.0, "midi": m} for m in STRUMMED["G"]] + \
            [{"start": 0.0, "end": 1.0, "midi": 69, "role": "melody"}]  # G chord + A4 melody
    p = place_on_fretboard(notes, "guitar", chords=[{"start": 0, "end": 1, "root": "G", "quality": "maj",
                                                      "bass": None, "type": "chord"}])
    assert len(p.notes) <= 6 and len(p.notes) + len(p.dropped) == 7
    assert all(d["midi"] % 12 in {7, 11} for d in p.dropped)  # doubled Gs or Bs, never the melody or the bass
    assert {n["midi"] for n in p.notes} >= {69, 43}


def test_chord_shapes():
    def c(root, quality="maj"):
        return {"root": root, "quality": quality, "bass": None}
    assert chord_shape("guitar", c("G")) == [3, 0, 0, 0, 2, 3]
    assert chord_shape("guitar", c("F#", "min")) == [2, 2, 2, 4, 4, 2]  # E-shape barre at fret 2
    assert chord_shape("guitar", c("C", "min")) == [3, 4, 5, 5, 3, -1]  # A-shape barre at fret 3
    assert chord_shape("ukulele", c("C")) == [3, 0, 0, 0]
    assert chord_shape("guitar", c("C", "dim")) is None


def test_bass_ukulele_and_piano_parts():
    notes, spans = happy_birthday()
    m = map_instruments(notes, chords=spans)
    bass = m["bass"]
    assert [n["note"] for n in bass] == ["G1", "D2", "G1", "C2", "G1", "D2", "G1"]
    assert all(n["role"] == "root" for n in bass)
    assert bass[0]["string"] == 4 and bass[0]["fret"] == 3 and bass[0]["string_name"] == "E"
    uke = m["ukulele"]
    assert all(60 <= n["midi"] <= 84 for n in uke)
    for group in by_time(uke).values():
        assert len({n["string"] for n in group}) == len(group)
    first = {(n["string"], n["fret"]) for n in by_time(uke)[0.0]}
    assert {(1, 2), (2, 3), (3, 2)} <= first  # the ukulele G shape (0 2 3 2 from string 4)
    hands = piano_hands([{"start": 0.0, "end": 1.0, "midi": m} for m in [43, 47, 50, 55, 59, 62, 67]])
    left = [n["note"] for n in hands if n["hand"] == "left"]
    right = [n["note"] for n in hands if n["hand"] == "right"]
    assert left[0] == "G2" and "G4" in right and len(left) <= 5 and len(right) <= 5


def test_notes_are_extracted_from_audio_chord_plus_melody():
    y = place([(0.1, piano_chord([55, 59, 62], 1.5)), (0.1, 0.5 * string(71, 0.4)),
               (0.6, 0.5 * string(72, 0.4)), (1.1, 0.5 * string(74, 0.4))], 1.8)
    notes = extract_notes(analyze_signal(y, SR))
    names = [n["note"] for n in notes]
    assert {"G3", "B3", "D4", "B4", "C5", "D5"} <= set(names)
    assert names.count("D4") == 1  # a held note is one note, not several
    c5 = next(n for n in notes if n["note"] == "C5")
    assert abs(c5["start"] - 0.6) < 0.05


def test_strum_times_split_a_ringing_note_into_re_attacks():
    y = place([(0.1 + 0.5 * i, piano_chord([55, 59, 62], 0.6)) for i in range(3)], 1.8)
    f = analyze_signal(y, SR)
    strums = [e.time for e in detect_strums(y, SR).events]
    g3 = [n for n in extract_notes(f, strum_times=strums) if n["note"] == "G3"]
    assert len(g3) == 3
