"""
MIDI export — turns a detected chord progression + tempo into a real,
downloadable Standard MIDI File (.mid), so a song's detected chords can be
opened in any DAW or MIDI player.

This is a genuine MIDI file (correct tempo meta-message, correct note
on/off events, correct ticks-per-beat), not a renamed audio file or a
placeholder. Each chord is held from its detected start to its detected
end, which is an honest, simple mapping — real chord-voicing/rhythm
reconstruction is a much
harder problem than this MVP's chord *detection* step, so this keeps the
scope to "here are the chords, playable back", not "here is the original
performance".
"""

from __future__ import annotations

import logging
import math
from io import BytesIO
from typing import Optional

from mido import Message, MidiFile, MidiTrack, MetaMessage, bpm2tempo

from services.chord_symbol import parse_chord_symbol

logger = logging.getLogger(__name__)

# Root MIDI note numbers for octave 3 (C3 = 48), so chords sit in a
# comfortable, non-muddy register.
ROOT_MIDI_BASE = 48

NO_CHORD = {"N.C.", "N.C", "NC", "N"}

# Semitones above the root for each chord type: everything the engines can
# name, plus the common ones a user may type as a correction.
CHORD_OFFSETS = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "5": [0, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "add9": [0, 4, 7, 14],
    "madd9": [0, 3, 7, 14],
    "6": [0, 4, 7, 9],
    "m6": [0, 3, 7, 9],
    "7": [0, 4, 7, 10],
    "m7": [0, 3, 7, 10],
    "maj7": [0, 4, 7, 11],
    "mMaj7": [0, 3, 7, 11],
    "dim7": [0, 3, 6, 9],
    "m7b5": [0, 3, 6, 10],
    "7sus4": [0, 5, 7, 10],
    "7sus2": [0, 2, 7, 10],
    "7b5": [0, 4, 6, 10],
    "7#5": [0, 4, 8, 10],
    "7b9": [0, 4, 7, 10, 13],
    "7#9": [0, 4, 7, 10, 15],
    "7#11": [0, 4, 7, 10, 18],
    "9": [0, 4, 7, 10, 14],
    "m9": [0, 3, 7, 10, 14],
    "maj9": [0, 4, 7, 11, 14],
    "11": [0, 7, 10, 14, 17],  # no 3rd, as the pipeline engine hears it
    "m11": [0, 3, 7, 10, 14, 17],
    "13": [0, 4, 7, 10, 21],  # no 9th, same reason
    "m13": [0, 3, 7, 10, 14, 21],
    "maj13": [0, 4, 7, 11, 14, 21],
}

# Other ways to write the same types; the engines never do, but a user's correction may.
ALIASES = {
    "maj": "", "M": "", "min": "m", "-": "m", "M7": "maj7", "min7": "m7", "-7": "m7", "+": "aug",
    "\u00b0": "dim", "\u00b07": "dim7", "\u00f8": "m7b5", "\u00f87": "m7b5", "sus": "sus4", "min6": "m6", "M9": "maj9", "min9": "m9",
}

TICKS_PER_BEAT = 480
BEATS_PER_CHORD = 4  # only when a song comes without usable chord times
MAX_OVERLAP = 0.02  # seconds two chords may overlap from rounding; more means the times are wrong
END_SLACK = 1.0  # seconds a last chord may run past the song (rounding, encoder padding)
MAX_SECONDS = 24 * 3600.0


def chord_notes(symbol: str) -> list[int]:
    """
    MIDI notes of a chord, lowest first; a slash bass goes under the chord.
    Empty for "N.C.", and for a name that can't be read, which is logged:
    a gap is heard as a gap, a guessed chord would be a wrong one.
    """
    if symbol.strip() in NO_CHORD:
        return []
    chord = parse_chord_symbol(symbol)
    offsets = CHORD_OFFSETS.get(ALIASES.get(chord.suffix, chord.suffix)) if chord else None
    if offsets is None:
        logger.warning("MIDI export: can't read the chord %r; it is left silent.", symbol[:40])
        return []
    root = ROOT_MIDI_BASE + chord.root_pc
    down = (chord.root_pc - chord.bass_pc) % 12
    return ([root - down] if down else []) + [root + offset for offset in offsets]


def _spans(timeline, seconds) -> list[tuple[str, float, float]]:
    """[(chord, start, end)] in seconds, or ValueError when the times can't be used."""
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("no chord times")
    limit = seconds + END_SLACK if seconds else MAX_SECONDS
    out: list[tuple[str, float, float]] = []
    for c in timeline:
        if not isinstance(c, dict) or not isinstance(c.get("chord"), str):
            raise ValueError("a chord is damaged")
        start, end = c.get("start"), c.get("end")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in (start, end)):
            raise ValueError("a time is missing or not a number")
        if not 0 <= start < end <= limit:
            raise ValueError("a time is out of range")
        if out and start < out[-1][2] - MAX_OVERLAP:
            raise ValueError("the times overlap or are out of order")
        out.append((c["chord"], start, end))
    return out


def build_midi_bytes(chord_progression: list[str], bpm: float, timeline=None, seconds: Optional[float] = None) -> bytes:
    """
    The chords at their own start times and lengths (`timeline`: chord, start,
    end in seconds) and the song's tempo, as raw .mid bytes. `seconds` is the
    song's length, so silence after the last chord is kept too.

    Without usable times every chord of `chord_progression` gets 4 beats.
    """
    # MIDI stores whole microseconds per beat, so ticks are counted from the stored tempo, not from `bpm`.
    tempo = bpm2tempo(max(20, min(300, bpm)))
    ticks = lambda t: round(t * 1_000_000 * TICKS_PER_BEAT / tempo)  # noqa: E731
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= MAX_SECONDS:
        seconds = None

    try:
        spans = [(name, ticks(start), ticks(end)) for name, start, end in _spans(timeline, seconds)]
        song_end = ticks(seconds) if seconds else 0
    except ValueError as e:
        if chord_progression:
            logger.warning("MIDI export: %s; every chord gets 4 beats.", e)
        bar = TICKS_PER_BEAT * BEATS_PER_CHORD
        spans = [(name, i * bar, (i + 1) * bar) for i, name in enumerate(chord_progression)]
        song_end = 0

    midi = MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = MidiTrack()
    midi.tracks.append(track)
    track.append(MetaMessage("track_name", name="Wilsify AI - Detected Chords", time=0))
    track.append(MetaMessage("set_tempo", tempo=tempo, time=0))

    now = 0  # every event is placed from the song's start, so rounding never adds up
    for i, (name, start, end) in enumerate(spans):
        if i + 1 < len(spans):
            end = min(end, spans[i + 1][1])  # overlap left by rounding
        start = max(start, now)
        end = max(end, start + 1)  # even the quickest chord is heard
        notes = chord_notes(name)
        for note in notes:
            track.append(Message("note_on", note=note, velocity=70, time=start - now))
            now = start
        for note in notes:
            track.append(Message("note_off", note=note, velocity=64, time=end - now))
            now = end
    track.append(MetaMessage("end_of_track", time=max(0, max([song_end] + [end for *_, end in spans]) - now)))

    buffer = BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()
