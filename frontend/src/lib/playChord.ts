import { chordMidiNotes, getGuitarVoicings, getUkuleleShape, GUITAR_TUNING, UKULELE_TUNING, type ParsedChord } from "./chordTheory";
import { audioEngine, playSynth, type SynthResult } from "./audio";

/** Where moved piano chords stay: C3 to E6. */
export const PIANO_RANGE = { low: 48, high: 88 };

/** The chord as it was before the key moved by `keyShift` semitones (its name stays the new one). */
export function beforeKeyChange(chord: ParsedChord, keyShift: number): ParsedChord {
  const back = (pc: number) => (((pc - keyShift) % 12) + 12) % 12;
  return { ...chord, root: back(chord.root), ...(chord.slashBass === undefined ? {} : { slashBass: back(chord.slashBass) }) };
}

/**
 * Semitones all of a song's chords move on a keyboard after a key change of `keyShift`: the same number, so Bb to C goes
 * up 2, not down 10. When a chord of the `song` (named in the new key) would leave the piano range, all move by an octave more or less.
 */
export function keysMove(keyShift: number, song: ParsedChord[]): number {
  if (!keyShift) return 0;
  const all = song.flatMap((c) => chordMidiNotes(beforeKeyChange(c, keyShift), 60 + keyShift));
  const outside = (octaves: number) =>
    Math.max(0, PIANO_RANGE.low - Math.min(...all) - 12 * octaves) + Math.max(0, Math.max(...all) + 12 * octaves - PIANO_RANGE.high);
  // The first of the smallest: staying where it is wins, then the nearest octave.
  return keyShift + 12 * [0, -1, 1, -2, 2].reduce((best, o) => (outside(o) < outside(best) ? o : best));
}

/** A chord's piano notes: without a key change its root is in the octave from middle C, after one it has moved with the song. */
export function pianoNotes(chord: ParsedChord, keyShift = 0, song: ParsedChord[] = [chord]): number[] {
  return chordMidiNotes(beforeKeyChange(chord, keyShift), 60 + keysMove(keyShift, song));
}

/** Plays a chord's triad as a piano chord through the shared audio bus. */
export function playChordLive(chord: ParsedChord, keyShift = 0, song?: ParsedChord[]): Promise<SynthResult> {
  return playSynth("piano", pianoNotes(chord, keyShift, song), "chord");
}

/** Turns a fretted shape (null = muted) into the MIDI notes it sounds, string by string. */
export function fretsToMidi(frets: (number | null)[], tuning: number[]): number[] {
  return frets.flatMap((f, i) => (f === null ? [] : [tuning[i] + f]));
}

/** Which plucked-string voice to use. These are simple string simulations, not recordings of the real instruments. */
export type PluckKind = "guitar" | "ukulele" | "bass" | "mandolin" | "banjo" | "harp";

/** Strums a guitar or ukulele shape exactly as drawn in its chord diagram, first string to last. */
export function playStrummedShape(frets: (number | null)[], instrument: PluckKind, tuning: number[]) {
  const instType = instrument === "bass" ? "bass" : instrument === "ukulele" ? "ukulele" : "guitar";
  audioEngine.playChord({
    frets,
    tuningMidi: tuning,
    instrument: instType,
    direction: "down",
  });
}

/**
 * Plays MIDI notes as plucked strings, one after another. A short gap is a strum (all notes ring together);
 * a longer one is an arpeggio (a run of single notes).
 */
export function playPluckedNotes(midis: number[], instrument: PluckKind, gapSeconds?: number) {
  const instType = instrument === "bass" ? "bass" : instrument === "ukulele" ? "ukulele" : "guitar";
  if (!midis.length) return;
  if (gapSeconds !== undefined && gapSeconds > 0.08) {
    audioEngine.playArpeggio({
      frets: midis.map(() => 0),
      tuningMidi: midis,
      instrument: instType,
      speed: gapSeconds >= 0.25 ? "slow" : gapSeconds <= 0.12 ? "fast" : "normal",
    });
  } else {
    audioEngine.playChord({
      frets: midis.map(() => 0),
      tuningMidi: midis,
      instrument: instType,
      speed: gapSeconds ?? "normal",
      direction: "down",
    });
  }
}

/** Plays a single note with plucked or synthesized tone */
export function playSingleNote(midi: number, instrument: PluckKind = "guitar") {
  const instType = instrument === "bass" ? "bass" : instrument === "ukulele" ? "ukulele" : "guitar";
  audioEngine.playNote({
    midi,
    instrument: instType,
  });
}

/** Plays notes in sequence as an arpeggio at slow (0.35s), normal (0.18s), or fast (0.09s) speed */
export function playArpeggioNotes(
  midis: number[],
  instrument: PluckKind = "guitar",
  speed: "slow" | "normal" | "fast" = "normal"
) {
  const instType = instrument === "bass" ? "bass" : instrument === "ukulele" ? "ukulele" : "guitar";
  audioEngine.playArpeggio({
    frets: midis.map(() => 0),
    tuningMidi: midis,
    instrument: instType,
    speed,
  });
}

export type ChordView = "guitar" | "ukulele" | "piano";

/** Plays a chord the way a Chord Library card shows it: strummed guitar/ukulele shape, or piano notes. */
export function playChordInView(chord: ParsedChord, view: ChordView, voicingIndex = 0) {
  if (view === "guitar") {
    const voicings = getGuitarVoicings(chord);
    const voicing = voicings[voicingIndex % Math.max(voicings.length, 1)];
    if (voicing) return playStrummedShape(voicing.frets, "guitar", GUITAR_TUNING);
  }
  if (view === "ukulele") return playStrummedShape(getUkuleleShape(chord), "ukulele", UKULELE_TUNING);
  playChordLive(chord);
}
