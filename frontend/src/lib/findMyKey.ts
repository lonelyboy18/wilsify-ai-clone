/**
 * Find My Key (MVP feature 11): from the lowest and highest notes someone can sing comfortably,
 * name their voice type and suggest how far to transpose a song so it sits in their range.
 *
 * The analysis gives the song's key, not its melody, so the suggestion places the song's tonic
 * where a typical one-octave melody (tonic → tonic an octave up) is centred in the singer's range.
 * ponytail: key-based estimate; use the transcribed melody's real range once the sheet pipeline exposes it.
 */

import { midiToNoteName } from "./tuner/notes";

const PC: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

/** Frames needed before a held note counts (~0.5 s of voiced pitch at 60 fps). */
export const MIN_FRAMES = 30;

/** Median of the last `MIN_FRAMES` voiced pitches (MIDI floats) → the held note, or null if too short/unsteady. */
export function heldNote(midis: number[]): number | null {
  if (midis.length < MIN_FRAMES) return null;
  const recent = midis.slice(-MIN_FRAMES).sort((a, b) => a - b);
  const median = recent[Math.floor(recent.length / 2)];
  // Most frames must agree within a semitone, otherwise the singer was sliding or the mic heard noise.
  const steady = recent.filter((m) => Math.abs(m - median) <= 1).length;
  return steady >= MIN_FRAMES * 0.7 ? Math.round(median) : null;
}

const VOICES = [
  { name: "Bass", low: 40, high: 64 }, // E2–E4
  { name: "Baritone", low: 45, high: 69 }, // A2–A4
  { name: "Tenor", low: 48, high: 72 }, // C3–C5
  { name: "Alto", low: 53, high: 77 }, // F3–F5
  { name: "Mezzo-soprano", low: 57, high: 81 }, // A3–A5
  { name: "Soprano", low: 60, high: 84 }, // C4–C6
];

/** Closest classical voice type by the middle of the range. */
export function voiceType(low: number, high: number): string {
  const mid = (low + high) / 2;
  return VOICES.reduce((best, v) => (Math.abs((v.low + v.high) / 2 - mid) < Math.abs((best.low + best.high) / 2 - mid) ? v : best)).name;
}

/** Pitch class of a key's tonic: "G# Minor" → 8, "Bb Major" → 10; null if unreadable. */
export function tonicPitchClass(key: string): number | null {
  const m = /^([A-G])([#b♯♭]?)/.exec(key.trim());
  if (!m) return null;
  const acc = m[2] === "#" || m[2] === "♯" ? 1 : m[2] ? -1 : 0;
  return (PC[m[1]] + acc + 12) % 12;
}

export interface KeyFit {
  /** Semitones to move the song (−6…+5), 0 = keep the original key. */
  shift: number;
  /** Lowest and highest notes, e.g. "A2", "E4". */
  lowNote: string;
  highNote: string;
  voice: string;
  /** Under an octave of comfortable range: most songs will still feel tight. */
  narrow: boolean;
}

/** Semitone shift that centres the song's tonic octave in the singer's range; null if the key is unreadable or low ≥ high. */
export function fitKey(songKey: string, low: number, high: number): KeyFit | null {
  const tonic = tonicPitchClass(songKey);
  if (tonic === null || high <= low) return null;
  const idealTonic = (low + high) / 2 - 6;
  // Distance from the ideal to the nearest octave of each candidate tonic; ties go to the smaller move.
  const miss = (s: number) => {
    const off = (((idealTonic - (tonic + s)) % 12) + 12) % 12;
    return Math.min(off, 12 - off);
  };
  let shift = 0;
  for (let s = -6; s <= 5; s++) {
    if (miss(s) < miss(shift) - 1e-9 || (Math.abs(miss(s) - miss(shift)) < 1e-9 && Math.abs(s) < Math.abs(shift))) shift = s;
  }
  return {
    shift,
    lowNote: midiToNoteName(low),
    highNote: midiToNoteName(high),
    voice: voiceType(low, high),
    narrow: high - low < 12,
  };
}
