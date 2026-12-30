/**
 * How hard a chord is, and what it feels like. Change a level by editing the table below; nothing else
 * needs to change. The key is what follows the root: "" is a major triad, "m7b5" a half-diminished chord.
 * A chord with an open shape (OPEN_SHAPES) is easy whatever the table says: G is easy, but F#m needs a barre.
 */
import type { ChordSegment } from "./api";
import { OPEN_SHAPES } from "./transpose";

export type ChordLevel = "easy" | "medium" | "hard";

export const LEVEL_OF: Record<string, ChordLevel> = {
  5: "easy",
  "": "medium", m: "medium", sus2: "medium", sus4: "medium",
  7: "medium", maj7: "medium", m7: "medium", add9: "medium", 6: "medium", m6: "medium", dim: "medium", aug: "medium", "7sus4": "medium",
  m7b5: "hard", dim7: "hard", mMaj7: "hard", 9: "hard", maj9: "hard", m9: "hard", 11: "hard", m11: "hard", 13: "hard",
  "7b5": "hard", "7#5": "hard", "7b9": "hard", "7#9": "hard", "7#11": "hard",
};

const PITCH: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const pitch = (note: string) => (PITCH[note[0]] + (/[#♯]/.test(note) ? 1 : /[b♭]/.test(note) ? 11 : 0)) % 12;
const SYMBOL = /^([A-G][#b♯♭]?)([^/]*)(?:\/([A-G][#b♯♭]?))?$/;

/** Root, quality and bass as every rule below reads them; the same as the backend's services/chord_symbol.py. */
export function readChord(symbol: string): { root: number; quality: string; bass: number } | null {
  const m = SYMBOL.exec(symbol.trim());
  return m && { root: pitch(m[1]), quality: m[2], bass: pitch(m[3] ?? m[1]) };
}

/** Null when the symbol is not in the table: better no level than a guessed one. */
export function chordLevel(symbol: string): ChordLevel | null {
  const m = SYMBOL.exec(symbol.trim());
  if (!m) return null;
  if (OPEN_SHAPES.has(m[1] + m[2])) return m[3] ? "medium" : "easy";
  const level = LEVEL_OF[m[2]] ?? null;
  return m[3] && level === "easy" ? "medium" : level; // a different bass note makes the shape harder
}

/** The plain major and minor chords that need a barre, the ones that ring longest first. */
export function barreChords(timeline: ChordSegment[]): string[] {
  const time = new Map<string, number>();
  for (const s of timeline) {
    if (/^[A-G][#b♯♭]?m?$/.test(s.chord) && !OPEN_SHAPES.has(s.chord)) time.set(s.chord, (time.get(s.chord) ?? 0) + s.end - s.start);
  }
  return [...time].sort((a, b) => b[1] - a[1]).map(([chord]) => chord);
}

/** Share of the song's chord time at each level, in whole percent. */
export function levelShares(timeline: ChordSegment[]): Record<ChordLevel, number> {
  const time = { easy: 0, medium: 0, hard: 0 };
  for (const s of timeline) {
    const level = chordLevel(s.chord);
    if (level) time[level] += s.end - s.start;
  }
  const total = time.easy + time.medium + time.hard || 1;
  const medium = Math.round((time.medium / total) * 100);
  const hard = Math.round((time.hard / total) * 100);
  return { easy: time.easy ? 100 - medium - hard : 0, medium, hard };
}

/**
 * Why a chord that was heard feels like another one, with the note that does it; null when nothing special happens.
 * Uses only the chord, its bass and the chord after it: the melody is not known here.
 */
export function chordFeel(symbol: string, next?: string): string | null {
  const m = SYMBOL.exec(symbol.trim());
  if (!m) return null;
  const [, rootName, quality, bassName] = m;
  const root = pitch(rootName);
  const following = next ? SYMBOL.exec(next.trim()) : null;
  const target = following ? pitch(following[1]) : null;

  if (bassName) {
    const step = (pitch(bassName) - root + 12) % 12;
    if (quality === "" && step === 10) return `feels like ${rootName}7: ${bassName} in the bass`;
    if (quality === "m" && step === 10) return `feels like ${rootName}m7: ${bassName} in the bass`;
    if (quality === "" && step === 11) return `feels like ${rootName}maj7: ${bassName} in the bass`;
    if (quality === "" && step === 2) return `feels like ${rootName}add9: ${bassName} in the bass`;
  }
  if (target === null || !following) return null;
  if (/^(dim|dim7|m7b5)$/.test(quality) && target === (root + 1) % 12) {
    // F#dim before G: F#, A and C are the top of D7.
    const dominant = nameLike((root + 8) % 12, rootName);
    return `stands in for ${dominant}7 before ${following[1]}`;
  }
  if (quality === "7" && target === (root + 11) % 12) return `stands in for ${nameLike((root + 6) % 12, following[1])}7, sliding down to ${following[1]}`;
  if (quality === "7" && target === (root + 5) % 12) return `pulls into ${following[1]}`;
  if (quality === "sus4" && target === root) return `holds back, then settles on ${following[1]}`;
  return null;
}

function nameLike(pc: number, like: string): string {
  const flat = /[b♭]/.test(like) || like === "F";
  return (flat ? ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"] : ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])[pc];
}
