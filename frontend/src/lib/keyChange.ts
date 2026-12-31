/**
 * How far to move a recording to another key. Unless the user asks for the other direction it is always the shortest move,
 * so the song stays in the octave area it was recorded in: Eb to F is up 2, not up 14 or down 10.
 */
import { tonicPitchClass } from "./findMyKey";

/** Past this many semitones a re-pitched recording starts to sound unnatural; the up and down buttons stop here. */
export const EASY_MOVE = 6;

/** "same" is the shortest move, "low" and "high" the same key the other way round; exactly half an octave has only "up" and "down". */
export type Octave = "same" | "low" | "high" | "up" | "down";

export interface KeyMove {
  octave: Octave;
  /** Semitones from the original recording, never more than 12 either way. */
  semitones: number;
}

/** The ways to get from one key to another, the default first. For exactly 6 semitones neither is the default. */
export function keyMoves(from: string, to: string): KeyMove[] {
  const a = tonicPitchClass(from);
  const b = tonicPitchClass(to);
  if (a === null || b === null) return [];
  const up = (b - a + 12) % 12;
  if (up === 0) return [{ octave: "same", semitones: 0 }];
  if (up === 6) return [{ octave: "up", semitones: 6 }, { octave: "down", semitones: -6 }];
  return up < 6
    ? [{ octave: "same", semitones: up }, { octave: "low", semitones: up - 12 }]
    : [{ octave: "same", semitones: up - 12 }, { octave: "high", semitones: up }];
}

/** "Eb to F, up 2" */
export function moveText(from: string, to: string, semitones: number): string {
  if (semitones === 0) return `${from}, the original key`;
  return `${from} to ${to}, ${semitones > 0 ? "up" : "down"} ${Math.abs(semitones)}`;
}

/** One press of the up or down button. From Low or High the key moves by one step too, but in the same octave again. */
export function audioStep(semitones: number, by: 1 | -1): number {
  const next = semitones + by;
  if (Math.abs(next) <= EASY_MOVE) return next;
  return Math.abs(semitones) <= EASY_MOVE ? semitones : next - 12 * Math.sign(next);
}
