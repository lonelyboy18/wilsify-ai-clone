/**
 * "Simple chord names": G7/D is shown as a big G7 with the small text "D in the bass". Display only. The full chord
 * stays in the analysis, corrections, chord levels, sheets and exports; callers split it just before drawing.
 */
import type { AnalysisResult, ChordSegment } from "./api";
import { useSettings } from "./settings/settingsContext";
import { useChordView } from "./useChordView";

const SLASH = /^(.+)\/([A-G][#b♯♭]?)$/;

/** "G7/D" → "G7" and "D"; a chord without a slash has no bass. */
export function splitBass(symbol: string): { name: string; bass: string | null } {
  const m = SLASH.exec(symbol.trim());
  return m ? { name: m[1], bass: m[2] } : { name: symbol, bass: null };
}

export const bassText = (bass: string) => `${bass} in the bass`;

/** On from the setting, but never in the Advanced level, which always shows the full name. */
export function useSimpleChords(): boolean {
  const { settings } = useSettings();
  const [view] = useChordView();
  return settings.display.simpleChordNames && view !== "advanced";
}

/** The part to show big (and to draw the chord shape of), and the bass to show small. */
export function chordParts(symbol: string, simple: boolean) {
  return simple ? splitBass(symbol) : { name: symbol, bass: null };
}

/** "G7, D in the bass" for labels and titles, with the page's own way of writing notes. */
export function chordText(symbol: string, simple: boolean, write: (s: string) => string = (s) => s): string {
  const { name, bass } = chordParts(symbol, simple);
  return bass ? `${write(name)}, ${bassText(write(bass))}` : write(name);
}

type Named = Pick<ChordSegment, "chord" | "start" | "end" | "added">;

/**
 * For each segment, the first segment of the run that looks the same (G7 then G7/D). Both keep their own times, but they
 * are drawn as one chord. An idea chord is never joined to a heard one. With simple names off nothing is joined.
 */
export function sameLookRuns(timeline: Named[], simple: boolean): number[] {
  const first: number[] = [];
  timeline.forEach((s, i) => {
    const p = timeline[i - 1];
    const joined =
      simple && p && splitBass(p.chord).name === splitBass(s.chord).name && Boolean(p.added) === Boolean(s.added) && s.start - p.end < 0.05;
    first.push(joined ? first[i - 1] : i);
  });
  return first;
}

const ROOT = /^([A-G][#b♯♭]?)(m(?!aj)|min|-)?/;
const sameRoot = (a: string, b: string) => {
  const [x, y] = [ROOT.exec(a), ROOT.exec(b)];
  return Boolean(x && y && x[1] === y[1] && Boolean(x[2]) === Boolean(y[2]));
};

/**
 * The easier levels leave the bass out of their chords, which also decides their exports. For the screen this puts the
 * bass that was heard back: one chord of the level becomes "G7" and then "G7/D", which are drawn as one G7 whose small
 * text changes. A bass shorter than about a beat is left out, as those levels do with quick chords.
 */
export function withHeardBass(viewed: AnalysisResult, heard: AnalysisResult): AnalysisResult {
  if (viewed === heard) return viewed;
  const shortest = 0.9 * (heard.bpm > 0 ? 60 / heard.bpm : 0.5);
  const chordTimeline = viewed.chordTimeline.flatMap((s) => {
    if (s.added || splitBass(s.chord).bass) return [s];
    const parts: { start: number; end: number; bass: string | null }[] = [];
    for (const h of heard.chordTimeline) {
      const [start, end] = [Math.max(s.start, h.start), Math.min(s.end, h.end)];
      if (end <= start) continue;
      const last = parts[parts.length - 1];
      const bass = sameRoot(h.chord, s.chord) ? splitBass(h.chord).bass : (last?.bass ?? null);
      if (last && (last.bass === bass || end - start < shortest)) last.end = end;
      else parts.push({ start, end, bass });
    }
    if (parts.length > 1 && parts[0].end - parts[0].start < shortest) parts.splice(0, 2, { ...parts[1], start: parts[0].start });
    if (!parts.some((p) => p.bass)) return [s];
    return parts.map((p, i) => ({
      ...s,
      chord: p.bass ? `${s.chord}/${p.bass}` : s.chord,
      start: i ? p.start : s.start,
      end: i < parts.length - 1 ? parts[i + 1].start : s.end,
    }));
  });
  return { ...viewed, chordTimeline, chordProgression: chordTimeline.map((c) => c.chord) };
}
