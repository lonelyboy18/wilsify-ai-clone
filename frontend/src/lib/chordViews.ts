/**
 * Four ways to read one analysed song. The analysis itself never changes; each view is derived from it.
 *
 *   beginner      plain major / minor chords, held long enough to change comfortably (some still need a barre)
 *   intermediate  one name per chord, with its 7th or sus; short unsure guesses are left out
 *   advanced      everything the analysis found
 *   feel          intermediate, plus chords a player might slip in. Those are ideas, not detections, and carry `added`.
 */
import type { AnalysisResult, ChordSegment } from "./api";
import { simplifyChord } from "./song/simplify";

export type ChordView = "beginner" | "intermediate" | "advanced" | "feel";

export const CHORD_VIEWS: { value: ChordView; label: string; hint: string }[] = [
  { value: "beginner", label: "Beginner", hint: "Plain major and minor chords, with time to change between them." },
  { value: "intermediate", label: "Intermediate", hint: "The main chords, with their 7ths and sus. Quick unsure ones are left out." },
  { value: "advanced", label: "Advanced", hint: "Every chord Wilsify heard, including quick and passing ones." },
  { value: "feel", label: "Feel", hint: "Chords you can add for feel, like D7 before G. Chords marked + are ideas, not in the recording." },
];

export function isChordView(value: unknown): value is ChordView {
  return CHORD_VIEWS.some((v) => v.value === value);
}

const PITCH: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

interface Parsed {
  root: number;
  rootName: string;
  /** What follows the root, without the slash bass: "", "m7", "sus4" … */
  quality: string;
  third: "major" | "minor" | "sus" | "other";
}

function parse(symbol: string): Parsed | null {
  const m = /^([A-G])([#b♯♭]?)([^/]*)/.exec(symbol.trim());
  if (!m) return null;
  const root = (PITCH[m[1]] + (/[#♯]/.test(m[2]) ? 1 : /[b♭]/.test(m[2]) ? 11 : 0)) % 12;
  const q = m[3];
  const third = /^sus|7sus/.test(q) ? "sus" : /^(dim|aug|°|ø|\+|m7b5)/.test(q) ? "other" : /^(m(?!aj)|min|-)/.test(q) ? "minor" : "major";
  return { root, rootName: m[1] + m[2], quality: q, third };
}

/** A chord the user corrected is never dropped or joined into another. */
const isEdited = (s: ChordSegment) => Boolean((s as { edited?: boolean }).edited);
const length = (s: ChordSegment) => s.end - s.start;
const weight = (s: ChordSegment) => length(s) * (0.2 + (s.confidence ?? 0.6));
const noBass = (symbol: string) => symbol.replace(/\/[A-G][#b♯♭]?$/, "");

/** Same chord for a player: same root, and major/minor agree (a sus fits either). */
function sameChord(a: ChordSegment, b: ChordSegment): boolean {
  const x = parse(a.chord);
  const y = parse(b.chord);
  if (!x || !y) return a.chord === b.chord;
  return x.root === y.root && (x.third === y.third || x.third === "sus" || y.third === "sus");
}

/** Joins neighbours that are the same chord. The name that rang longest and surest wins. */
function join(segs: ChordSegment[], keepApart: (a: ChordSegment, b: ChordSegment, next?: ChordSegment) => boolean = () => false): ChordSegment[] {
  const out: { seg: ChordSegment; names: Map<string, { weight: number; from: ChordSegment }> }[] = [];
  segs.forEach((s, i) => {
    const last = out[out.length - 1];
    if (last && !isEdited(s) && !isEdited(last.seg) && sameChord(last.seg, s) && !keepApart(last.seg, s, segs[i + 1])) {
      const known = last.names.get(s.chord);
      last.names.set(s.chord, { weight: (known?.weight ?? 0) + weight(s), from: known?.from ?? s });
      const best = [...last.names.values()].reduce((a, b) => (b.weight > a.weight ? b : a)).from;
      last.seg = { ...best, start: last.seg.start, end: s.end, role: "main", passing: false };
    } else {
      out.push({ seg: s, names: new Map([[s.chord, { weight: weight(s), from: s }]]) });
    }
  });
  return out.map((o) => o.seg);
}

/** Gives the time of chords that should not be shown to the chord before them (or after, at the start). */
function absorb(segs: ChordSegment[], drop: (s: ChordSegment) => boolean): ChordSegment[] {
  const out: ChordSegment[] = [];
  let waiting: number | null = null;
  for (const s of segs) {
    const last = out[out.length - 1];
    if (!isEdited(s) && drop(s)) {
      if (last && s.start - last.end < 0.05) out[out.length - 1] = { ...last, end: s.end };
      else waiting ??= s.start;
    } else {
      out.push(waiting !== null ? { ...s, start: waiting } : s);
      waiting = null;
    }
  }
  return out.length ? out : segs;
}

function beginner(segs: ChordSegment[], beat: number): ChordSegment[] {
  const plain = segs.map((s) => ({ ...s, chord: simplifyChord(s.chord, { dropBass: true }), alternative: undefined, options: undefined }));
  // Join first, so a chord that only changed its colour counts with its full length.
  const long = absorb(join(plain), (s) => length(s) < Math.max(1.5 * beat, 0.9));
  return join(long).map((s) => ({ ...s, role: "main", passing: false }));
}

function intermediate(segs: ChordSegment[], beat: number): ChordSegment[] {
  const named = segs.map((s) => ({ ...s, chord: isEdited(s) ? s.chord : noBass(s.chord) }));
  const solid = absorb(named, (s) => length(s) < 0.9 * beat || (length(s) < 1.7 * beat && (s.confidence ?? 1) < 0.3));
  // D, then a real D7 that leads to G, are two different things to play.
  return join(solid, (a, b, next) => {
    const x = parse(a.chord);
    const y = parse(b.chord);
    const z = next && parse(next.chord);
    return Boolean(x && y && z && x.third === "major" && x.quality !== "7" && y.quality === "7" && (z.root - y.root + 12) % 12 === 5);
  }).map((s) => ({ ...s, role: "main", passing: false }));
}

interface Idea {
  chord: string;
  why: string;
  /** "end" leads into the next chord; "middle" moves and comes back. */
  place: "end" | "middle";
}

function ideaFor(symbol: string, nextSymbol: string | undefined, beats: number, flats: boolean): Idea | null {
  const c = parse(symbol);
  if (!c) return null;
  const n = nextSymbol ? parse(nextSymbol) : null;
  const up = n ? (n.root - c.root + 12) % 12 : -1;
  const names = flats ? FLATS : SHARPS;
  const plainMajor = c.third === "major" && /^(maj|M|6|add9|maj7)?$/.test(c.quality);
  const plainMinor = c.third === "minor" && /^(m|min|-)$/.test(c.quality);
  if (up === 5 && plainMajor) return { chord: `${c.rootName}7`, why: `pulls you into ${nextSymbol}`, place: "end" };
  if (up === 5 && plainMinor) return { chord: `${c.rootName}m7`, why: `softens the move to ${nextSymbol}`, place: "end" };
  if (up === 9 && plainMajor && n?.third === "minor") return { chord: `${c.rootName}/${names[(c.root + 11) % 12]}`, why: `the bass walks down to ${nextSymbol}`, place: "end" };
  if (up === 2 && plainMajor && n?.third !== "other") return { chord: `${SHARPS[(c.root + 1) % 12]}dim`, why: `climbs up to ${nextSymbol}`, place: "end" };
  if (up === 5 && c.quality === "7" && beats >= 3.8 && n) return { chord: `${FLATS[(n.root + 1) % 12]}7`, why: `slides down into ${nextSymbol} instead of ${symbol}`, place: "end" };
  if (beats >= 5.5 && plainMinor) return { chord: `${c.rootName}sus2`, why: `lets ${symbol} breathe, then comes back`, place: "middle" };
  if (beats >= 5.5 && (plainMajor || c.quality === "7")) return { chord: `${c.rootName}sus4`, why: `opens ${symbol} up, then comes back`, place: "middle" };
  return null;
}

const FLAT_KEYS = /^(F|[A-G]b)( |$)(?!minor)|^(D|G|C|F|Bb|Eb) minor/i;

function feel(segs: ChordSegment[], beat: number, analysis: AnalysisResult): ChordSegment[] {
  // One beat, or two when the song is too fast to fit a change into one.
  const long = beat < 0.45 ? 2 * beat : beat;
  const beats = analysis.beats ?? [];
  const onBeat = (t: number) => {
    const near = beats.reduce((best, b) => (Math.abs(b - t) < Math.abs(best - t) ? b : best), Infinity);
    return Math.abs(near - t) <= beat * 0.4 ? near : t;
  };
  const flats = FLAT_KEYS.test(analysis.key);
  let lastIdea = -Infinity;
  return segs.flatMap((s, i) => {
    // A touch here and there: at most one idea every two bars or so.
    if (length(s) < 2.8 * long || s.end - lastIdea < 7.5 * beat) return [s];
    const next = segs[i + 1];
    const idea = ideaFor(s.chord, next && next.start - s.end < beat ? next.chord : undefined, length(s) / beat, flats);
    if (!idea) return [s];
    const from = onBeat(idea.place === "end" ? s.end - long : s.end - 2 * long);
    const to = idea.place === "end" ? s.end : onBeat(s.end - long);
    if (from <= s.start + 0.5 * beat || to - from < 0.4 * long) return [s];
    lastIdea = to;
    const added: ChordSegment = { chord: idea.chord, start: from, end: to, added: idea.why };
    return idea.place === "end" ? [{ ...s, end: from }, added] : [{ ...s, end: from }, added, { ...s, start: to }];
  });
}

export function viewTimeline(analysis: AnalysisResult, view: ChordView): ChordSegment[] {
  const segs = analysis.chordTimeline;
  if (view === "advanced" || !segs.length) return segs;
  const beat = analysis.bpm > 0 ? 60 / analysis.bpm : 0.5;
  if (view === "beginner") return beginner(segs, beat);
  const main = intermediate(segs, beat);
  return view === "feel" ? feel(main, beat, analysis) : main;
}

export function applyChordView(analysis: AnalysisResult, view: ChordView): AnalysisResult {
  if (view === "advanced") return analysis;
  const chordTimeline = viewTimeline(analysis, view);
  return { ...analysis, chordTimeline, chordProgression: chordTimeline.length ? chordTimeline.map((s) => s.chord) : analysis.chordProgression };
}
