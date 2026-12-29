import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { mediaKey, recallMedia } from "../../lib/mediaStore";
import { useMvp } from "../../lib/MvpContext";
import type { AnalysisResult } from "../../lib/api";
import { formatTime } from "../../lib/chordSync";
import { moveFret, movePhrase, moveString, phraseAround, playedNotes, removeNote, STRINGS, TOGETHER_S, type PlayedNote } from "../../lib/guitar/fretting";
import { layoutTab } from "../../lib/guitar/layout";
import { loadNotes, notesKey, saveNotes, type GuitarNotes } from "../../lib/guitar/notes";
import type { SheetJobData } from "../../lib/jobs/sheetJob";
import "../../lib/jobs/sheetJob";
import { dismissJob, startJob, useJobs, useShownHere } from "../../lib/jobs/store";
import { barStarts } from "../../lib/leadSheet";
import type { SheetModel } from "../../lib/sheetEdit";
import { currentSong } from "../../lib/sheetSource";
import { bassText, chordParts, sameLookRuns, useSimpleChords } from "../../lib/simpleChords";
import { useNotation } from "../../lib/useNotation";
import type { PlaybackClock } from "../../lib/usePlaybackClock";
import { useRights } from "../RightsCheck";
import { GuitarNeck } from "./GuitarNeck";

/**
 * Notes the server scored below this are faded. Chosen on GuitarSet solos of players 00-02; on players 03-05, which it was
 * not chosen on, 84% of the notes above it were right and 8% of the notes below it.
 */
export const WEAK = 0.55;
/** The plucked notes that light up on the neck before they sound. */
const NEXT_COLUMNS = 2;
const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const LETTERS = ["E", "B", "G", "D", "A", "E"];
const ROW = 26;
const CHORD_ROW = 34;
const HEIGHT = CHORD_ROW + ROW * 6 + 10;
const ZOOMS = [60, 90, 130, 190, 270];
/** Where the play line stands in the view, as in the chord timeline. The notes move under it. */
const ANCHOR = 0.3;
/** Only the notes near the view are drawn: a long song has thousands. */
const MARGIN_PX = 600;
const PAGE_PX = 300;

const small = "btn-secondary px-2.5 py-1.5 text-xs font-semibold disabled:opacity-40";

interface Props {
  /** The song as shown on the page (transpose, capo and chord level applied): only its chord names are used here. */
  shown: AnalysisResult;
  /** Semitones from the recording to what is played: transpose up, capo down. */
  shift: number;
  capo: number;
  clock: PlaybackClock;
  canPlay: boolean;
}

/** Fingerstyle notes as TAB that moves with the song. Made only when asked for; nothing here changes the chords. */
export function FingerNotes({ shown, shift, capo, clock, canPlay }: Props) {
  const song = useMvp();
  const { analysis, fileName } = song;
  const [notes, setNotes] = useState<GuitarNotes | null>(null);
  const [open, setOpen] = useState(true);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const [history, setHistory] = useState<SheetModel[]>([]);
  const fileHash = analysis?.fileHash;
  const size = analysis?.fileSizeBytes;
  const key = useCallback(() => notesKey({ fileHash, fileName: fileName ?? "", fileSizeBytes: size }), [fileHash, fileName, size]);
  // The server makes them as a job of the app, so it goes on when this page is left.
  const [ownKey, setOwnKey] = useState<string | null>(null);
  const job = useJobs().findLast((j) => j.kind === "notes" && j.data.notesKey === ownKey);
  useShownHere(job);
  const rights = useRights(job?.status === "running");
  const ready = job?.status === "ready" ? job.id : null;
  const progress = starting ? { stage: "Opening the song…", percent: 1 } : job?.status === "running" ? { stage: `${job.detail || "Starting"}…`, percent: job.percent ?? 0 } : null;
  const error = startError ?? (job?.status === "failed" ? (job.error?.message ?? "Couldn't find the notes in this song.") : null);

  useEffect(() => {
    let live = true;
    setNotes(null);
    setHistory([]);
    setStartError(null);
    void key().then((k) => {
      if (!live) return;
      setOwnKey(k);
      return loadNotes(k).then((found) => live && setNotes(found));
    });
    return () => {
      live = false;
    };
  }, [key]);

  useEffect(() => {
    if (!ready || !ownKey) return;
    let live = true;
    void loadNotes(ownKey).then((made) => {
      if (!live) return;
      setNotes(made);
      setHistory([]);
      setOpen(true);
      dismissJob(ready);
    });
    return () => {
      live = false;
    };
  }, [ready, ownKey]);

  async function make() {
    setStartError(null);
    setStarting(true);
    if (job) dismissJob(job.id);
    try {
      if (!(await recallMedia(mediaKey(fileName ?? "", size ?? 0))) && !song.audioUrl) {
        throw new Error("This device doesn't have the song's file any more. Press “Re-attach audio file” above, then try again.");
      }
      const { file, saved } = await currentSong(song);
      const data: SheetJobData = {
        path: "/api/sheet/generate?instrument=guitar&left_hand=none", fields: { saved_analysis: saved, current_song: "true" },
        size: size ?? file.size, type: file.type, notesKey: await key(), saved, libraryId: song.libraryId,
      };
      startJob("notes", file.name, data, file);
      rights.reset();
    } catch (e) {
      setStartError(e instanceof Error ? e.message : "Couldn't find the notes in this song.");
    } finally {
      setStarting(false);
    }
  }

  const store = (model: SheetModel) => {
    if (!notes) return;
    const next = { ...notes, model };
    setNotes(next);
    void key().then((k) => saveNotes(k, next));
  };
  const correct = (model: SheetModel) => {
    if (!notes || model === notes.model) return;
    setHistory((h) => [...h.slice(-49), notes.model]);
    store(model);
  };
  const undo = () => {
    const back = history[history.length - 1];
    if (!back) return;
    setHistory(history.slice(0, -1));
    store(back);
  };

  if (!analysis) return null;
  const corrected = notes?.model.notes.some((n) => n.edited || n.moved) || history.length > 0;
  return (
    <section aria-labelledby="finger-notes" className="ns-card mt-6 p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 max-w-xl">
          <h2 id="finger-notes" className="font-heading text-lg font-bold text-[var(--color-ns-text)]">Fingerstyle notes</h2>
          <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">
            {notes
              ? "Every plucked note, moving with the song. The strings and frets are one way to play it, often not the player's own."
              : "Finds every plucked note and shows it as guitar TAB, or as note names. Best for one guitar playing alone. It takes about as long as the song or less."}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {progress ? (
            <button type="button" className={small} disabled={!job} onClick={() => job && dismissJob(job.id)}>Cancel</button>
          ) : (
            <>
              {notes && <button type="button" className={small} onClick={() => setOpen((o) => !o)}>{open ? "Hide notes" : "Show notes"}</button>}
              <button
                type="button"
                className={notes ? small : "btn-primary px-3.5 py-2 text-xs sm:text-sm"}
                disabled={!rights.ok}
                onClick={() => {
                  if (!corrected || window.confirm("Make the notes again? Your corrections to them will be lost.")) void make();
                }}
              >
                {job?.status === "failed" && job.error?.kind !== "file" ? "Try again" : notes ? "Make again" : "Show notes"}
              </button>
            </>
          )}
        </div>
      </div>
      {!notes && !progress && rights.box && <div className="mt-3">{rights.box}</div>}
      {progress && (
        <div role="status" className="mt-4">
          <p className="text-xs font-semibold text-[var(--color-ns-text)]">{progress.stage} {Math.round(progress.percent)}%</p>
          <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-[var(--color-ns-border)]">
            <div className="h-full rounded-full bg-[var(--color-ns-purple)] transition-[width]" style={{ width: `${Math.max(3, progress.percent)}%` }} />
          </div>
          <p className="mt-1.5 text-[0.6875rem] text-[var(--color-ns-muted)]">You can keep playing the song, or open other pages, while this runs.</p>
        </div>
      )}
      {error && <p role="alert" className="mt-3 text-sm font-medium text-[var(--color-ns-red)]">{error}</p>}
      {notes && (notes.fullBand || notes.singing) && (
        <p role="note" className="mt-3 rounded-xl border border-[var(--color-ns-amber)]/40 bg-[var(--color-ns-amber)]/10 px-3.5 py-2.5 text-xs text-[var(--color-ns-text)]">
          {notes.fullBand ? (
            <><strong>This sounds like a full band.</strong> Notes from the other instruments may be mixed in, so many of these can be wrong.</>
          ) : (
            <><strong>Someone is singing here.</strong> Some notes of the voice may be mixed in with the guitar.</>
          )}
        </p>
      )}
      {notes && open && (
        <Strip shown={shown} model={notes.model} shift={shift} capo={capo} clock={clock} canPlay={canPlay} onCorrect={correct} onUndo={history.length ? undo : null} />
      )}
    </section>
  );
}

const isWeak = (n: PlayedNote) => n.velocity < WEAK && !n.edited;

function Strip({ shown, model, shift, capo, clock, canPlay, onCorrect, onUndo }: {
  shown: AnalysisResult; model: SheetModel; shift: number; capo: number; clock: PlaybackClock; canPlay: boolean;
  onCorrect: (m: SheetModel) => void; onUndo: (() => void) | null;
}) {
  const [as, setAs] = useState<"tab" | "names">("tab");
  const [zoom, setZoom] = useState(2);
  const [follow, setFollow] = useState(true);
  const [hideWeak, setHideWeak] = useState(true);
  const [neck, setNeck] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const [view, setView] = useState(600);
  /** Position in `columns` of the notes plucked last; -1 before the first and in a silence. */
  const [current, setCurrent] = useState(-1);
  const [upcoming, setUpcoming] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const line = useRef<HTMLDivElement>(null);
  const ownScroll = useRef(-1);
  const pps = ZOOMS[zoom];
  const anchor = Math.round(view * ANCHOR);
  const notation = useNotation(shown.key);
  const simple = useSimpleChords();
  const all = useMemo(() => playedNotes(model, shift), [model, shift]);
  const played = useMemo(() => (hideWeak ? all.filter((n) => !isWeak(n)) : all), [all, hideWeak]);
  const weakCount = all.filter(isWeak).length;
  const nameOf = useCallback((n: PlayedNote) => notation.chord(NAMES[n.midi % 12]), [notation]);
  const textOf = useCallback((n: PlayedNote) => (as === "tab" ? String(n.fret) : nameOf(n)), [as, nameOf]);

  const chords = useMemo(() => {
    const runs = sameLookRuns(shown.chordTimeline, simple);
    return shown.chordTimeline
      .map((c, i) => {
        const p = chordParts(c.chord, simple);
        const carriesOn = runs[i] !== i;
        const text = `${carriesOn ? "" : `${c.added ? "+" : ""}${notation.chord(p.name)}`}${p.bass ? ` ${bassText(notation.chord(p.bass))}` : ""}`.trim();
        return { start: c.start, end: c.end, text };
      })
      .filter((c) => c.text);
  }, [shown.chordTimeline, simple, notation]);
  const bars = useMemo(() => {
    const t = shown.chordTimeline;
    if (!t.length || shown.timeSignatureStatus === "unavailable") return [];
    return barStarts(shown, t[0].start, t[t.length - 1].end).starts;
  }, [shown]);
  const length = Math.max(shown.durationSeconds || 0, played[played.length - 1]?.end ?? 0);
  const layout = useMemo(() => layoutTab(played, textOf, chords, bars, length, pps), [played, textOf, chords, bars, length, pps]);
  /** Notes plucked together, in time order. */
  const columns = useMemo(() => {
    const out: PlayedNote[][] = [];
    for (const n of played) {
      const last = out[out.length - 1];
      if (last && n.start - last[0].start <= TOGETHER_S) last.push(n);
      else out.push([n]);
    }
    return out;
  }, [played]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setView(el.clientWidth || 600);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  /** The play line stands still while the notes follow the song; scrolled away, it goes with its moment. */
  const placeLine = useCallback((t: number) => {
    if (!box.current || !line.current) return;
    const off = layout.x(t) - box.current.scrollLeft;
    const at = anchor + (Math.abs(off) < 1.5 ? 0 : off);
    line.current.style.transform = `translateX(${at}px)`;
    line.current.style.visibility = at < 0 || at > view ? "hidden" : "visible";
  }, [layout, anchor, view]);

  // The audio element is the only clock, so a loop, a slower speed or a jump needs nothing special here.
  useEffect(() => {
    const update = (t: number) => {
      const el = box.current;
      if (follow && el) {
        el.scrollLeft = layout.x(t); // the space before the first note is as wide as the line's place
        ownScroll.current = el.scrollLeft;
        setPage(Math.floor(el.scrollLeft / PAGE_PX));
      }
      placeLine(t);
      let [lo, hi] = [0, columns.length];
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (columns[mid][0].start <= t + 0.005) lo = mid + 1;
        else hi = mid;
      }
      setUpcoming(lo);
      setCurrent(canPlay && lo > 0 && columns[lo - 1].some((n) => t < n.end) ? lo - 1 : -1);
    };
    update(clock.getCurrentTime());
    return clock.subscribe(update);
  }, [clock, follow, layout, placeLine, columns, canPlay]);

  const onScroll = () => {
    const el = box.current;
    if (!el) return;
    setPage(Math.floor(el.scrollLeft / PAGE_PX));
    if (follow && clock.isPlaying && Math.abs(el.scrollLeft - ownScroll.current) > 2) setFollow(false);
    placeLine(clock.getCurrentTime());
  };

  const left = page * PAGE_PX - MARGIN_PX - anchor;
  const right = page * PAGE_PX + PAGE_PX + MARGIN_PX + view;
  const near = (x: number) => x >= left && x <= right;
  const now = useMemo(() => new Set((columns[current] ?? []).map((n) => n.index)), [columns, current]);
  const chosen = played.find((n) => n.index === picked) ?? null;
  const phrase = useMemo(() => new Set(picked === null ? [] : phraseAround(played, picked, bars, shown.bpm)), [played, picked, bars, shown.bpm]);
  const lower = useMemo(() => movePhrase(model, played, [...phrase], -1), [model, played, phrase]);
  const higher = useMemo(() => movePhrase(model, played, [...phrase], 1), [model, played, phrase]);
  const y = (string: number) => CHORD_ROW + (string - 1) * ROW + ROW / 2;
  const highest = useMemo(() => all.reduce((a, n) => Math.max(a, n.fret), 0), [all]);

  const tap = (n: PlayedNote) => {
    if (n.index === picked) return setPicked(null);
    setPicked(n.index);
    if (!canPlay) return;
    setFollow(true);
    clock.seek(n.start + 0.01);
  };

  return (
    <div className="mt-4">
      <div className="flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Show notes as" className="flex rounded-lg border border-[var(--color-ns-border)] p-0.5">
          {([["tab", "TAB (one way to play it)"], ["names", "Note names"]] as const).map(([id, label]) => (
            <button key={id} type="button" aria-pressed={as === id} onClick={() => setAs(id)}
              className={`rounded-md px-3 py-1 text-xs font-semibold ${as === id ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"}`}>
              {label}
            </button>
          ))}
        </div>
        <button type="button" className={small} aria-label="Zoom out notes" disabled={zoom === 0} onClick={() => setZoom(zoom - 1)}>−</button>
        <button type="button" className={small} aria-label="Zoom in notes" disabled={zoom === ZOOMS.length - 1} onClick={() => setZoom(zoom + 1)}>+</button>
        <button type="button" className={small} aria-pressed={neck} onClick={() => setNeck(!neck)}>{neck ? "Hide guitar neck" : "Show guitar neck"}</button>
        {!follow && canPlay && <button type="button" className={small} onClick={() => setFollow(true)}>Follow playback</button>}
        {onUndo && <button type="button" className={small} onClick={onUndo}>Undo</button>}
        {weakCount > 0 && <button type="button" className={small} aria-pressed={hideWeak} onClick={() => setHideWeak(!hideWeak)}>{hideWeak ? "Show faded notes" : "Hide faded notes"}</button>}
        <span className="ml-auto text-[0.6875rem] text-[var(--color-ns-muted)]">
          {all.length - weakCount} notes{weakCount ? ` and ${weakCount} faded${hideWeak ? " (hidden)" : ""}` : ""}{capo ? ` · frets counted from the capo on ${capo}` : ""}
        </span>
      </div>

      <div className="relative mt-3 flex overflow-hidden rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)]">
        <div aria-hidden="true" className="relative w-7 shrink-0 border-r border-[var(--color-ns-border-strong)]" style={{ height: HEIGHT }}>
          {STRINGS.map((s) => (
            <span key={s} className="absolute left-0 w-full text-center font-mono text-[13px] font-bold leading-[26px] text-[var(--color-ns-muted)]" style={{ top: y(s) - ROW / 2 }}>{LETTERS[s - 1]}</span>
          ))}
        </div>
        <div className="relative min-w-0 flex-1">
          {canPlay && <div ref={line} aria-hidden="true" data-testid="play-line" className="pointer-events-none absolute left-0 top-0 w-0.5 bg-[var(--color-ns-red)]" style={{ height: HEIGHT }} />}
          <div ref={box} onScroll={onScroll} data-testid="tab-scroll" className="relative overflow-x-auto overscroll-x-contain">
            <div className="relative" style={{ width: Math.ceil(layout.width) + view, height: HEIGHT }}>
              {STRINGS.map((s) => (
                <div key={s} className="absolute left-0 h-0 w-full border-t border-dashed border-[var(--color-ns-border-bright)]" style={{ top: y(s) }} />
              ))}
              {layout.bars.filter(near).map((x) => (
                <div key={x} data-testid="bar-line" className="absolute w-px bg-[var(--color-ns-muted)]" style={{ left: anchor + x, top: y(1), height: ROW * 5 }} />
              ))}
              {chords.map((c) => ({ ...c, x: layout.x(c.start) })).filter((c) => near(c.x)).map((c) => (
                <span key={c.start} className="absolute top-2 whitespace-nowrap text-[13px] font-bold text-[var(--color-ns-text)]" style={{ left: anchor + c.x - 5 }}>{c.text}</span>
              ))}
              {played.map((n) => ({ n, x: layout.column.get(n.index) ?? 0 })).filter(({ x }) => near(x)).map(({ n, x }) => {
                const weak = isWeak(n);
                const on = now.has(n.index);
                const text = textOf(n);
                const width = text.length * 9.2 + 6;
                return (
                  <button key={n.index} type="button" onClick={() => tap(n)}
                    aria-pressed={n.index === picked}
                    aria-label={`${nameOf(n)}, string ${n.string}, fret ${n.fret}, at ${formatTime(n.start)}, ${n.thumb ? "thumb" : "melody"}${weak ? ", not sure" : ""}`}
                    aria-current={on ? "true" : undefined}
                    className="absolute flex items-center justify-center rounded focus-visible:outline-2 focus-visible:outline-[var(--color-ns-text)]"
                    style={{ left: anchor + x - width / 2, top: y(n.string) - ROW / 2 + 2, width, height: ROW - 4, opacity: weak && !on ? 0.45 : 1 }}>
                    <span className="flex h-[19px] w-full items-center justify-center rounded font-mono text-[15px] font-bold leading-none"
                      style={{
                        background: on ? "var(--color-ns-purple)" : "var(--color-ns-bg)",
                        color: on ? "#fff" : n.thumb ? "var(--color-ns-purple-light)" : "var(--color-ns-text)",
                        boxShadow: n.index === picked ? "0 0 0 2px var(--color-ns-text)" : phrase.has(n.index) ? "0 2px 0 0 var(--color-ns-purple-light)" : undefined,
                      }}>
                      {text}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {neck && <GuitarNeck now={columns[current] ?? []} next={columns.slice(upcoming, upcoming + NEXT_COLUMNS).flat()} highest={highest} capo={capo} />}

      {chosen && (
        <div role="group" aria-label="Correct this note" className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] p-3">
          <span className="mr-1 text-xs text-[var(--color-ns-text)]">
            <strong>{nameOf(chosen)}</strong> · string {chosen.string}, fret {chosen.fret} · {formatTime(chosen.start)}
          </span>
          <button type="button" className={small} onClick={() => onCorrect(moveFret(model, chosen.index, -1))}>Fret down</button>
          <button type="button" className={small} onClick={() => onCorrect(moveFret(model, chosen.index, 1))}>Fret up</button>
          <button type="button" className={small} onClick={() => onCorrect(moveString(model, chosen.index, -1))}>Thinner string</button>
          <button type="button" className={small} onClick={() => onCorrect(moveString(model, chosen.index, 1))}>Thicker string</button>
          {canPlay && <button type="button" className={small} onClick={() => clock.playFrom(Math.max(0, chosen.start - 0.05))}>Play from here</button>}
          <button type="button" className={`${small} text-[var(--color-ns-red)]`} onClick={() => (setPicked(null), onCorrect(removeNote(model, chosen.index)))}>Delete note</button>
          <div role="group" aria-label="Move this phrase" className="flex w-full flex-wrap items-center gap-2 border-t border-[var(--color-ns-border)] pt-2">
            <span className="mr-1 text-xs text-[var(--color-ns-muted)]">The underlined phrase ({phrase.size} {phrase.size === 1 ? "note" : "notes"}), same notes:</span>
            <button type="button" className={small} disabled={!lower} title={lower ? undefined : "There is no lower place for these notes"} onClick={() => lower && onCorrect(lower)}>Lower on the neck</button>
            <button type="button" className={small} disabled={!higher} title={higher ? undefined : "There is no higher place for these notes"} onClick={() => higher && onCorrect(higher)}>Higher on the neck</button>
          </div>
        </div>
      )}

      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-[0.6875rem] text-[var(--color-ns-muted)]">
        <span className="font-bold text-[var(--color-ns-text)]">Melody</span>
        <span><span className="font-bold text-[var(--color-ns-purple-light)]">Bass</span>, played by the thumb (a guess from the string)</span>
        {!hideWeak && <span>Faded: not sure, often not a real note</span>}
        <span>Numbers are frets, 0 is an open string. Top line = thin E. Tap a number to go there, and to correct or move it. The Sheet page shows these same notes.</span>
      </div>
    </div>
  );
}
