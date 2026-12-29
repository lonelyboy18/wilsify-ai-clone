/**
 * Live Timeline: chords, strums, key and per-instrument note placement for a file, a link, the
 * microphone or a browser tab, on one scrolling canvas.
 *
 * Files and links: the first 15 s of analysis arrives with the upload response (play right
 * away), the rest streams in over Server-Sent Events. The <audio> element is the clock.
 * Live: audio goes to /ws/live-analyze; ~25 frames a second come back. The AudioContext
 * clock is the timeline's clock (frame times are seconds of audio sent).
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { ErrorBanner } from "../components/ErrorBanner";
import { TimelineCanvas } from "../components/timeline/TimelineCanvas";
import { usePublicConfig } from "../lib/publicMode";
import { useRights } from "../components/RightsCheck";
import { MyUploads } from "../components/MyUploads";
import { InputBar, InstrumentSwitcher, Legend, LiveHud } from "../components/timeline/TimelineControls";
import type { InputKind } from "../components/timeline/TimelineControls";
import { followTimelineJob, resolvePlaybackUrl, startFileTimeline, startUrlTimeline } from "../lib/timeline/api";
import { LiveCaptureError, LiveConnection } from "../lib/timeline/liveCapture";
import {
  applyChunk,
  applyComplete,
  applyLiveFrame,
  applyLyrics,
  chordAtTime,
  emptyTimeline,
  keySegmentAt,
  lyricLineAt,
  strumNear,
} from "../lib/timeline/model";
import type { TimelineState } from "../lib/timeline/model";
import type { InstrumentId, InstrumentView, LyricWord, StrumInfo, TimelineEvent } from "../lib/timeline/types";

const HUD_REFRESH_MS = 100;
const MODULATION_HIGHLIGHT_SECONDS = 4;

interface HudSnapshot {
  keyName: string | null;
  keyHint: string | null;
  modulated: boolean;
  chord: string | null;
  passing: boolean;
  passingFunction: string | null;
  capoChord: string | null;
  strum: (StrumInfo & { time: number }) | null;
  bpm: number | null;
  meter: string | null;
  capo: number | null;
  capoKey: string | null;
  tuningHz: number | null;
  levelDb: number | null;
  hasTimeline: boolean;
  keyFromChords: boolean;
  lyricLine: LyricWord[];
  lyricCurrent: number;
}

const EMPTY_HUD: HudSnapshot = {
  keyName: null,
  keyHint: null,
  modulated: false,
  chord: null,
  passing: false,
  passingFunction: null,
  capoChord: null,
  strum: null,
  bpm: null,
  meter: null,
  capo: null,
  capoKey: null,
  tuningHz: null,
  levelDb: null,
  hasTimeline: false,
  keyFromChords: false,
  lyricLine: [],
  lyricCurrent: -1,
};

/** What the HUD shows at `now`: from the live state, or from the analysed song at the playhead. */
function snapshot(s: TimelineState, now: number, isLive: boolean): HudSnapshot {
  const segment = keySegmentAt(s.keySegments, now);
  const chord = isLive ? s.liveChord : chordAtTime(s.slices, now);
  const strumSlice = strumNear(s.slices, isLive ? s.analysedUntil : now, isLive ? 0.5 : 0.25);
  return {
    keyName: isLive ? s.liveKey : (segment?.key ?? null),
    keyHint: segment?.mode_hint ?? null,
    modulated: isLive
      ? s.modulationAt !== null && s.analysedUntil - s.modulationAt < MODULATION_HIGHLIGHT_SECONDS
      : !!segment?.is_modulation && now - segment.start < MODULATION_HIGHLIGHT_SECONDS,
    chord: chord?.symbol ?? null,
    passing: !!chord?.is_passing,
    passingFunction: chord?.passing_function ?? null,
    capoChord: !isLive && s.capo && s.capo.recommended_capo > 0 ? (chord?.capo_chord_symbol ?? null) : null,
    strum: strumSlice?.strum ? { ...strumSlice.strum, time: strumSlice.time } : null,
    bpm: s.bpm,
    meter: s.meter,
    capo: isLive ? null : (s.capo?.recommended_capo ?? null),
    capoKey: isLive ? null : (s.capo?.shapes_key ?? null),
    tuningHz: s.tuningHz,
    levelDb: s.levelDb,
    hasTimeline: s.slices.length > 0,
    keyFromChords: s.keySegments.some((k) => k.key_source === "chords"),
    ...(() => {
      const line = isLive ? { words: [], current: -1 } : lyricLineAt(s.lyrics, now);
      return { lyricLine: line.words, lyricCurrent: line.current };
    })(),
  };
}

export function Timeline() {
  const [view, setView] = useState<InstrumentView>("guitar");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [live, setLive] = useState<InputKind | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [title, setTitle] = useState<string | null>(null);
  const [beats, setBeats] = useState<number[]>([]);
  const [hud, setHud] = useState<HudSnapshot>(EMPTY_HUD);
  const [withLyrics, setWithLyrics] = useState(false);
  const { links, lyrics, tabAudio } = usePublicConfig();
  const rights = useRights(busy);
  const chooseFile = (file: File) => {
    if (!rights.ok) return setError("Tick \u201cI have the right to use this file\u201d first.");
    rights.reset(); // the next file needs its own tick
    void onFile(file);
  };

  const stateRef = useRef<TimelineState>(emptyTimeline());
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const liveRef = useRef<LiveConnection | null>(null);
  const liveClock = useRef<{ ctx: AudioContext; t0: number } | null>(null);
  const unsubscribe = useRef<(() => void) | null>(null);
  const objectUrl = useRef<string | null>(null);

  const getNow = useCallback(() => {
    if (liveClock.current) return Math.max(0, liveClock.current.ctx.currentTime - liveClock.current.t0);
    return audioRef.current?.currentTime ?? 0;
  }, []);
  const getState = useCallback(() => stateRef.current, []);

  // The HUD is a snapshot taken ~10 times a second (refs are read here, never during render);
  // the canvas reads the refs itself every animation frame.
  useEffect(() => {
    const id = setInterval(() => setHud(snapshot(stateRef.current, getNow(), liveRef.current !== null)), HUD_REFRESH_MS);
    return () => clearInterval(id);
  }, [getNow]);

  const reset = useCallback(() => {
    unsubscribe.current?.();
    unsubscribe.current = null;
    liveRef.current?.stop();
    liveRef.current = null;
    liveClock.current = null;
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = null;
    stateRef.current = emptyTimeline();
    setMediaUrl(null);
    setTitle(null);
    setBeats([]);
    setError(null);
    setStatus(null);
    setLive(null);
  }, []);

  useEffect(() => reset, [reset]);

  const onJobEvent = useCallback((e: TimelineEvent) => {
    if (e.type === "chunk") {
      stateRef.current = applyChunk(stateRef.current, e);
      setStatus(e.is_last ? "Finishing…" : `Analysed ${Math.round(e.end)} s of ${Math.round(e.metadata.duration)} s…`);
    } else if (e.type === "lyrics") {
      stateRef.current = applyLyrics(stateRef.current, e);
      if (e.status !== "ok") setStatus(e.message ?? (e.status === "no_vocals" ? "No vocals found for lyrics." : "Lyrics unavailable."));
    } else if (e.type === "complete") {
      stateRef.current = applyComplete(stateRef.current, e);
      setBeats(e.beats);
      setStatus(null);
      setBusy(false);
    } else if (e.type === "media") {
      setMediaUrl(resolvePlaybackUrl(e.playback_url));
      setTitle(e.title);
      setStatus("Analysing the first 15 seconds…");
    } else if (e.type === "error") {
      setError(e.message);
      setStatus(null);
      setBusy(false);
    }
  }, []);

  const onFile = useCallback(
    async (file: File) => {
      reset();
      setBusy(true);
      setTitle(file.name);
      objectUrl.current = URL.createObjectURL(file);
      setMediaUrl(objectUrl.current);
      setStatus("Analysing the first 15 seconds…");
      try {
        const job = await startFileTimeline(file, undefined, withLyrics);
        stateRef.current = applyChunk(stateRef.current, job.first_chunk);
        if (!job.first_chunk.is_last) setStatus(`Ready to play · analysing the rest (${Math.round(job.first_chunk.end)} s done)…`);
        // Event 0 (the first chunk) came with the response; follow from event 1.
        unsubscribe.current = followTimelineJob(job.job_id, 1, onJobEvent);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not analyse that file.");
        setStatus(null);
        setBusy(false);
      }
    },
    [onJobEvent, reset, withLyrics],
  );

  const onUrl = useCallback(
    async (url: string) => {
      reset();
      setBusy(true);
      setStatus("Downloading…");
      try {
        const job = await startUrlTimeline(url, undefined, withLyrics);
        unsubscribe.current = followTimelineJob(job.job_id, 0, onJobEvent);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Could not start analysing that link.");
        setStatus(null);
        setBusy(false);
      }
    },
    [onJobEvent, reset, withLyrics],
  );

  const liveInstrument: InstrumentId = view === "all" ? "guitar" : view;

  const onLive = useCallback(
    async (source: "microphone" | "browser_tab") => {
      reset();
      setLive(source);
      setStatus(source === "microphone" ? "Opening the microphone…" : "Choose a tab and tick “Share tab audio”…");
      const conn = new LiveConnection(source, liveInstrument, {
        onReady: () => {
          const ctx = conn.audioContext;
          if (ctx) liveClock.current = { ctx, t0: ctx.currentTime };
          setStatus("Listening…");
        },
        onFrame: (frame) => {
          stateRef.current = applyLiveFrame(stateRef.current, frame, liveInstrument);
        },
        onError: (message) => setError(message),
        onClose: () => {
          setLive(null);
          setStatus(null);
        },
      });
      liveRef.current = conn;
      try {
        await conn.start();
      } catch (e) {
        setError(e instanceof LiveCaptureError ? e.message : "Could not start live analysis.");
        conn.stop();
        liveRef.current = null;
        setLive(null);
        setStatus(null);
      }
    },
    [liveInstrument, reset],
  );

  const stopLive = useCallback(() => {
    liveRef.current?.stop();
    liveRef.current = null;
    setLive(null);
    setStatus(null);
  }, []);

  const isLive = live !== null;
  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-4 p-4 md:p-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-heading text-2xl font-bold text-[var(--color-ns-text)]">Live Timeline</h1>
          <p className="mt-1 text-sm text-[var(--color-ns-muted)]">
            Chords, strums and every note on guitar, bass, ukulele or piano, scrolling in time with the music.
          </p>
        </div>
        <InstrumentSwitcher value={view} onChange={setView} />
      </header>

      <InputBar busy={busy} live={live} onLive={onLive} onStopLive={stopLive} onUrl={onUrl} onFile={chooseFile} links={links} tabAudio={tabAudio} filesReady={rights.ok} />
      {rights.box}
      {lyrics && <label className="inline-flex w-fit items-center gap-2 text-xs text-[var(--color-ns-muted)]">
        <input type="checkbox" checked={withLyrics} disabled={busy} onChange={(e) => setWithLyrics(e.target.checked)} />
        Also transcribe lyrics for files and links (slower: separates the vocals first)
      </label>}
      <MyUploads />

      {error && <ErrorBanner title="Timeline" message={error} actionLabel="Dismiss" onAction={() => setError(null)} />}
      {status && (
        <p role="status" className="text-xs text-[var(--color-ns-muted)]">
          {status}
        </p>
      )}
      {isLive && view === "all" && (
        <p className="text-xs text-[var(--color-ns-muted)]">Live notes are placed on guitar; pick one instrument before starting to map them there.</p>
      )}

      <LiveHud
        keyName={hud.keyName}
        keyHint={isLive ? null : hud.keyHint}
        modulated={hud.modulated}
        chord={hud.chord}
        passing={hud.passing}
        passingFunction={hud.passingFunction}
        capoChord={hud.capoChord}
        capo={hud.capo}
        capoKey={hud.capoKey}
        meter={hud.meter}
        strum={hud.strum}
        bpm={hud.bpm}
        tuningHz={hud.tuningHz}
        levelDb={isLive ? hud.levelDb : undefined}
      />

      {hud.hasTimeline || isLive ? (
        <TimelineCanvas getNow={getNow} getState={getState} view={view} mode={isLive ? "live" : "playback"} beats={beats} height={view === "all" ? 620 : 380} />
      ) : (
        <div className="grid h-[300px] place-items-center rounded-2xl border border-dashed border-[var(--color-ns-border-strong)] text-sm text-[var(--color-ns-muted)]">
          Pick a source above: the timeline starts scrolling as soon as the first notes are found.
        </div>
      )}

      {hud.lyricLine.length > 0 && (
        <p className="text-center font-heading text-lg text-[var(--color-ns-muted)]" aria-label="Lyrics" aria-live="off">
          {hud.lyricLine.map((w, i) => (
            <span key={`${w.start}-${i}`} className={i === hud.lyricCurrent ? "font-bold text-[var(--color-ns-text)]" : undefined}>
              {i > 0 ? " " : ""}
              {w.word}
            </span>
          ))}
        </p>
      )}

      {mediaUrl && !isLive && (
        <div className="flex flex-col gap-1">
          {title && <p className="truncate text-xs font-semibold text-[var(--color-ns-text)]">{title}</p>}
          <audio ref={audioRef} src={mediaUrl} controls preload="auto" className="w-full" aria-label="Song playback" />
        </div>
      )}

      <Legend />
      {hud.keyFromChords && <p className="text-[11px] text-[var(--color-ns-muted)]">Key refined from the chord progression (relative major / minor).</p>}
    </div>
  );
}
