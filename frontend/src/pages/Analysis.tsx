import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useMvp } from "../lib/MvpContext";
import { usePublicConfig } from "../lib/publicMode";
import { useSignedAudio } from "../lib/useSignedAudio";
import { useRights } from "../components/RightsCheck";
import { MyUploads } from "../components/MyUploads";
import { FingerNotes } from "../components/analysis/FingerNotes";
import { exportMidi, exportPdf, pitchShiftAudio, resolveServerAudioUrl } from "../lib/api";
import type { AnalysisResult } from "../lib/api";
import { scaleName } from "../lib/chordSync";
import { useNotation } from "../lib/useNotation";
import { useSettings } from "../lib/settings/settingsContext";
import { LiveChordSync } from "../components/analysis/LiveChordSync";
import { AnalysisNavSwitcher } from "../components/analysis/AnalysisNavSwitcher";
import { InstrumentVoicings } from "../components/analysis/InstrumentVoicings";
import { TransposePanel } from "../components/analysis/TransposePanel";
import {
  capoSuggestions,
  shapeShift,
  soundingShift,
  transposeAnalysis,
  transposeChord,
  transposeKey,
  NO_TRANSPOSE,
  type TransposeSettings,
} from "../lib/transpose";
import { saveToLibrary, isSaved, resolveLibrarySong, updateLibrarySongState } from "../lib/library";
import { sheetPath } from "../lib/song/sheetData";
import {
  DEFAULT_DIFFICULTY_BADGE,
  DIFFICULTY_BADGES,
  describeKeyConfidence,
  engineDisplayName,
} from "../lib/analysisDisplay";
import { buildLeadSheet } from "../lib/leadSheet";
import { applyChordView } from "../lib/chordViews";
import { useChordView } from "../lib/useChordView";
import { useSimpleChords, withHeardBass } from "../lib/simpleChords";
import { ChordViewSwitch } from "../components/analysis/ChordViewSwitch";
import { MeterCard, TempoCard } from "../components/analysis/RhythmCards";
import { SectionBoundary } from "../components/analysis/SectionBoundary";
import { ChordSheetPreview } from "../components/analysis/ChordSheetPreview";
import { ChordCorrections } from "../components/song/ChordCorrections";
import { useCorrections } from "../lib/song/corrections";

/** A detected capo is applied by default only when the analysis is at least this sure. */
const CAPO_AUTO_MIN_CONFIDENCE = 0.4;

export function Analysis() {
  const { analysis, libraryId, fileName, audioUrl: sessionAudioUrl, isSampleAudio, setAnalysis, setSong, attachAudioFile } = useMvp();
  // The server's normalized WAV copy: a fallback when the browser can't play
  // the session file, and the source when there is no session file (page
  // refresh, Library) while the server copy is still around.
  const serverCopy = resolveServerAudioUrl(analysis?.audioUrl);
  const { url: serverAudioUrl, renew: renewAudio } = useSignedAudio(serverCopy);
  const { lyrics } = usePublicConfig();
  const rights = useRights();
  const audioUrl = sessionAudioUrl ?? serverAudioUrl;
  const reattachInputRef = useRef<HTMLInputElement>(null);
  const [exporting, setExporting] = useState<"midi" | "pdf" | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [midiIdeas, setMidiIdeas] = useState(false);
  const [pdfLight, setPdfLight] = useState(false);
  const [savedToLibrary, setSavedToLibrary] = useState(false);
  // The chord sounding now (from the playback clock) and the one the user picked.
  const [playingChord, setPlayingChord] = useState<string | null>(null);
  const [selectedChord, setSelectedChord] = useState<string | null>(null);

  // Transpose / capo. `transpose.audio` is the shift of the audio actually
  // playing; a requested change waits in `audioPending` until the server
  // returns the re-pitched file, so chords and sound never disagree.
  const { settings } = useSettings();
  const displayName = fileName ?? analysis?.fileName ?? "Analyzed Track";
  const [transpose, setTranspose] = useState<TransposeSettings>(() => {
    const saved = libraryId ? resolveLibrarySong(libraryId) : null;
    if (saved && (saved.transpose !== undefined || saved.capo !== undefined)) {
      return {
        ...NO_TRANSPOSE,
        chordsOnly: saved.transpose ?? 0,
        capo: saved.capo ?? 0,
      };
    }
    if (analysis?.capo?.detected && analysis.capo.fret > 0 && analysis.capo.confidence >= CAPO_AUTO_MIN_CONFIDENCE) {
      return { ...NO_TRANSPOSE, capo: analysis.capo.fret };
    }
    if (!analysis || settings.display.capo !== "easiest") return NO_TRANSPOSE;
    const [best] = capoSuggestions(analysis, 0);
    const none = capoSuggestions(analysis, 0, 8).find((s) => s.capo === 0);
    return best && best.capo > 0 && best.openShare > (none?.openShare ?? 0) ? { ...NO_TRANSPOSE, capo: best.capo } : NO_TRANSPOSE;
  });
  const notation = useNotation(analysis?.key ?? "");
  const displayKey = notation.key;
  const [shiftedUrls, setShiftedUrls] = useState<Record<number, string>>({});
  const [audioPending, setAudioPending] = useState<number | null>(null);
  const [audioError, setAudioError] = useState<string | null>(null);
  // How far the recording of this saved song was moved, until that has been done again (0 when there is nothing to do).
  const [savedShift, setSavedShift] = useState(() => (libraryId ? resolveLibrarySong(libraryId)?.audioShift ?? 0 : 0));
  const libraryRef = useRef(libraryId);
  const shiftRequest = useRef<{ id: number; abort: AbortController | null }>({ id: 0, abort: null });
  const createdUrls = useRef<string[]>([]);

  useEffect(() => {
    libraryRef.current = libraryId;
    setSavedToLibrary(Boolean(libraryId && isSaved(libraryId)));
  }, [libraryId, analysis]);

  useEffect(() => {
    const urls = createdUrls.current;
    const request = shiftRequest.current;
    return () => {
      request.abort?.abort();
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, []);

  const [chordView] = useChordView();
  // Shown and exported with the user's chord corrections. Saving and rhythm fixes keep using `analysis`, the original.
  const { corrected, edits, setEdits } = useCorrections(analysis, libraryId, displayName);
  const viewed = useMemo(() => (corrected ? applyChordView(corrected, chordView) : null), [corrected, chordView]);
  const shown = useMemo(() => (viewed ? transposeAnalysis(viewed, shapeShift(transpose)) : null), [viewed, transpose]);
  // What the player, timeline and chord cards draw. Exports, counts and capo advice keep using `viewed` and `shown`.
  const simpleNames = useSimpleChords();
  const onScreen = useMemo(
    () => (simpleNames && corrected && viewed ? transposeAnalysis(withHeardBass(viewed, corrected), shapeShift(transpose)) : shown),
    [simpleNames, corrected, viewed, shown, transpose],
  );
  const suggestions = useMemo(() => (viewed ? capoSuggestions(viewed, soundingShift(transpose)) : []), [viewed, transpose]);
  const playbackUrl = transpose.audio && shiftedUrls[transpose.audio] ? shiftedUrls[transpose.audio] : audioUrl;

  function handleTransposeChange(next: TransposeSettings) {
    setSelectedChord(null);
    setAudioError(null);
    const target = next.audio;
    // Capo / chords-only apply at once; the audio shift only once its audio is ready.
    setTranspose((t) => ({ ...next, audio: t.audio }));
    if (savedToLibrary || (libraryId && isSaved(libraryId))) {
      try {
        updateLibrarySongState(libraryId || displayName, {
          transpose: Math.max(-12, Math.min(12, Math.round(next.chordsOnly))),
          capo: Math.max(0, Math.min(7, Math.round(next.capo))),
        });
      } catch {
        // ignore out-of-range
      }
    }
    if (target === (audioPending ?? transpose.audio)) {
      // Without the recording, a new key for the chords replaces the saved one; together they would add up later.
      if (savedShift && !audioUrl && next.chordsOnly !== transpose.chordsOnly) forgetSavedShift();
      return;
    }
    setSavedShift(0);
    moveRecording(target);
  }

  /** Keeps the recording's shift with the song, once it is what you hear. */
  function rememberShift(audioShift: number) {
    const id = libraryRef.current;
    if (id && (resolveLibrarySong(id)?.audioShift ?? 0) !== audioShift) updateLibrarySongState(id, { audioShift });
  }

  function forgetSavedShift() {
    setSavedShift(0);
    setAudioError(null);
    rememberShift(0);
  }

  function moveRecording(target: number) {
    const request = shiftRequest.current;
    request.abort?.abort();
    request.abort = null;
    const id = ++request.id;

    if (target === 0 || shiftedUrls[target] || !audioUrl) {
      setAudioPending(null);
      if (target === 0 || shiftedUrls[target]) {
        setTranspose((t) => ({ ...t, audio: target }));
        rememberShift(target);
      }
      return;
    }

    const controller = new AbortController();
    request.abort = controller;
    setAudioPending(target);
    pitchShiftAudio(sessionAudioUrl ?? serverCopy ?? audioUrl, target, controller.signal)
      .then((blob) => {
        if (shiftRequest.current.id !== id) return;
        const url = URL.createObjectURL(blob);
        createdUrls.current.push(url);
        setShiftedUrls((m) => ({ ...m, [target]: url }));
        setTranspose((t) => ({ ...t, audio: target }));
        setAudioPending(null);
        setSavedShift(0);
        rememberShift(target);
      })
      .catch((err) => {
        if (shiftRequest.current.id !== id || controller.signal.aborted) return;
        setAudioError(err instanceof Error ? err.message : "Couldn't re-pitch the audio.");
        setAudioPending(null);
      });
  }

  // A saved song gets its key back as soon as its recording is there (it can also be added again later).
  useEffect(() => {
    if (!savedShift || !audioUrl) return;
    setAudioError(null);
    moveRecording(savedShift);
    // Only when the recording changes: a move that failed isn't tried again and again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioUrl]);

  // Unique chords in order of first appearance (in the currently shown key)
  const uniqueChords = useMemo(() => {
    if (!shown) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const c of shown.chordProgression) {
      if (!seen.has(c)) {
        seen.add(c);
        out.push(c);
      }
    }
    return out;
  }, [shown]);

  if (!analysis || !corrected || !shown || !onScreen) {
    return (
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 md:px-8 space-y-6">
        <AnalysisNavSwitcher />
        <div className="mx-auto flex min-h-[calc(100vh-220px)] max-w-xl flex-col items-center justify-center py-12 text-center">
          <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] text-[var(--color-ns-blue)] shadow-xl">
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M9 18V5l12-2v13" />
              <circle cx="6" cy="18" r="3" />
              <circle cx="18" cy="16" r="3" />
            </svg>
          </div>
          <h1 className="mt-6 font-heading text-2xl font-bold tracking-tight text-[var(--color-ns-text)] sm:text-3xl">
            No Song Analyzed Yet
          </h1>
          <p className="mt-3 text-sm leading-relaxed text-[var(--color-ns-muted)]">
            Upload an audio or video file, or try our built-in sample track in Studio to see key, BPM, harmonic progression, and instrument chord charts.
          </p>
          <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
            <Link to="/upload" className="btn-primary">
              Upload Audio File
            </Link>
            <Link to="/studio" className="btn-secondary">
              Return to Studio
            </Link>
            <button
              type="button"
              disabled
              title="Analyze or select a song first to open the Chord & Lyric Sheet"
              className="btn-secondary"
            >
              {lyrics ? "Open Chord & Lyric Sheet" : "Open Chord Sheet"}
            </button>
          </div>
        </div>
      </div>
    );
  }

  const isV2 = (analysis.analysisVersion ?? 1) >= 2;
  const keyConfidence = describeKeyConfidence(analysis);
  const diffInfo = analysis.difficulty
    ? DIFFICULTY_BADGES[analysis.difficulty.difficultyLabel] ?? DEFAULT_DIFFICULTY_BADGE
    : null;

  /** Tempo/meter picked by the user: update this song, and its Library copy if saved. */
  function applyRhythm(next: AnalysisResult) {
    setAnalysis(next);
    if (savedToLibrary && (libraryId || displayName)) {
      const targetRef = libraryId || displayName;
      if (isSaved(targetRef)) saveToLibrary(targetRef, next);
    }
  }

  function handleSaveToLibrary() {
    if (!analysis || savedToLibrary) return;
    const saved = saveToLibrary(libraryId || displayName, analysis, {
      transpose: transpose.chordsOnly,
      audioShift: transpose.audio,
      capo: transpose.capo,
    });
    setSavedToLibrary(true);
    setSong({
      libraryId: saved.id,
      fileName: displayName,
      fileSizeBytes: analysis.fileSizeBytes ?? 0,
      audioUrl: sessionAudioUrl,
      isSampleAudio,
    });
    setAnalysis(analysis);
  }

  async function handleExport(kind: "midi" | "pdf") {
    setExportError(null);
    setExporting(kind);
    try {
      if (kind === "midi") {
        // Idea chords weren't heard in the song. Without them, Feel is the Intermediate level, so no chord is cut short.
        const ideas = chordView === "feel" && midiIdeas;
        const played = chordView === "feel" && !ideas ? applyChordView(corrected!, "intermediate") : viewed!;
        const sounding = transposeAnalysis(played, soundingShift(transpose));
        const name = ideas ? `${displayName.replace(/\.[^.]+$/, "")} with ideas.mid` : displayName;
        // Chords keep their detected times; without a tempo the file just needs a nominal one.
        await exportMidi(sounding.chordProgression, analysis!.bpm > 0 ? analysis!.bpm : 120, name, sounding.chordTimeline, analysis!.durationSeconds);
      } else {
        await exportPdf(
          buildLeadSheet({
            analysis: viewed!,
            shown: shown!,
            transpose,
            title: displayName,
            theme: pdfLight ? "light" : "dark",
            display: {
              notation: { accidentals: settings.display.accidentals, notation: settings.display.notation },
              leftHanded: settings.display.leftHanded,
              showUncertain: settings.practice.showUncertain,
            },
          })
        );
      }
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(null);
    }
  }

  const wilsifyAi = analysis.wilsifyAi ?? analysis.wilsifyAiInsights;
  const engineName = engineDisplayName(analysis);
  const aiSummaryText = wilsifyAi?.aiSummary ?? analysis.aiSummary;
  const aiPatternText = wilsifyAi?.strummingOrPickingPattern ?? analysis.strummingOrPickingPattern;
  const aiCapoText = wilsifyAi?.capoRecommendation ?? analysis.capoRecommendation;
  const aiPlayingTips = Array.isArray(wilsifyAi?.playingTips)
    ? wilsifyAi.playingTips
    : Array.isArray(analysis.playingTips)
      ? analysis.playingTips
      : [];
  const fingerstyleNotes = Array.isArray(analysis.fingerstyleIntro?.notes) ? analysis.fingerstyleIntro.notes : [];

  return (
    <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 md:px-8 space-y-6">
      <AnalysisNavSwitcher />

      {analysis.engineFallback && (
        <p role="alert" className="rounded-xl border border-[var(--color-ns-amber)]/40 bg-[var(--color-ns-amber)]/10 px-4 py-3 text-sm text-[var(--color-ns-text)]">
          {analysis.engineWarning ?? "The basic engine was used for this song. Chords may be less accurate."}
        </p>
      )}

      {/* 1. TRACK HEADER */}
      <div className="flex flex-col justify-between gap-5 rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-5 sm:flex-row sm:items-center sm:p-6" style={{ boxShadow: "var(--shadow-card)" }}>
        <div className="flex min-w-0 flex-1 items-start gap-4">
          <div className="flex h-14 w-14 flex-shrink-0 items-center justify-center rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] text-[var(--color-ns-coral)] shadow-md">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M9 18V5l12-2v13" />
              <circle cx="6" cy="18" r="3" />
              <circle cx="18" cy="16" r="3" />
            </svg>
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center rounded-md border border-[var(--color-ns-blue)]/30 bg-[var(--color-ns-blue)]/10 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-[var(--color-ns-blue)]">
                Audio Analysis
              </span>
              {diffInfo && analysis.difficulty && (
                <span
                  className="inline-flex items-center rounded-md border px-2.5 py-0.5 text-[0.6875rem] font-semibold"
                  style={{
                    backgroundColor: diffInfo.bg,
                    color: diffInfo.text,
                    borderColor: diffInfo.border,
                  }}
                >
                  {analysis.difficulty.difficultyLabel} · {analysis.difficulty.difficultyScore}/100
                </span>
              )}
              {isSampleAudio && (
                <span className="inline-flex items-center rounded-md border border-[var(--color-ns-border)] bg-white/[0.04] px-2 py-0.5 text-[0.625rem] font-medium text-[var(--color-ns-muted)]">
                  Sample Clip
                </span>
              )}
            </div>
            <h1 className="mt-2 break-words font-heading text-xl font-bold tracking-tight text-[var(--color-ns-text)] sm:text-2xl md:text-3xl">
              {displayName}
            </h1>
            <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
              Processed in {analysis.processingSeconds}s · Key of {displayKey(analysis.key)} · {scaleName(analysis)}
            </p>
          </div>
        </div>

        {/* Action buttons: Practice track on top, two quick actions side by side */}
        <div className="grid w-full grid-cols-2 gap-2.5 sm:w-72 sm:flex-shrink-0">
          <Link to="/practice" className="btn-primary motion-press col-span-2">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
              <polygon points="6 4 19 12 6 20 6 4" />
            </svg>
            Practice Track
          </Link>
          <Link to={sheetPath(libraryId)} className="btn-secondary col-span-2">
            {lyrics ? "Open Chord & Lyric Sheet" : "Open Chord Sheet"}
          </Link>
          <button
            type="button"
            onClick={handleSaveToLibrary}
            disabled={savedToLibrary}
            aria-label={savedToLibrary ? "Saved in Library" : "Save to Library"}
            className={`btn-secondary px-3 text-[0.8125rem] ${
              savedToLibrary ? "!border-[var(--color-ns-mint)]/40 !bg-[var(--color-ns-mint)]/10 !text-[var(--color-ns-mint)] !opacity-100" : ""
            }`}
          >
            {savedToLibrary ? (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" className="motion-pop">
                <path d="M20 6L9 17l-5-5" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            ) : (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
                <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
            {savedToLibrary ? "Saved" : "Save"}
          </button>
          <Link to="/upload" className="btn-secondary px-3 text-[0.8125rem]" aria-label="Analyze another song">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
              <line x1="12" y1="5" x2="12" y2="19" />
              <line x1="5" y1="12" x2="19" y2="12" />
            </svg>
            New Song
          </Link>
        </div>
      </div>

      {/* Real vs Demo Banner */}
      {analysis.isDemo ? (
        <div className="flex items-start gap-3 rounded-xl border border-[var(--color-ns-amber)]/30 bg-[light-dark(#fff3d9,rgba(229,168,64,0.1))] px-4 py-3">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" className="mt-0.5 flex-shrink-0 text-[var(--color-ns-amber)]">
            <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="2" />
            <path d="M12 8v5M12 16h.01" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
          <p className="text-xs leading-relaxed text-[var(--color-ns-muted)] sm:text-[0.8125rem]">{analysis.demoNotice}</p>
        </div>
      ) : (
        <div className="flex items-start gap-3 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] px-4 py-3">
          <span className="mt-1.5 h-2 w-2 flex-shrink-0 rounded-full bg-[var(--color-ns-mint)]" aria-hidden="true" />
          <p className="text-xs leading-relaxed text-[var(--color-ns-muted)] sm:text-[0.8125rem]">
            {isV2 ? (
              <>
                <span className="font-semibold text-[var(--color-ns-text)]">Audio analysis complete</span> — key, tempo, beats, and {analysis.chordTimeline.length} chord changes detected from this
                recording. Uncertain chords are marked{" "}
                <span className="font-mono font-bold text-[var(--color-ns-text)]">?</span>.
              </>
            ) : (
              <>
                <span className="font-semibold text-[var(--color-ns-text)]">Audio analysis complete</span> — key, tempo, and chord transitions detected from actual audio. Saved with an earlier analysis
                version, so confidence and beat data aren't available for this track.
              </>
            )}
          </p>
        </div>
      )}

      {/* 2. KEY / BPM / TIME / DURATION STATS */}
      <div className="grid grid-cols-2 gap-3 sm:gap-4 md:grid-cols-4">
        <div className="rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-4 sm:p-5">
          <p className="text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">Detected Key</p>
          <p className="mt-2 font-heading text-2xl font-bold tabular-nums text-[var(--color-ns-purple-light)] sm:text-3xl">
            {displayKey(analysis.key)}
          </p>
          <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
            {scaleName(analysis)}
            {keyConfidence && <span className={keyConfidence.className}> · {keyConfidence.label}</span>}
          </p>
          {keyConfidence?.alternative && (
            <p className="mt-0.5 text-[0.6875rem] text-[var(--color-ns-dim)]">Could also be {displayKey(keyConfidence.alternative)}</p>
          )}
        </div>

        <TempoCard analysis={analysis} onChange={applyRhythm} />

        <MeterCard analysis={analysis} onChange={applyRhythm} />

        <div className="rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-4 sm:p-5">
          <p className="text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">Duration</p>
          <p className="mt-2 font-heading text-2xl font-bold tabular-nums text-[var(--color-ns-text)] sm:text-3xl">
            {analysis.duration}
          </p>
          <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
            {shown.chordTimeline.length} chord changes · {uniqueChords.length} unique
          </p>
        </div>
      </div>

      {/* TRANSPOSE & CAPO */}
      <TransposePanel
        settings={transpose}
        onChange={handleTransposeChange}
        originalKey={analysis.key}
        audioAvailable={Boolean(audioUrl)}
        audioPending={audioPending}
        audioError={audioError}
        suggestions={suggestions}
        detectedCapo={analysis.capo}
      />

      {savedShift !== 0 && (
        <div
          role="status"
          data-testid="saved-key-notice"
          className="mt-3 flex flex-col justify-between gap-3 rounded-xl border border-[var(--color-ns-amber)]/40 bg-[var(--color-ns-amber)]/10 px-4 py-3 text-sm text-[var(--color-ns-text)] sm:flex-row sm:items-center"
        >
          <p>
            You saved this song with its recording moved to {displayKey(transposeKey(analysis.key, savedShift))} (
            {savedShift > 0 ? "up" : "down"} {Math.abs(savedShift)}).{" "}
            {!audioUrl
              ? `The recording isn't available right now, so it hasn't been moved and the chords don't include that change. Add the audio file again to get it back.`
              : audioPending !== null
                ? "Moving it again now. Until it's ready, the recording and the chords stay where they were."
                : `That didn't work this time, so the recording and the chords haven't moved. ${audioError ?? ""}`}
          </p>
          <button type="button" onClick={() => (audioPending !== null ? handleTransposeChange({ ...transpose, audio: 0 }) : forgetSavedShift())} className="btn-secondary shrink-0 px-3 py-1.5 text-xs font-semibold">
            Keep the original key
          </button>
        </div>
      )}

      <ChordViewSwitch className="mt-6" timeline={shown.chordTimeline} songKey={shown.key} />

      {/* 3–4. PLAYER, NOW-PLAYING CHORD & CHORD TIMELINE (one shared playback clock) */}
      {!sessionAudioUrl && (
        <div className="mt-6 flex flex-col justify-between gap-3 rounded-xl border border-[var(--color-ns-amber)]/25 bg-[light-dark(#fff3d9,rgba(229,168,64,0.1))] px-4 py-3 sm:flex-row sm:items-center">
          <p className="text-xs text-[var(--color-ns-text)] sm:text-sm">
            {serverAudioUrl
              ? `Playing the server's temporary copy of this song. If playback stops working, re-attach your local audio file (${displayName}).`
              : `Your saved chord analysis is ready. Re-attach your local audio file (${displayName}) to play along with live chord sync.`}
          </p>
          <input
            ref={reattachInputRef}
            type="file"
            accept="audio/*,video/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) attachAudioFile(f);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => reattachInputRef.current?.click()}
            disabled={!rights.ok}
            className="btn-secondary shrink-0 px-3 py-1.5 text-xs font-semibold"
          >
            Re-attach audio file
          </button>
        </div>
      )}
      {!sessionAudioUrl && rights.box}
      <SectionBoundary label="player" resetKey={playbackUrl}>
        <LiveChordSync
          analysis={onScreen}
          audioUrl={playbackUrl}
          videoUrl={sessionAudioUrl}
          posterUrl={analysis.thumbnailUrl}
          // Only the unshifted audio has a server copy at the same pitch.
          fallbackUrl={playbackUrl === audioUrl ? serverAudioUrl : null}
          onPlaybackError={renewAudio}
          selectedChord={selectedChord}
          onActiveChordChange={setPlayingChord}
          onSelectChord={setSelectedChord}
        >
          {(clock, canPlay) => (
            <>
              <ChordCorrections className="mt-6" song={corrected} edits={edits} setEdits={setEdits} currentTime={clock.getCurrentTime} />
              <FingerNotes shown={onScreen} shift={shapeShift(transpose)} capo={transpose.capo} clock={clock} canPlay={canPlay} />
            </>
          )}
        </LiveChordSync>
      </SectionBoundary>

      <MyUploads className="mt-6" />

      {/* 4b. WILSIFY AI MUSICIAN'S BREAKDOWN CARD (Pillar 4) */}
      <SectionBoundary label="Wilsify AI breakdown" resetKey={analysis}>
      {(aiSummaryText || aiPatternText || aiCapoText || aiPlayingTips.length > 0) && (
        <div className="mt-6 rounded-2xl border border-[var(--color-ns-purple)]/35 bg-[var(--color-ns-card)] p-5 sm:p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="rounded-md border border-[var(--color-ns-purple)]/40 bg-[var(--color-ns-purple)]/15 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-[var(--color-ns-purple-light)]">
                ✨ Wilsify AI Musician&apos;s Breakdown
              </span>
              {wilsifyAi?.verifiedKey && (
                <span className="rounded-md border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-2.5 py-0.5 font-mono text-[0.6875rem] text-[var(--color-ns-muted)]">
                  Verified: {displayKey(wilsifyAi.verifiedKey)} · {wilsifyAi.verifiedTimeSignature || analysis.timeSignature}
                </span>
              )}
            </div>
            <span className="text-[0.6875rem] text-[var(--color-ns-muted)]">{engineName.startsWith("Wavo") ? `Powered by ${engineName}` : engineName}</span>
          </div>

          {aiSummaryText && (
            <p className="mt-3 text-xs sm:text-sm leading-relaxed text-[var(--color-ns-text)]">
              {aiSummaryText}
            </p>
          )}
          {edits.length > 0 && <p className="mt-2 text-xs text-[var(--color-ns-muted)]">Written before your chord corrections, so it may name the old chords.</p>}

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {aiPatternText && (
              <div className="rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] p-3.5">
                <p className="text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-cyan)]">
                  Strumming / Picking Pattern
                </p>
                <p className="mt-1.5 font-mono text-xs sm:text-sm font-semibold text-[var(--color-ns-text)]">
                  {aiPatternText}
                </p>
              </div>
            )}
            {aiCapoText && (
              <div className="rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] p-3.5">
                <p className="text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-mint)]">
                  Capo & Voicing Advice
                </p>
                <p className="mt-1.5 text-xs sm:text-sm text-[var(--color-ns-text)]">
                  {aiCapoText}
                </p>
              </div>
            )}
          </div>

          {aiPlayingTips.length > 0 && (
            <div className="mt-4 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-3.5">
              <p className="text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-amber)]">
                Actionable Playing Tips
              </p>
              <ul className="mt-2 space-y-1.5 text-xs text-[var(--color-ns-muted)]">
                {aiPlayingTips.map((tip, idx) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="mt-0.5 text-[var(--color-ns-purple-light)]">•</span>
                    <span>{tip}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      </SectionBoundary>

      {/* 5. INTERACTIVE INSTRUMENT VOICINGS */}
      <InstrumentVoicings
        chords={[...new Set(onScreen.chordProgression)]}
        songKey={shown.key}
        keyShift={soundingShift(transpose)}
        playingChord={playingChord}
        selectedChord={selectedChord}
        onSelectChord={setSelectedChord}
      />

      {/* 5b. FINGERSTYLE / PLUCKED INTRO TAB & DUAL-HAND FINGER GUIDE (Pillar 3) */}
      <SectionBoundary label="fingerstyle guide" resetKey={analysis}>
      {analysis.fingerstyleIntro?.detected && fingerstyleNotes.length > 0 && (
        <div className="mt-6 rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-5 sm:p-6">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-md border border-[var(--color-ns-purple)]/30 bg-[var(--color-ns-purple)]/10 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-[var(--color-ns-purple-light)]">
                  🎸 Fingerstyle Intro & Finger Guide
                </span>
                <span className="rounded-md border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-2.5 py-0.5 font-mono text-[0.6875rem] text-[var(--color-ns-muted)]">
                  {analysis.fingerstyleIntro.patternName}
                </span>
              </div>
              <h2 className="mt-2 font-heading text-lg font-bold text-[var(--color-ns-text)]">
                Plucked Intro Tab & Dual-Hand Finger Assignment
              </h2>
              <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">
                Exact guitar string, fret, Left-Hand fretting finger (1–4 / Open), and Right-Hand plucking finger (p–i–m–a) for the intro arpeggio ({Number(analysis.fingerstyleIntro.startTime ?? 0).toFixed(1)}s – {Number(analysis.fingerstyleIntro.endTime ?? 0).toFixed(1)}s).
              </p>
            </div>
          </div>

          {/* 6-String Tab Strip */}
          <div className="mt-4 overflow-x-auto rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-3.5 font-mono text-xs leading-relaxed text-[var(--color-ns-text)]">
            {[
              { s: 1, name: "e" },
              { s: 2, name: "B" },
              { s: 3, name: "G" },
              { s: 4, name: "D" },
              { s: 5, name: "A" },
              { s: 6, name: "E" },
            ].map(({ s, name }) => {
              const row = fingerstyleNotes
                .slice(0, 16)
                .map((n) => (n.string === s ? String(n.fret).padEnd(2, "-") : "--"))
                .join("-");
              return (
                <div key={s} className="whitespace-pre">
                  <span className="text-[var(--color-ns-muted)]">{name}</span> |-{row}-|
                </div>
              );
            })}
          </div>

          {/* Step-by-Step Note & Dual-Hand Finger Assignment Grid */}
          <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {fingerstyleNotes.slice(0, 12).map((n, idx) => {
              const isNoteActive = playingChord === n.chord || selectedChord === n.chord;
              return (
                <div
                  key={`${n.time}-${idx}`}
                  onClick={() => setSelectedChord(n.chord)}
                  className={`flex cursor-pointer items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 transition-colors ${
                    isNoteActive
                      ? "border-[var(--color-ns-purple-light)] bg-[var(--color-ns-purple)]/15 shadow-sm"
                      : "border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] hover:border-[var(--color-ns-border-bright)]"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[0.6875rem] text-[var(--color-ns-muted)]">
                        {Number(n.time ?? 0).toFixed(2)}s{typeof n.duration === "number" ? ` (${n.duration.toFixed(2)}s)` : ""}
                      </span>
                      <span className="rounded bg-[var(--color-ns-purple)]/15 px-1.5 py-0.5 font-heading text-xs font-bold text-[var(--color-ns-purple-light)]">
                        {n.chord}
                      </span>
                      <span className="font-heading text-sm font-bold text-[var(--color-ns-text)]">
                        {n.noteName}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
                      {n.stringName} · <span className="font-semibold text-[var(--color-ns-text)]">Fret {n.fret}</span>
                    </p>
                  </div>
                  <div className="flex flex-col items-end gap-1 text-right text-[0.6875rem]">
                    <span className="rounded border border-[var(--color-ns-cyan)]/30 bg-[var(--color-ns-cyan)]/10 px-2 py-0.5 font-medium text-[var(--color-ns-cyan)]">
                      LH: {n.leftFinger}
                    </span>
                    <span className="rounded border border-[var(--color-ns-mint)]/30 bg-[var(--color-ns-mint)]/10 px-2 py-0.5 font-medium text-[var(--color-ns-mint)]">
                      RH: {n.rightFinger}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      </SectionBoundary>

      {/* 6. CHORD & LYRIC SHEET — synchronized with analysis timeline & audio player */}
      <ChordSheetPreview
        analysis={analysis}
        libraryId={libraryId}
        fileName={displayName}
        sessionAudioUrl={sessionAudioUrl}
        render={(c) => transposeChord(c, shapeShift(transpose))}
        shownKey={transposeKey(analysis.key, shapeShift(transpose))}
        version={savedToLibrary}
      />

      {/* 7. EXPORT SECTION */}
      <div className="mt-6 rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-5 sm:p-6">
        <div>
          <h2 className="font-heading text-lg font-bold text-[var(--color-ns-text)]">Export Song Charts & MIDI</h2>
          <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">
            Download standard MIDI files and printable lead sheets generated from detected chords.
          </p>
        </div>

        {exportError && <p className="mt-3 text-xs text-[var(--color-ns-coral)]">{exportError}</p>}

        <div className="mt-4 flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => handleExport("midi")}
            disabled={exporting !== null}
            className="btn-secondary py-2 text-xs"
          >
            <span className="rounded bg-[var(--color-ns-coral)]/20 px-1.5 py-0.5 font-mono text-[0.625rem] font-bold text-[var(--color-ns-coral)]">
              .MID
            </span>
            <span>{exporting === "midi" ? "Generating MIDI…" : "Download Standard MIDI"}</span>
          </button>
          <button
            type="button"
            onClick={() => handleExport("pdf")}
            disabled={exporting !== null}
            className="btn-secondary py-2 text-xs"
          >
            <span className="rounded bg-[var(--color-ns-blue)]/20 px-1.5 py-0.5 font-mono text-[0.625rem] font-bold text-[var(--color-ns-blue)]">
              .PDF
            </span>
            <span>{exporting === "pdf" ? "Generating Lead Sheet…" : "Download Chord Chart PDF"}</span>
          </button>
          <label className="inline-flex cursor-pointer select-none items-center gap-2 self-center text-xs text-[var(--color-ns-muted)]">
            <input
              type="checkbox"
              checked={pdfLight}
              onChange={(e) => setPdfLight(e.target.checked)}
              className="ns-check"
            />
            Print-friendly (light)
          </label>
          {chordView === "feel" && (
            <label className="inline-flex cursor-pointer select-none items-center gap-2 self-center text-xs text-[var(--color-ns-muted)]">
              <input type="checkbox" checked={midiIdeas} onChange={(e) => setMidiIdeas(e.target.checked)} className="ns-check" />
              Include idea chords (suggestions, not heard in the song)
            </label>
          )}
        </div>
      </div>

      {/* 8. BOTTOM NAVIGATION CTAS */}
      <div className="mt-8 flex flex-wrap items-center gap-3 border-t border-[var(--color-ns-border)] pt-6">
        <Link to="/practice" className="btn-primary">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
            <polygon points="6 4 19 12 6 20 6 4" />
          </svg>
          Open Practice Mode
        </Link>
        <Link to="/assistant" className="btn-secondary">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 2L14.4 9.6L22 12L14.4 14.4L12 22L9.6 14.4L2 12L9.6 9.6L12 2Z" />
          </svg>
          Ask AI Tutor
        </Link>
        <Link to="/upload" className="btn-secondary">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
            <line x1="12" y1="5" x2="12" y2="19" />
            <line x1="5" y1="12" x2="19" y2="12" />
          </svg>
          Analyze Another Song
        </Link>
        <Link to="/library" className="btn-ghost">
          View in Library
        </Link>
      </div>
    </div>
  );
}
