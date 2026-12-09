import { useMemo, useState, type CSSProperties, type KeyboardEvent } from "react";
import { useSearchParams } from "react-router-dom";
import {
  CHORD_CATEGORIES,
  NOTE_NAMES,
  SHARP_ROOTS,
  FLAT_ROOTS,
  BOTH_ROOTS,
  chordFullName,
  enharmonicRoot,
  parseChordSymbol,
  qualityForSuffix,
  slashChordsForRoot,
  SLASH_CHORDS_PER_ROOT,
  type EnharmonicMode,
  type ChordCategory,
  type ParsedChord,
} from "../lib/chordTheory";
import { ChordCard, FilterPill } from "../components/chords/ChordCard";
import { SettingsSelect } from "../components/settings/SettingsSelect";
import { InstrumentPicker } from "../components/instruments/InstrumentPicker";
import {
  chordTunings,
  getPlayableChordsForInstrument,
  loadChordSettings,
  saveChordSettings,
  tuningChoices,
  type ChordSettings,
} from "../lib/chords/model";
import { getAudioEngineMode, setAudioEngineMode, type AudioEngineMode } from "../lib/chords/play";
import { inversionName } from "../lib/chords/theory";
import { chordInstruments, findDefinition } from "../lib/instruments/definitions";
import { syncChordsToTuner } from "../lib/instruments/activeInstrument";
import { ChordFamilyPanel } from "../components/chords/ChordFamilyPanel";
import { ChordExplorerView } from "../components/chords/ChordExplorerView";
import { TheoryToolkit } from "../components/theory/TheoryToolkit";
import { SingleNoteOrchestralView, type OrchestralViewMode } from "../components/chords/SingleNoteOrchestralView";

type Tab = "explorer" | "library" | "family" | "theory";

/** Slash chords / inversions on one root (C/E, C/G, Cmaj7/B…), generated from the same quality formulas. */
const SLASH_BY_ROOT: ParsedChord[][] = Array.from({ length: 12 }, (_, pc) => slashChordsForRoot(pc));

/** A typed slash chord like "C/E", "Am7/G" or "D/F#": any known quality over any bass note. */
function typedSlashChord(query: string): ParsedChord | null {
  const m = /^([A-Ga-g][#b♯♭]?)\s*(.*?)\s*\/\s*([A-Ga-g][#b♯♭]?)$/.exec(query.trim().replace(/♯/g, "#").replace(/♭/g, "b"));
  if (!m || !qualityForSuffix(m[2])) return null;
  const cap = (n: string) => n[0].toUpperCase() + n.slice(1);
  return parseChordSymbol(`${cap(m[1])}${m[2]}/${cap(m[3])}`);
}

/** Parses a typed query like "Bbm7", "C#ø" or "f maj7" into an exact chord, if it is one. */
function exactChordFor(query: string): { root: number; suffix: string } | null {
  const match = /^([A-Ga-g])([#b♯♭]?)\s*(.*)$/.exec(query.trim());
  if (!match) return null;
  const quality = qualityForSuffix(match[3]);
  if (!quality) return null;
  const letterPc: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const acc = match[2] === "#" || match[2] === "♯" ? 1 : match[2] ? -1 : 0;
  return { root: (letterPc[match[1].toUpperCase()] + acc + 12) % 12, suffix: quality.suffix };
}

/** All the names a chord can be searched by: sharp/flat spellings, suffix aliases and its full name. */
function searchNames(chord: ParsedChord): string[] {
  const roots = [NOTE_NAMES[chord.root], enharmonicRoot(chord.root)?.replace("♭", "b")].filter(Boolean) as string[];
  const suffixes = [chord.quality.suffix, ...(chord.quality.aliases ?? [])];
  return [...roots.flatMap((r) => suffixes.map((s) => `${r}${s}`.toLowerCase())), chordFullName(chord).toLowerCase()];
}

// Optional alphabetical order: root pills and the "All" listing run A → G♯ instead of C → B.
const A_PC = 9;


const toneVar = (pc: number) => `var(--tone-${pc})`;

/** Pitch classes round the circle of fifths, clockwise from C at the top. */
const FIFTHS = Array.from({ length: 12 }, (_, k) => (k * 7) % 12);

function dialPoint(r: number, deg: number): string {
  const a = (deg * Math.PI) / 180;
  return `${(110 + r * Math.sin(a)).toFixed(2)} ${(110 - r * Math.cos(a)).toFixed(2)}`;
}

/**
 * Root-note picker as a circle-of-fifths dial: each segment in its tone colour, neighbouring keys side by side.
 * The centre clears the filter. Every segment is a real button (Tab + Enter/Space), aria-pressed like the chips.
 */
function RootDial({ root, labels, onPick }: { root: number | "all"; labels: { pc: number; label: string }[]; onPick: (r: number | "all") => void }) {
  const press = (r: number | "all") => (e: KeyboardEvent<SVGGElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(r);
    }
  };
  return (
    <div role="group" aria-label="Root note" className="rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-2">
      <svg viewBox="0 0 220 220" className="h-auto w-full">
        {FIFTHS.map((pc, k) => {
          const on = root === pc;
          const a0 = k * 30 - 15 + 1;
          const a1 = k * 30 + 15 - 1;
          const [r0, r1] = [58, 106];
          const d = `M ${dialPoint(r1, a0)} A ${r1} ${r1} 0 0 1 ${dialPoint(r1, a1)} L ${dialPoint(r0, a1)} A ${r0} ${r0} 0 0 0 ${dialPoint(r0, a0)} Z`;
          const [x, y] = dialPoint(83, k * 30).split(" ").map(Number);
          const label = labels.find((l) => l.pc === pc)?.label ?? NOTE_NAMES[pc];
          return (
            <g
              key={pc}
              role="button"
              tabIndex={0}
              aria-pressed={on}
              aria-label={label}
              onClick={() => onPick(pc)}
              onKeyDown={press(pc)}
              className="cursor-pointer outline-none [&:focus-visible>path]:stroke-[var(--color-ns-text)] [&:focus-visible>path]:[stroke-width:2.5]"
            >
              <path
                d={d}
                style={{ fill: on ? toneVar(pc) : `color-mix(in srgb, ${toneVar(pc)} 18%, var(--color-ns-card))`, stroke: toneVar(pc), strokeWidth: on ? 0 : 1, strokeOpacity: 0.55 }}
                className="transition-[fill] duration-200 hover:opacity-80"
              />
              <text
                x={x}
                y={y}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={label.length > 2 ? 9.5 : 15}
                fontWeight={on ? 800 : 700}
                style={{ fill: on ? "var(--tone-ink)" : "var(--color-ns-text)" }}
                pointerEvents="none"
              >
                {label.length > 3 ? label.split("/").map((p, i) => <tspan key={p} x={x} dy={i ? "1.1em" : "-0.45em"}>{p}</tspan>) : label}
              </text>
            </g>
          );
        })}
        <g role="button" tabIndex={0} aria-pressed={root === "all"} aria-label="All roots" onClick={() => onPick("all")} onKeyDown={press("all")} className="cursor-pointer outline-none [&:focus-visible>circle]:stroke-[var(--color-ns-text)]">
          <circle
            cx={110}
            cy={110}
            r={50}
            strokeWidth={2}
            style={{ fill: root === "all" ? "var(--color-ns-purple)" : "var(--color-ns-bg)", stroke: "var(--color-ns-border)" }}
          />
          <text x={110} y={106} textAnchor="middle" fontSize={15} fontWeight={800} style={{ fill: root === "all" ? "#fff" : "var(--color-ns-text)" }} pointerEvents="none">
            All
          </text>
          <text x={110} y={124} textAnchor="middle" fontSize={8.5} style={{ fill: root === "all" ? "#fff" : "var(--color-ns-muted)" }} pointerEvents="none">
            {root === "all" ? "every root" : "show every root"}
          </text>
        </g>
      </svg>
      <p className="px-1 pb-1 text-center text-[0.625rem] leading-snug text-[var(--color-ns-dim)]">Keys side by side share most notes, so they share colours.</p>
    </div>
  );
}

export function ChordLibrary() {
  const [chordSettings, setChordSettings] = useState<ChordSettings>(loadChordSettings);
  const definition = findDefinition(chordSettings.definitionId) ?? findDefinition("guitar")!;
  const tunings = useMemo(() => chordTunings(definition), [definition]);
  const tuningOptions = tuningChoices(definition);
  const tuningValue = tuningOptions.find((t) => t.id === chordSettings.tuningId)?.id ?? tuningOptions[0]?.id ?? "";
  const tuningNote = tunings.find((t) => t.id === tuningValue)?.note;
  const hasInversions = definition.chordRenderer === "keyboard" || definition.chordRenderer === "mallet" || definition.chordRenderer === "accordion";
  const isFretted = definition.chordDisplayMode === "fretboard" || (definition.chordDisplayMode === "strings" && !definition.fretless);

  const [audioEngineState, setAudioEngineState] = useState<AudioEngineMode>(getAudioEngineMode);

  const update = (next: ChordSettings) => {
    setChordSettings(next);
    saveChordSettings(next);
    syncChordsToTuner(next);
  };

  const cardSettings = useMemo<ChordSettings>(
    () => ({ ...chordSettings, definitionId: definition.id, tuningId: tuningValue || undefined }),
    [chordSettings, definition.id, tuningValue]
  );

  const [searchParams, setSearchParams] = useSearchParams();
  const tabParam = searchParams.get("tab");
  const tab: Tab = tabParam === "theory" ? "theory" : tabParam === "explorer" ? "explorer" : tabParam === "family" ? "family" : "library";
  const [selectedChordSymbol, setSelectedChordSymbol] = useState<string>(searchParams.get("chord") ?? "C");

  const setTab = (next: Tab) =>
    setSearchParams(
      (params) => {
        if (next === "library") {
          params.delete("tab");
        } else {
          params.set("tab", next);
        }
        return params;
      },
      { replace: true }
    );

  const [query, setQuery] = useState(searchParams.get("q") ?? "");
  const urlQuery = searchParams.get("q");
  const [seenUrlQuery, setSeenUrlQuery] = useState(urlQuery);
  if (urlQuery !== seenUrlQuery) {
    setSeenUrlQuery(urlQuery);
    if (urlQuery !== null) setQuery(urlQuery);
  }

  const [setupOpen, setSetupOpen] = useState(false);
  const [root, setRoot] = useState<number | "all">(0);
  const [alphabetical, setAlphabetical] = useState(false);
  const [category, setCategory] = useState<ChordCategory | "all" | "major" | "minor" | "slash">("all");
  const [enharmonicMode, setEnharmonicMode] = useState<EnharmonicMode>("both");
  const [orchestralMode, setOrchestralMode] = useState<OrchestralViewMode>("single_notes");

  const isWindOrBrass = definition.category === "wind" || definition.chordRenderer === "wind";
  const isBowedString = definition.id === "violin" || definition.id === "viola" || definition.id === "cello" || definition.id === "double-bass";
  const showOrchestralSingleView = isWindOrBrass || (isBowedString && (orchestralMode === "single_notes" || orchestralMode === "arpeggios"));

  // Musical categorization helpers
  const isMajorChord = (c: ParsedChord) => c.quality.tones.some(([semi]) => semi === 4) && !c.quality.tones.some(([semi]) => semi === 3);
  const isMinorChord = (c: ParsedChord) => c.quality.tones.some(([semi]) => semi === 3);

  // Instrument-authentic playable chords matrix
  const playableChords = useMemo(
    () => getPlayableChordsForInstrument(definition, tuningValue),
    [definition, tuningValue]
  );

  const searching = query.trim().length > 0;

  const filtered = useMemo(() => {
    let list: ParsedChord[];
    if (category === "major") {
      list = playableChords.filter((c) => (root === "all" || c.root === root) && isMajorChord(c));
    } else if (category === "minor") {
      list = playableChords.filter((c) => (root === "all" || c.root === root) && isMinorChord(c));
    } else if (category === "slash") {
      list = root === "all" ? SLASH_BY_ROOT.flat() : SLASH_BY_ROOT[root];
    } else {
      list = playableChords.filter(
        (c) =>
          (root === "all" || c.root === root) &&
          (category === "all" || c.quality.category === category)
      );
    }

    if (searching) {
      const slash = typedSlashChord(query);
      if (slash) return [slash];
      const q = query.trim().replace(/♯/g, "#").replace(/♭/g, "b");
      const exact = exactChordFor(q);
      const lower = q.toLowerCase();

      // Search matches within active list (or fallback across playable chords)
      let matches = list.filter(
        (c) =>
          (exact && c.root === exact.root && c.quality.suffix === exact.suffix) ||
          searchNames(c).some((n) => n.startsWith(lower) || (lower.length > 2 && n.includes(lower)))
      );

      // If active category/root produced no matches, broaden to any playable chord matching root
      if (matches.length === 0 && (root !== "all" || category !== "all")) {
        matches = playableChords.filter(
          (c) =>
            (root === "all" || c.root === root) &&
            searchNames(c).some((n) => n.startsWith(lower) || (lower.length > 2 && n.includes(lower)))
        );
      }

      if (matches.length === 0) {
        matches = playableChords.filter((c) =>
          searchNames(c).some((n) => n.startsWith(lower) || (lower.length > 2 && n.includes(lower)))
        );
      }

      return matches.sort((a, b) => {
        const ea = exact && a.root === exact.root && a.quality.suffix === exact.suffix ? 0 : 1;
        const eb = exact && b.root === exact.root && b.quality.suffix === exact.suffix ? 0 : 1;
        return ea - eb;
      });
    }

    if (!alphabetical) return list;
    const fromA = (pc: number) => (pc - A_PC + 12) % 12;
    return [...list].sort((a, b) => fromA(a.root) - fromA(b.root));
  }, [playableChords, query, searching, root, category, alphabetical]);

  const totalFor = (cat: ChordCategory | "all" | "major" | "minor" | "slash") => {
    if (cat === "slash") return (root === "all" ? 12 : 1) * SLASH_CHORDS_PER_ROOT;
    const chordsInScope = root === "all" ? playableChords : playableChords.filter((c) => c.root === root);
    if (cat === "all") return chordsInScope.length;
    if (cat === "major") return chordsInScope.filter(isMajorChord).length;
    if (cat === "minor") return chordsInScope.filter(isMinorChord).length;
    return chordsInScope.filter((c) => c.quality.category === cat).length;
  };

  const rootsList = useMemo(() => {
    const list = enharmonicMode === "flats" ? FLAT_ROOTS : enharmonicMode === "sharps" ? SHARP_ROOTS : BOTH_ROOTS;
    const items = list.map((label, pc) => ({
      pc,
      label: label.replace(/#/g, "♯").replace(/b/g, "♭"),
    }));
    if (!alphabetical) return items;
    return items.sort((a, b) => ((a.pc - A_PC + 12) % 12) - ((b.pc - A_PC + 12) % 12));
  }, [enharmonicMode, alphabetical]);

  const capo = chordSettings.capo ?? 0;
  const setupSummary = [
    definition.name,
    tuningOptions.length > 1 ? tuningOptions.find((t) => t.id === tuningValue)?.name : null,
    isFretted ? (capo ? `Capo ${capo}` : "No capo") : null,
    hasInversions ? inversionName(chordSettings.inversion ?? 0) : null,
  ]
    .filter(Boolean)
    .join(" · ");

  const accidentalTools = (
    <div className="flex shrink-0 items-center gap-2">
      <div className="flex items-center gap-1 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-0.5">
        {(["sharps", "flats", "both"] as EnharmonicMode[]).map((mode) => (
          <button
            key={mode}
            type="button"
            aria-pressed={enharmonicMode === mode}
            onClick={() => setEnharmonicMode(mode)}
            className={`rounded-full px-2 py-0.5 text-[0.625rem] font-semibold transition-colors ${
              enharmonicMode === mode ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
            }`}
          >
            {mode === "sharps" ? "♯ Sharps" : mode === "flats" ? "♭ Flats" : "Both"}
          </button>
        ))}
      </div>
      <button
        type="button"
        aria-pressed={alphabetical}
        onClick={() => setAlphabetical((v) => !v)}
        title={alphabetical ? "Back to normal chromatic order (C → B)" : "Sort alphabetically (A → G)"}
        className={`rounded-full border px-2.5 py-1 text-[0.6875rem] font-semibold transition-colors ${
          alphabetical
            ? "border-[var(--color-ns-purple)] bg-[var(--color-ns-purple)]/15 text-[var(--color-ns-purple-light)]"
            : "border-[var(--color-ns-border)] text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
        }`}
      >
        {alphabetical ? "A → G ✓" : "A → G"}
      </button>
    </div>
  );

  return (
    <div className="mx-auto max-w-6xl px-4 pt-8 pb-6 sm:px-6 sm:pt-10 md:px-8">
      {/* Workspace Header: the twelve tone colours in circle-of-fifths order, the page's signature. */}
      <div className="relative mb-6 overflow-hidden pb-5">
        <h1 className="font-heading text-xl sm:text-2xl font-semibold tracking-tight text-[var(--color-ns-text)]">
          {isWindOrBrass ? "Notes & Arpeggio Library" : "Chords & Notes Library"}
        </h1>
        <p className="mt-0.5 max-w-2xl text-xs sm:text-sm text-[var(--color-ns-muted)]">
          {isWindOrBrass
            ? `Explore playable chromatic notes, valve/finger positions, frequencies in Hz, and broken chord arpeggios on ${definition.name}.`
            : "Explore authentic chords, understand their notes, and learn exactly how to play them across guitars, bass, ukulele, keyboards and more."}
        </p>
        <div aria-hidden className="absolute inset-x-0 bottom-0 flex h-1 gap-1">
          {FIFTHS.map((pc) => (
            <span key={pc} className="flex-1 rounded-full" style={{ background: toneVar(pc) }} />
          ))}
        </div>
      </div>

      {/* Tabs */}
      <div className="mb-6 flex w-fit max-w-full gap-1 overflow-x-auto no-scrollbar rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-1" role="tablist" aria-label="Chord views">
        {([
          ["library", "All chords"],
          ["family", "Chord family"],
          ["explorer", "Chord Workbench"],
          ["theory", "Theory Toolkit"],
        ] as [Tab, string][]).map(([t, label]) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`shrink-0 rounded-full px-4 py-1.5 text-xs font-semibold transition-colors ${
              tab === t ? "bg-[var(--color-ns-purple)] text-white shadow-sm" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
            }`}
          >
            {label}
          </button>
        ))}
      </div>


      {tab === "theory" ? (
        <TheoryToolkit
          onInstrumentChange={(id) => update({ ...chordSettings, definitionId: id, tuningId: undefined, inversion: 0 })}
          currentInstrumentId={definition.id}
          onNavigateToTab={(targetTab, chordOrKey) => {
            if (targetTab === "library") {
              if (typeof chordOrKey === "number") setRoot(chordOrKey);
              setTab("library");
            } else if (targetTab === "family") {
              setTab("family");
            } else if (targetTab === "explorer") {
              if (typeof chordOrKey === "string") setSelectedChordSymbol(chordOrKey);
              setTab("explorer");
            }
          }}
        />
      ) : tab === "explorer" ? (
        <ChordExplorerView initialChordSymbol={selectedChordSymbol} settings={chordSettings} onSettingsChange={update} />
      ) : tab === "family" ? (
        <ChordFamilyPanel
          settings={cardSettings}
          onExploreChord={(symbol) => {
            setSelectedChordSymbol(symbol);
            setTab("explorer");
          }}
        />
      ) : (
        <div className="chord-lib">
          {/* Toolbar: Instrument + Search first; everything that sets up the diagrams lives in "Setup". */}
          <div className="mb-4 rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-3 sm:p-4">
            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-end">
              <div className="w-full sm:w-60">
                <InstrumentPicker
                  label="Instrument"
                  variant="field"
                  value={definition.id}
                  definitions={chordInstruments()}
                  onChange={(id) => update({ ...chordSettings, definitionId: id, tuningId: undefined, inversion: 0 })}
                />
              </div>

              {/* Search Bar */}
              <div className="relative w-full sm:ml-auto sm:max-w-sm">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  aria-hidden="true"
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-[var(--color-ns-muted)]"
                >
                  <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
                  <path d="m20 20-3-3" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                </svg>
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Search all chords"
                  placeholder="Search chord (e.g. Bbm7, F#9, sus4, C/E)…"
                  className="h-10 w-full rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] pl-9 pr-8 text-sm text-[var(--color-ns-text)] transition-colors placeholder:text-[var(--color-ns-muted)] focus:border-[var(--color-ns-purple)] focus:outline-none"
                />
                {query && (
                  <button
                    type="button"
                    aria-label="Clear search"
                    onClick={() => setQuery("")}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-xs text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
                  >
                    ✕
                  </button>
                )}
              </div>
            </div>

            {/* Setup: collapsed to a summary chip on phones, always open from 640 px. */}
            <button
              type="button"
              aria-expanded={setupOpen}
              aria-controls="chord-setup"
              onClick={() => setSetupOpen((v) => !v)}
              className="mt-2.5 flex w-full items-center gap-2 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] px-3 py-1.5 text-left text-[0.6875rem] sm:hidden"
            >
              <span className="font-bold uppercase tracking-wider text-[var(--color-ns-muted)]">Setup</span>
              <span className="min-w-0 flex-1 truncate font-semibold text-[var(--color-ns-text)]">{setupSummary}</span>
              <span aria-hidden className={`text-[var(--color-ns-muted)] transition-transform ${setupOpen ? "rotate-180" : ""}`}>
                ▾
              </span>
            </button>
            <div id="chord-setup" className={`${setupOpen ? "flex" : "hidden"} mt-3 flex-wrap items-end gap-2.5 border-t border-[var(--color-ns-border)] pt-3 sm:flex`}>
              {tuningOptions.length > 1 && (
                <div className="w-full sm:w-52">
                  <SettingsSelect
                    variant="field"
                    label={definition.id === "harp" ? "Harp type" : definition.id === "harmonica" ? "Harmonica key" : "Tuning"}
                    value={tuningValue}
                    options={tuningOptions.map((t) => ({ value: t.id, label: t.name }))}
                    onChange={(v) => update({ ...chordSettings, tuningId: v })}
                  />
                </div>
              )}

              {isFretted && (
                <div className="w-[calc(50%-0.3125rem)] sm:w-32">
                  <SettingsSelect
                    variant="field"
                    label="Capo"
                    value={String(chordSettings.capo ?? 0)}
                    options={[
                      { value: "0", label: "No Capo" },
                      ...Array.from({ length: 12 }, (_, i) => ({
                        value: String(i + 1),
                        label: `Capo ${i + 1}`,
                      })),
                    ]}
                    onChange={(v) => update({ ...chordSettings, capo: Number(v) })}
                  />
                </div>
              )}

              {isFretted && (
                <div className="w-[calc(50%-0.3125rem)] sm:w-44">
                  <SettingsSelect
                    variant="field"
                    label="Voicings"
                    value={chordSettings.voicingFilter ?? "all"}
                    options={[
                      { value: "all", label: "All Voicings" },
                      { value: "open", label: "Open / Beginner Only" },
                      { value: "barre", label: "Barre Chords Only" },
                      { value: "jazz", label: "Jazz / Drop Voicings" },
                    ]}
                    onChange={(v) => update({ ...chordSettings, voicingFilter: v as any })}
                  />
                </div>
              )}

              {isFretted && (
                <button
                  type="button"
                  onClick={() => update({ ...chordSettings, leftHanded: !chordSettings.leftHanded })}
                  aria-pressed={!!chordSettings.leftHanded}
                  title={chordSettings.leftHanded ? "Switch to Right-Handed diagrams" : "Switch to Left-Handed mirrored diagrams"}
                  className={`flex h-9 items-center gap-1.5 rounded-full border px-3 text-xs font-semibold transition-colors ${
                    chordSettings.leftHanded
                      ? "border-[var(--color-ns-purple)] bg-[var(--color-ns-purple)]/15 text-[var(--color-ns-purple-light)]"
                      : "border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] text-[var(--color-ns-muted)] hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]"
                  }`}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M18 11V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v0" />
                    <path d="M14 10V4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v2" />
                    <path d="M10 10.5V6a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v8" />
                    <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" />
                  </svg>
                  <span>{chordSettings.leftHanded ? "Left-Hand" : "Right-Hand"}</span>
                </button>
              )}

              {hasInversions && (
                <div role="group" aria-label="Inversion" className="flex gap-1 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-1">
                  {Array.from({ length: 4 }, (_, i) => (
                    <button
                      key={i}
                      type="button"
                      title={inversionName(i)}
                      aria-pressed={chordSettings.inversion === i}
                      onClick={() => update({ ...chordSettings, inversion: i })}
                      className={`rounded-full px-2.5 py-1 text-xs font-semibold ${
                        chordSettings.inversion === i ? "bg-[var(--color-ns-purple)] text-white" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
                      }`}
                    >
                      {i === 0 ? "Root" : `${i}${i === 1 ? "st" : i === 2 ? "nd" : "rd"}`}
                    </button>
                  ))}
                </div>
              )}

              {/* Dual-Engine Audio Mode Toggle */}
              <button
                type="button"
                onClick={() => {
                  const nextMode = audioEngineState === "samples" ? "physical" : "samples";
                  setAudioEngineMode(nextMode);
                  setAudioEngineState(nextMode);
                  update({ ...chordSettings, audioMode: nextMode });
                }}
                title="Click to toggle between Studio Sampled Audio (FluidR3_GM) and Physical Synthesis"
                className="flex h-9 items-center gap-1.5 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-surface)] px-3 text-xs font-semibold text-[var(--color-ns-muted)] transition-colors hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]"
              >
                <span className={`flex h-2 w-2 rounded-full ${audioEngineState === "samples" ? "bg-[var(--color-ns-mint)]" : "bg-[var(--color-ns-cyan)]"}`} />
                <span>{audioEngineState === "samples" ? "Studio Sampled Audio" : "Physical Model Audio"}</span>
              </button>
            </div>
          </div>

          <p className="mb-5 text-[0.6875rem] leading-relaxed text-[var(--color-ns-dim)]">
            {tuningNote && <>{tuningNote} </>}
            {definition.caveat && <>{definition.caveat} </>}
            {definition.chordCaveat && <>{definition.chordCaveat} </>}
            {audioEngineState === "samples"
              ? `Playback engine: Studio multi-sampled real instruments with stereo panning and dynamic velocity.`
              : `Playback engine: Physical Karplus-Strong string synthesis and additive FM modeling.`}
          </p>

          <div className="lg:grid lg:grid-cols-[13.5rem_minmax(0,1fr)] lg:gap-6">
            {/* Desktop: the root note as a circle-of-fifths dial in the tone colours. */}
            <aside className="hidden lg:block">
              <div className="sticky top-4 space-y-3">
                <RootDial root={root} labels={rootsList} onPick={setRoot} />
                {accidentalTools}
              </div>
            </aside>

            <div className="min-w-0">
              {/* Filters — Root Note & Chord Type (Never frozen during search) */}
              <div className="mb-5 space-y-2.5">
                {isBowedString && (
                  <div className="flex flex-wrap items-center gap-2 rounded-full border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-1.5">
                    <span className="pl-1 text-xs font-bold uppercase tracking-wider text-[var(--color-ns-muted)]">Orchestral Mode:</span>
                    <div className="flex gap-1">
                      {(
                        [
                          ["double_stops", "Double-Stops & Chords"],
                          ["single_notes", "Single Notes & Fingerboard"],
                          ["arpeggios", "Chord Arpeggios"],
                        ] as const
                      ).map(([m, label]) => (
                        <button
                          key={m}
                          type="button"
                          aria-pressed={orchestralMode === m}
                          onClick={() => setOrchestralMode(m)}
                          className={`rounded-full px-3 py-1 text-xs font-semibold transition-colors ${
                            orchestralMode === m ? "bg-[var(--color-ns-purple)] text-white shadow-sm" : "text-[var(--color-ns-muted)] hover:text-[var(--color-ns-text)]"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* Phones and tablets: the root note as a row of tone-coloured chips. */}
                <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1 lg:hidden" role="group" aria-label="Root note">
                  <FilterPill selected={root === "all"} onClick={() => setRoot("all")}>
                    All
                  </FilterPill>
                  {rootsList.map((r) => {
                    const on = root === r.pc;
                    return (
                      <button
                        key={`${r.pc}-${r.label}`}
                        type="button"
                        aria-pressed={on}
                        onClick={() => setRoot(r.pc)}
                        style={{ "--tone": toneVar(r.pc) } as CSSProperties}
                        className={`inline-flex h-8 shrink-0 items-center justify-center gap-1.5 rounded-full border px-3 text-xs font-semibold transition-colors ${
                          on
                            ? "border-[var(--tone)] bg-[var(--tone)] text-[var(--tone-ink)]"
                            : "border-[color-mix(in_srgb,var(--tone)_40%,var(--color-ns-border))] bg-[var(--color-ns-surface)] text-[var(--color-ns-text)] hover:bg-[var(--color-ns-raised)]"
                        }`}
                      >
                        {!on && <span aria-hidden className="h-2 w-2 rounded-full bg-[var(--tone)]" />}
                        {r.label}
                      </button>
                    );
                  })}
                  <div className="ml-1">{accidentalTools}</div>
                </div>

                {/* Type Filter Row with Dedicated Major and Minor Pills */}
                <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1" role="group" aria-label="Chord type">
                  <FilterPill selected={category === "all"} onClick={() => setCategory("all")}>
                    All types
                    <span className="ml-1.5 text-[0.625rem] opacity-70">{totalFor("all")}</span>
                  </FilterPill>
                  <FilterPill selected={category === "major"} onClick={() => setCategory("major")}>
                    Major
                    <span className="ml-1.5 text-[0.625rem] opacity-70">{totalFor("major")}</span>
                  </FilterPill>
                  <FilterPill selected={category === "minor"} onClick={() => setCategory("minor")}>
                    Minor
                    <span className="ml-1.5 text-[0.625rem] opacity-70">{totalFor("minor")}</span>
                  </FilterPill>
                  {CHORD_CATEGORIES.map((cat) => (
                    <FilterPill key={cat} selected={category === cat} onClick={() => setCategory(cat)}>
                      {cat}
                      <span className="ml-1.5 text-[0.625rem] opacity-70">{totalFor(cat)}</span>
                    </FilterPill>
                  ))}
                  <FilterPill selected={category === "slash"} onClick={() => setCategory("slash")}>
                    Slash / inversions
                    <span className="ml-1.5 text-[0.625rem] opacity-70">{totalFor("slash")}</span>
                  </FilterPill>
                </div>
              </div>

              {/* Orchestral Single Notes View or Chord Card Grid */}
              {showOrchestralSingleView ? (
                <SingleNoteOrchestralView
                  definition={definition}
                  selectedRoot={root}
                  viewMode={orchestralMode}
                  onModeChange={setOrchestralMode}
                  onExploreChord={(symbol) => {
                    setSelectedChordSymbol(symbol);
                    setTab("explorer");
                  }}
                />
              ) : (
                <>
                  <p className="mb-3 scroll-mt-20 text-xs text-[var(--color-ns-muted)]" aria-live="polite">
                    {searching
                      ? `${filtered.length} ${filtered.length === 1 ? "chord match" : "chords match"} “${query.trim()}”`
                      : category === "slash"
                        ? `Showing ${filtered.length} slash chords — each tone of the chord in the bass`
                        : `Showing ${filtered.length} of ${playableChords.length} authentic ${definition.name} chords`}
                  </p>

                  {filtered.length === 0 ? (
                    <div className="rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-12 text-center text-sm text-[var(--color-ns-muted)]">
                      No chords match “{query.trim()}”. Try a root plus type like <span className="font-semibold text-[var(--color-ns-text)]">Ebmaj7</span>,{" "}
                      <span className="font-semibold text-[var(--color-ns-text)]">Gsus4</span> or a slash chord like{" "}
                      <span className="font-semibold text-[var(--color-ns-text)]">C/E</span>.
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 sm:gap-4 lg:grid-cols-3 xl:grid-cols-4">
                      {filtered.map((chord) => (
                        <ChordCard
                          key={chord.label}
                          chord={chord}
                          settings={cardSettings}
                          onExplore={(c) => {
                            setSelectedChordSymbol(c.label);
                            setTab("explorer");
                          }}
                        />
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
