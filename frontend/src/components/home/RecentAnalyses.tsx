import { Link } from "react-router-dom";
import type { SavedAnalysis } from "../../lib/library";
import { formatBpm } from "../../lib/analysisDisplay";
import { ICON, Icon } from "./icons";
import { usePublicConfig } from "../../lib/publicMode";
import { stripExtension, topChords } from "./homeUtils";
import { correctedSong } from "../../lib/song/corrections";

interface RecentAnalysesProps {
  items: SavedAnalysis[];
  totalCount: number;
  onOpenItem: (item: SavedAnalysis) => void;
  onTrySample?: () => void;
}

const KEY_ACCENTS = [
  "bg-[var(--color-ns-purple)]/14 text-[var(--color-ns-purple-light)] border-[var(--color-ns-purple)]/30",
  "bg-[var(--color-ns-blue)]/14 text-[var(--color-ns-blue)] border-[var(--color-ns-blue)]/30",
  "bg-[var(--color-ns-cyan)]/14 text-[var(--color-ns-cyan)] border-[var(--color-ns-cyan)]/30",
];

function keyBadgeText(key: string | undefined): string {
  if (!key) return "—";
  const parts = key.trim().split(/\s+/);
  const root = parts[0] ?? "";
  const isMinor = /min|minor/i.test(parts[1] ?? "");
  return isMinor ? `${root}m` : root;
}

function formatDuration(analysis: SavedAnalysis["analysis"]): string {
  if (analysis.duration) return analysis.duration;
  if (analysis.durationSeconds && analysis.durationSeconds > 0) {
    const mins = Math.floor(analysis.durationSeconds / 60);
    const secs = Math.floor(analysis.durationSeconds % 60);
    return `${mins}:${secs.toString().padStart(2, "0")}`;
  }
  return "—";
}

function parseTitleAndArtist(fileName: string): { title: string; artist: string } {
  const clean = stripExtension(fileName);
  if (clean.includes(" - ")) {
    const parts = clean.split(" - ");
    return {
      artist: parts[0].trim(),
      title: parts.slice(1).join(" - ").trim(),
    };
  }
  return {
    title: clean,
    artist: "Saved analysis",
  };
}

export function RecentAnalyses({ items, totalCount, onOpenItem, onTrySample }: RecentAnalysesProps) {
  const { links } = usePublicConfig();
  const displayItems = items.length > 0 ? items.slice(0, 3) : [];

  return (
    <section aria-labelledby="recent-analyses-heading" className="flex h-full flex-col">
      <div className="mb-3.5 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <h2 id="recent-analyses-heading" className="font-heading text-base font-bold text-[var(--color-ns-text)]">
            Recent Analyses
          </h2>
          {totalCount > 0 && (
            <span className="rounded-md border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] px-1.5 py-0.5 font-mono text-[0.6875rem] tabular-nums text-[var(--color-ns-muted)]">
              {totalCount}
            </span>
          )}
        </div>
        <Link
          to="/library"
          className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--color-ns-muted)] transition-colors hover:text-[var(--color-ns-text)]"
        >
          <span>View library</span>
          <Icon size={13}>{ICON.arrowRight}</Icon>
        </Link>
      </div>

      {displayItems.length > 0 ? (
        <div className="grid flex-1 grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
          {displayItems.map((item, idx) => {
            const { title, artist } = parseTitleAndArtist(item.fileName);
            const chords = topChords(correctedSong(item), 4);
            const duration = formatDuration(item.analysis);
            const accent = KEY_ACCENTS[idx % KEY_ACCENTS.length];

            return (
              <div
                key={item.id}
                onClick={() => onOpenItem(item)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onOpenItem(item);
                  }
                }}
                role="button"
                tabIndex={0}
                className="ns-card ns-card-interactive motion-press group flex cursor-pointer flex-col justify-between p-4 focus-visible:outline-none"
              >
                <div className="flex items-start gap-3">
                  <div
                    className={`flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-xl border font-mono text-sm font-bold ${accent}`}
                    aria-hidden="true"
                  >
                    {keyBadgeText(item.analysis.key)}
                  </div>

                  <div className="min-w-0 flex-1">
                    <h3
                      className="truncate font-heading text-sm font-bold text-[var(--color-ns-text)] transition-colors group-hover:text-[var(--color-ns-purple-light)]"
                      title={title}
                    >
                      {title}
                    </h3>
                    <p className="truncate text-xs text-[var(--color-ns-dim)]" title={artist}>
                      {artist}
                    </p>
                    <div className="mt-1.5 flex items-center gap-1.5 font-mono text-[0.6875rem] text-[var(--color-ns-muted)] tabular-nums">
                      <span>{item.analysis.key}</span>
                      <span className="text-[var(--color-ns-dim)]">·</span>
                      <span>{formatBpm(item.analysis)} BPM</span>
                    </div>
                  </div>
                </div>

                <div className="mt-3.5 flex flex-wrap items-center gap-1.5">
                  {chords.map((chord) => (
                    <span key={chord} className="ns-chord px-2 py-0.5 text-[0.6875rem]">
                      {chord}
                    </span>
                  ))}
                </div>

                <div className="mt-3.5 flex items-center justify-between border-t border-[var(--color-ns-border)]/70 pt-2.5 text-xs">
                  <span className="font-mono tabular-nums text-[var(--color-ns-dim)]">{duration}</span>
                  <span className="inline-flex items-center gap-1 font-semibold text-[var(--color-ns-muted)] transition-colors group-hover:text-[var(--color-ns-text)]">
                    Open
                    <Icon size={12}>{ICON.arrowRight}</Icon>
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        /* Sponsor-ready Quick-Start Showcase when no user songs are saved yet */
        <div className="grid flex-1 grid-cols-1 gap-3.5 sm:grid-cols-2">
          {/* Card 1: Clearly labeled Demo Preview Track */}
          <div className="ns-card ns-card-interactive group relative flex flex-col justify-between overflow-hidden p-5">
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -right-10 -top-10 h-32 w-32 rounded-full bg-[var(--color-ns-purple)]/12 blur-2xl"
            />
            <div className="relative">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-md border border-[var(--color-ns-purple)]/35 bg-[var(--color-ns-purple)]/12 px-2 py-0.5 font-mono text-[0.625rem] font-semibold uppercase tracking-wider text-[var(--color-violet-soft)]">
                  Demo Preview
                </span>
                <span className="font-mono text-[0.6875rem] text-[var(--color-ns-dim)]">C Major · 120 BPM</span>
              </div>

              <div className="mt-3.5 flex items-center gap-3">
                <span className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-xl border border-[var(--color-ns-purple)]/30 bg-[var(--color-ns-purple)]/15 font-mono text-sm font-bold text-[var(--color-ns-purple-light)]">
                  C
                </span>
                <div className="min-w-0">
                  <h3 className="truncate font-heading text-sm font-bold text-[var(--color-ns-text)]">
                    Wilsify Demo Track
                  </h3>
                  <p className="text-xs text-[var(--color-ns-muted)]">
                    Built-in synthesized track — no file needed
                  </p>
                </div>
              </div>

              <div className="mt-3.5 flex flex-wrap gap-1.5">
                {["C", "G", "Am", "F"].map((c) => (
                  <span key={c} className="ns-chord px-2 py-0.5 text-[0.6875rem]">
                    {c}
                  </span>
                ))}
              </div>
            </div>

            <div className="relative mt-4 flex items-center justify-between border-t border-[var(--color-ns-border)]/70 pt-3">
              <span className="text-[0.6875rem] text-[var(--color-ns-dim)]">Sample · Not saved yet</span>
              {onTrySample ? (
                <button
                  type="button"
                  onClick={onTrySample}
                  className="motion-press inline-flex items-center gap-1.5 rounded-lg bg-[var(--color-ns-purple)]/18 px-3 py-1.5 text-xs font-semibold text-[var(--color-violet-soft)] transition-colors hover:bg-[var(--color-ns-purple)] hover:text-white"
                >
                  <Icon size={11}>{ICON.play}</Icon>
                  <span>Run Live Demo</span>
                </button>
              ) : (
                <Link
                  to="/upload"
                  className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--color-violet-soft)] hover:text-white"
                >
                  <span>Try Demo</span>
                  <Icon size={12}>{ICON.arrowRight}</Icon>
                </Link>
              )}
            </div>
          </div>

          {/* Card 2: Upload / Paste Link */}
          <Link
            to="/upload"
            className="ns-card ns-card-interactive motion-press group relative flex flex-col justify-between overflow-hidden border-dashed p-5"
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--color-ns-border-strong)] bg-[var(--color-ns-raised)] text-[var(--color-ns-cyan)]">
                  <Icon size={18}>{ICON.upload}</Icon>
                </span>
                <span className="font-mono text-[0.625rem] uppercase tracking-wider text-[var(--color-ns-dim)]">
                  Your Library
                </span>
              </div>

              <h3 className="mt-3.5 font-heading text-sm font-bold text-[var(--color-ns-text)] group-hover:text-[var(--color-ns-purple-light)] transition-colors">
                Analyze your own song
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-[var(--color-ns-muted)]">
                {links ? "Upload an MP3, WAV, or video, record live via mic, or paste a YouTube link." : "Upload an MP3, WAV, or video, or record live via mic."} Saved tracks appear here.
              </p>
            </div>

            <div className="mt-4 flex items-center justify-between border-t border-[var(--color-ns-border)]/70 pt-3 text-xs font-semibold text-[var(--color-ns-text)]">
              <span>Open Upload Studio</span>
              <span className="text-[var(--color-ns-muted)] transition-transform group-hover:translate-x-0.5 group-hover:text-[var(--color-ns-text)]">
                <Icon size={14}>{ICON.arrowRight}</Icon>
              </span>
            </div>
          </Link>
        </div>
      )}
    </section>
  );
}
