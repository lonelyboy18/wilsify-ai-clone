import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ICON, Icon } from "./icons";

interface QuickToolItem {
  to: string;
  title: string;
  subtitle: string;
  badge: string;
  iconBg: string;
  iconColor: string;
  icon: keyof typeof ICON;
  motif: ReactNode;
}

const TOOLS: QuickToolItem[] = [
  {
    to: "/practice",
    title: "Practice Studio",
    subtitle: "Slow down, loop & metronome",
    badge: "0.5x–1.5x",
    iconBg: "bg-[var(--color-ns-blue)]/14 border-[var(--color-ns-blue)]/25",
    iconColor: "text-[var(--color-ns-blue)]",
    icon: "studio",
    motif: (
      <div className="flex h-7 items-end gap-[3px] opacity-65 transition-opacity group-hover:opacity-100" aria-hidden="true">
        {[35, 65, 95, 50, 80, 45, 70].map((h, i) => (
          <span
            key={i}
            className="motif-bar w-[3px] origin-bottom rounded-full bg-[var(--color-ns-blue)]"
            style={{ height: `${h}%`, opacity: i === 2 ? 1 : 0.45, animationDelay: `${i * -170}ms` }}
          />
        ))}
      </div>
    ),
  },
  {
    to: "/tuner",
    title: "Chromatic Tuner",
    subtitle: "Guitar, bass & world strings",
    badge: "440 Hz",
    iconBg: "bg-[var(--color-ns-cyan)]/14 border-[var(--color-ns-cyan)]/25",
    iconColor: "text-[var(--color-ns-cyan)]",
    icon: "tuner",
    motif: (
      <svg width="46" height="26" viewBox="0 0 46 26" fill="none" className="opacity-70 transition-opacity group-hover:opacity-100" aria-hidden="true">
        <path d="M5 23 A18 18 0 0 1 41 23" stroke="var(--color-ns-border-strong)" strokeWidth="2.5" strokeLinecap="round" />
        <path d="M16 7 A18 18 0 0 1 30 7" stroke="var(--color-ns-cyan)" strokeWidth="2.5" strokeLinecap="round" />
        <line className="motif-needle" x1="23" y1="23" x2="23" y2="9" stroke="var(--color-ns-cyan)" strokeWidth="2" strokeLinecap="round" />
        <circle cx="23" cy="23" r="2.2" fill="var(--color-ns-cyan)" />
      </svg>
    ),
  },
  {
    to: "/chords",
    title: "Chord Library",
    subtitle: "300+ voicings & theory",
    badge: "CAGED",
    iconBg: "bg-[var(--color-ns-violet)]/14 border-[var(--color-ns-violet)]/25",
    iconColor: "text-[var(--color-ns-violet)]",
    icon: "chords",
    motif: (
      <svg width="40" height="26" viewBox="0 0 40 26" fill="none" className="opacity-75 transition-opacity group-hover:opacity-100" aria-hidden="true">
        <path d="M4 4h32M4 11h32M4 18h32M4 24h32M6 4v20M15 4v20M25 4v20M34 4v20" stroke="var(--color-ns-border-strong)" strokeWidth="1.2" />
        <circle className="motif-dot" cx="15" cy="14.5" r="2.6" fill="var(--color-ns-violet)" />
        <circle className="motif-dot" style={{ animationDelay: "0.16s" }} cx="25" cy="7.5" r="2.6" fill="var(--color-ns-violet)" />
        <circle className="motif-dot" style={{ animationDelay: "0.32s" }} cx="34" cy="21" r="2.6" fill="var(--color-ns-blue)" />
      </svg>
    ),
  },
  {
    to: "/assistant",
    title: "AI Music Tutor",
    subtitle: "Song-grounded theory help",
    badge: "Theory",
    iconBg: "bg-[var(--color-ns-mint)]/14 border-[var(--color-ns-mint)]/25",
    iconColor: "text-[var(--color-ns-mint)]",
    icon: "sparkle",
    motif: (
      <svg width="46" height="26" viewBox="0 0 46 26" fill="none" className="opacity-70 transition-opacity group-hover:opacity-100" aria-hidden="true">
        <path className="motif-line" pathLength={1} d="M2 15 Q12 4 23 14 T44 12" stroke="var(--color-ns-mint)" strokeWidth="2" strokeLinecap="round" />
        <path d="M2 19 Q14 12 24 18 T44 16" stroke="var(--color-ns-mint)" strokeOpacity="0.35" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    ),
  },
];

export function QuickTools() {
  return (
    <section aria-labelledby="quick-tools-heading" className="flex h-full flex-col">
      <div className="mb-3.5 flex items-center justify-between">
        <h2 id="quick-tools-heading" className="font-heading text-base font-bold text-[var(--color-ns-text)]">
          Tools
        </h2>
        <Link
          to="/tools"
          className="inline-flex items-center gap-1 text-xs font-semibold text-[var(--color-ns-muted)] transition-colors hover:text-[var(--color-ns-text)]"
        >
          <span>All tools</span>
          <Icon size={13}>{ICON.arrowRight}</Icon>
        </Link>
      </div>

      <div className="grid flex-1 grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {TOOLS.map((tool) => (
          <Link
            key={tool.to}
            to={tool.to}
            className="ns-card ns-card-interactive motion-press group flex flex-col justify-between p-4 focus-visible:outline-none"
          >
            <div className="flex items-center justify-between gap-2">
              <span className={`flex h-9 w-9 items-center justify-center rounded-lg border ${tool.iconBg} ${tool.iconColor}`}>
                <Icon size={17}>{ICON[tool.icon]}</Icon>
              </span>
              {tool.motif}
            </div>

            <div className="mt-4">
              <div className="flex items-center justify-between gap-1.5">
                <h3 className="truncate font-heading text-sm font-bold text-[var(--color-ns-text)] transition-colors group-hover:text-[var(--color-ns-purple-light)]">
                  {tool.title}
                </h3>
              </div>
              <p className="mt-0.5 text-xs leading-snug text-[var(--color-ns-muted)]">
                {tool.subtitle}
              </p>
              <div className="mt-2.5 flex items-center justify-between">
                <span className="rounded border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] px-1.5 py-0.5 font-mono text-[0.625rem] text-[var(--color-ns-dim)]">
                  {tool.badge}
                </span>
                <span className="text-[var(--color-ns-dim)] transition-all group-hover:translate-x-0.5 group-hover:text-[var(--color-ns-text)]">
                  <Icon size={13}>{ICON.arrowRight}</Icon>
                </span>
              </div>
            </div>
          </Link>
        ))}
      </div>
    </section>
  );
}
