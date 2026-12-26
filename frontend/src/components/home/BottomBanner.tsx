import { Link } from "react-router-dom";
import { ICON, Icon } from "./icons";

export function BottomBanner() {
  return (
    <section
      aria-label="Practice mode callout"
      className="ns-card flex flex-col items-start justify-between gap-4 p-5 sm:flex-row sm:items-center sm:px-6"
    >
      <div className="flex items-start gap-3.5 sm:items-center">
        <span className="flex h-10 w-10 flex-shrink-0 items-center justify-center rounded-xl border border-[var(--color-ns-purple)]/25 bg-[var(--color-ns-purple)]/12 text-[var(--color-ns-purple-light)]">
          <Icon size={18}>{ICON.studio}</Icon>
        </span>
        <div>
          <h2 className="font-heading text-base font-bold tracking-tight text-[var(--color-ns-text)]">
            Turn analyzed tracks into focused practice sessions
          </h2>
          <p className="mt-0.5 text-xs text-[var(--color-ns-muted)] sm:text-sm">
            Slow down hard transitions, loop bars with a drift-free metronome, and track live accuracy.
          </p>
        </div>
      </div>

      <Link
        to="/practice"
        className="ns-btn-secondary flex-shrink-0 px-4 py-2 text-xs sm:text-sm"
      >
        <span>Open Practice Studio</span>
        <Icon size={14}>{ICON.arrowRight}</Icon>
      </Link>
    </section>
  );
}
