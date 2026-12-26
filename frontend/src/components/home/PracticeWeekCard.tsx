import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { ICON, Icon } from "./icons";
import { formatMinutes, type DayStat } from "./homeUtils";
import { useSettings } from "../../lib/settings/settingsContext";
import { AnimatedNumber } from "../Motion";

interface PracticeWeekCardProps {
  week: DayStat[];
  weekSeconds: number;
  streak: number;
  xp: number;
  hasAnyPractice: boolean;
}

function StatItem({
  label,
  value,
  subtext,
}: {
  label: string;
  value: ReactNode;
  subtext: string;
}) {
  return (
    <div className="flex flex-col">
      <span className="text-[0.6562rem] font-medium uppercase tracking-wider text-[var(--color-ns-dim)]">{label}</span>
      <p className="mt-1 font-heading text-lg font-bold tabular-nums text-[var(--color-ns-text)]">{value}</p>
      <p className="text-[0.6562rem] text-[var(--color-ns-dim)]">{subtext}</p>
    </div>
  );
}

function GoalRing({ pct, done }: { pct: number; done: boolean }) {
  const r = 20;
  const c = 2 * Math.PI * r;
  const offset = c - (Math.max(4, pct) / 100) * c;
  return (
    <div className="relative flex h-12 w-12 flex-shrink-0 items-center justify-center" aria-hidden="true">
      <svg width="48" height="48" viewBox="0 0 48 48" className="-rotate-90">
        <circle cx="24" cy="24" r={r} fill="none" stroke="var(--color-ns-border)" strokeWidth="3.5" />
        <circle
          cx="24"
          cy="24"
          r={r}
          fill="none"
          stroke={done ? "var(--color-ns-mint)" : "var(--color-ns-purple-light)"}
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={offset}
          className="transition-[stroke-dashoffset] duration-700 ease-out"
        />
      </svg>
      <span className="absolute font-mono text-[0.625rem] font-bold tabular-nums text-[var(--color-ns-text)]">
        {pct}%
      </span>
    </div>
  );
}

export function PracticeWeekCard({ week, weekSeconds, streak, xp, hasAnyPractice }: PracticeWeekCardProps) {
  const streakUnit = streak === 1 ? "day" : "days";
  const max = Math.max(...week.map((d) => d.seconds), 60);

  const { settings } = useSettings();
  const goal = settings.practice.dailyGoalMinutes;
  const todayMinutes = Math.floor((week.find((d) => d.isToday)?.seconds ?? 0) / 60);
  const goalPct = Math.min(100, Math.round((todayMinutes / goal) * 100));
  const goalDone = todayMinutes >= goal;

  return (
    <section aria-labelledby="practice-week-title" className="ns-card flex h-full flex-col justify-between p-5 sm:p-6">
      <div>
        {/* Header with Radial Goal Ring */}
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <GoalRing pct={goalPct} done={goalDone} />
            <div className="min-w-0">
              <h2 id="practice-week-title" className="font-heading text-[0.9375rem] font-bold text-[var(--color-ns-text)]">
                Your Practice This Week
              </h2>
              <p className="truncate text-xs text-[var(--color-ns-muted)]">
                {goalDone
                  ? "Daily goal reached — nice work!"
                  : `Today's goal: ${todayMinutes} / ${goal} min`}
              </p>
            </div>
          </div>
          <Link
            to="/dashboard"
            aria-label="Open full practice analytics"
            className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] text-[var(--color-ns-muted)] transition-colors hover:border-[var(--color-ns-border-strong)] hover:text-[var(--color-ns-text)]"
          >
            <Icon size={14}>{ICON.arrowRight}</Icon>
          </Link>
        </div>

        {/* 3 Metric Columns */}
        <div className="mt-4 grid grid-cols-3 gap-2.5 rounded-xl border border-[var(--color-ns-border)]/70 bg-[var(--color-ns-bg-2)]/70 p-3">
          <StatItem
            label="Practice"
            value={<AnimatedNumber value={weekSeconds} format={(s) => formatMinutes(Math.round(s))} />}
            subtext="this week"
          />
          <StatItem
            label="Streak"
            value={<AnimatedNumber value={streak} format={(n) => `${Math.round(n)} ${streakUnit}`} />}
            subtext="consecutive"
          />
          <StatItem
            label="Total XP"
            value={<AnimatedNumber value={xp} format={(n) => `${Math.round(n)} XP`} />}
            subtext="mastery"
          />
        </div>
      </div>

      {/* Calibrated Studio VU-Style Weekly Bars */}
      <div className="my-4">
        <div className="flex h-24 items-end justify-between gap-2 px-0.5" role="img" aria-label="Practice minutes per day">
          {week.map((day) => {
            const pct = day.seconds > 0 ? Math.max(16, Math.round((day.seconds / max) * 100)) : 0;
            const isHighlight = day.isToday && day.seconds > 0;

            return (
              <div key={day.label} className="group flex h-full flex-1 flex-col items-center justify-end gap-1.5">
                <div className="relative flex w-full max-w-[20px] flex-1 items-end overflow-hidden rounded-md border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] p-[2px]">
                  <div
                    className={`w-full rounded-[4px] transition-all duration-500 ease-out ${
                      pct === 0
                        ? "bg-[var(--color-ns-border)]/60"
                        : isHighlight
                        ? "bg-gradient-to-t from-[var(--color-ns-purple)] to-[var(--color-violet-soft)]"
                        : "bg-[var(--color-ns-purple)]/75 group-hover:bg-[var(--color-ns-purple-light)]"
                    }`}
                    style={{ height: pct === 0 ? "4px" : `${pct}%` }}
                    title={`${day.label}: ${formatMinutes(day.seconds)}`}
                  />
                </div>
                <span
                  className={`font-mono text-[0.6562rem] font-semibold ${
                    day.isToday ? "text-[var(--color-ns-purple-light)]" : "text-[var(--color-ns-dim)]"
                  }`}
                >
                  {day.label}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Next step */}
      <Link
        to={hasAnyPractice ? "/dashboard" : "/practice"}
        className="motion-press flex items-center justify-between rounded-xl border border-[var(--color-ns-border-strong)]/80 bg-[var(--color-ns-raised)] px-3.5 py-2.5 text-xs font-semibold text-[var(--color-ns-text)] transition-colors hover:border-[var(--color-ns-purple-light)]/50 hover:bg-[var(--color-ns-hover)]"
      >
        <span>{hasAnyPractice ? "View practice analytics" : "Start a practice session"}</span>
        <Icon size={14} className="text-[var(--color-ns-purple-light)]">{ICON.arrowRight}</Icon>
      </Link>
    </section>
  );
}
