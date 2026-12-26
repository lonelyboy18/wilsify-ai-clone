import { Link } from "react-router-dom";
import { getFeed, addPost, toggleLike, timeAgo, type CommunityPost } from "../lib/community";
import { getLibrary, type SavedAnalysis } from "../lib/library";

export type CommunityTab = "discover" | "following" | "my-posts";
export { getFeed, addPost, toggleLike, timeAgo, getLibrary };
export type { CommunityPost, SavedAnalysis };

interface LeaderboardUser {
  rank: number;
  name: string;
  instrument: string;
  xp: number;
  avatarBg: string;
}

// Preserved underlying data models for backward-compatibility without misleading active UI
export const TOP_PRACTICERS: LeaderboardUser[] = [
  { rank: 1, name: "Marcus Chen", instrument: "Guitar", xp: 1420, avatarBg: "from-purple-600 to-indigo-600" },
  { rank: 2, name: "Elena Rostova", instrument: "Piano", xp: 1180, avatarBg: "from-blue-600 to-cyan-600" },
  { rank: 3, name: "Wilbur Nathan", instrument: "Guitar", xp: 950, avatarBg: "from-violet-600 to-purple-800" },
  { rank: 4, name: "Jordan Brooks", instrument: "Bass", xp: 740, avatarBg: "from-cyan-600 to-blue-700" },
  { rank: 5, name: "Aria Thorne", instrument: "Ukulele", xp: 620, avatarBg: "from-emerald-600 to-teal-700" },
];

export function Community() {

  return (
    <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6 sm:py-12 md:px-8">
      {/* Main Coming Soon Presentation Card */}
      <div className="ns-card p-8 text-center sm:p-12">
        <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-raised)] text-[var(--color-ns-purple-light)]">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <circle cx="9" cy="8" r="3" />
            <circle cx="17" cy="10" r="2.4" />
            <path d="M3.5 19c.6-3 2.7-4.6 5.5-4.6s4.9 1.6 5.5 4.6" />
            <path d="M14.5 19c.4-2 1.8-3.3 3.8-3.3" />
          </svg>
        </div>

        <div className="mt-4 inline-flex items-center rounded-md border border-[var(--color-ns-border-strong)] bg-[var(--color-ns-raised)] px-2.5 py-0.5 text-[0.6875rem] font-semibold uppercase tracking-wider text-[var(--color-ns-muted)]">
          Coming soon
        </div>

        <h1 className="mt-4 font-heading text-xl font-bold tracking-tight text-[var(--color-ns-text)] sm:text-2xl">
          Community features are coming soon.
        </h1>
        <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-[var(--color-ns-muted)]">
          Share chord analyses, collaborate on arrangements, and track group practice challenges in an upcoming release.
        </p>

        <div className="mt-7 flex flex-wrap justify-center gap-3">
          <Link to="/upload" className="btn-primary text-xs sm:text-sm">
            Analyze a Song
          </Link>
          <Link to="/studio" className="btn-secondary text-xs sm:text-sm">
            Return to Studio
          </Link>
        </div>
      </div>
    </div>
  );
}
