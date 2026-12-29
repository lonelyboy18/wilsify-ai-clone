import { useEffect } from "react";
import { useNavigate } from "react-router-dom";
import "../lib/jobs/analysisJob";
import "../lib/jobs/lyricsJob";
import "../lib/jobs/sheetJob";
import "../lib/jobs/stemsJob";
import { useAuth } from "../lib/auth";
import { dismissJob, resumeJobs, retryJob, useJobs, useShownJobs, type Job, type JobKind } from "../lib/jobs/store";
import { useOpenSong } from "../lib/jobs/useOpenSong";
import { sheetPath } from "../lib/song/sheetData";

const DOING: Record<JobKind, string> = { analysis: "Analysing", sheet: "Making the sheet", notes: "Finding the guitar notes", stems: "Separating the stems", lyrics: "Listening for the lyrics" };
const READY: Record<JobKind, string> = { analysis: "Analysis ready", sheet: "Sheet ready", notes: "Guitar notes ready", stems: "Stems ready", lyrics: "Lyrics ready" };
const FAILED: Record<JobKind, string> = { analysis: "Analysis stopped", sheet: "Sheet not finished", notes: "Guitar notes not finished", stems: "Stems not finished", lyrics: "Lyrics not finished" };

const small = "btn-secondary shrink-0 px-2.5 py-1 text-xs font-semibold";

/** What the server is doing for the user's songs, small, on every page. Nothing here ever changes the page by itself. */
export function JobBar() {
  const { user } = useAuth();
  const jobs = useJobs();
  const shown = useShownJobs();
  const navigate = useNavigate();
  const openSong = useOpenSong();
  const userId = user?.id;
  useEffect(() => {
    if (userId) resumeJobs(userId);
  }, [userId]);

  const visible = jobs.filter((j) => !shown.includes(j.id) && !j.seen);
  if (!visible.length) return null;

  const open = (job: Job) => {
    const songId = typeof job.data.libraryId === "string" ? job.data.libraryId : null;
    if (job.kind === "sheet") return navigate("/sheet"); // the page opens it and takes it off the list
    if (job.kind === "stems" && job.data.page === "/stems") return navigate("/stems");
    if (job.kind === "lyrics") {
      dismissJob(job.id);
      return navigate(sheetPath(songId));
    }
    if (songId) openSong(songId);
    if (job.kind === "analysis") dismissJob(job.id);
    navigate("/analysis");
  };

  return (
    <section aria-label="Songs in progress" className="border-b border-[var(--color-ns-border)] bg-[var(--color-ns-surface)]">
      <ul className="max-h-40 overflow-y-auto">
        {visible.map((job) => {
          const percent = Math.round(job.percent ?? 0);
          return (
            <li key={job.id} className="flex items-center gap-3 px-4 py-2 sm:px-6 md:px-8">
              <div className="min-w-0 flex-1" role={job.status === "running" ? undefined : "status"}>
                <p className="truncate text-xs text-[var(--color-ns-text)] sm:text-[0.8125rem]">
                  <strong className={job.status === "failed" ? "text-[var(--color-ns-red)]" : job.status === "ready" ? "text-[var(--color-ns-mint)]" : ""}>
                    {(job.status === "ready" ? READY : job.status === "failed" ? FAILED : DOING)[job.kind]}
                  </strong>{" "}
                  <span title={job.name}>{job.name}</span>
                </p>
                {job.status === "running" && (
                  <>
                    <div
                      role="progressbar"
                      aria-label={`${DOING[job.kind]} ${job.name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={job.percent === null ? undefined : percent}
                      className="mt-1 h-1.5 overflow-hidden rounded-full bg-[var(--color-ns-border)]"
                    >
                      <div className="h-full rounded-full bg-[var(--color-ns-purple)] transition-[width] duration-300" style={{ width: `${Math.max(2, percent)}%` }} />
                    </div>
                    <p className="mt-0.5 truncate text-[0.6875rem] text-[var(--color-ns-muted)]">{job.detail}</p>
                  </>
                )}
                {job.status === "failed" && <p className="text-[0.6875rem] text-[var(--color-ns-muted)]">{job.error?.message}</p>}
              </div>
              {job.status === "running" && <span className="shrink-0 font-mono text-xs tabular-nums text-[var(--color-ns-text)]">{percent}%</span>}
              {job.status === "running" && (
                <button type="button" className={small} onClick={() => dismissJob(job.id)}>
                  Cancel
                </button>
              )}
              {job.status === "ready" && (
                <button type="button" className="btn-primary shrink-0 px-3 py-1 text-xs font-semibold" onClick={() => open(job)}>
                  Open
                </button>
              )}
              {job.status === "failed" && job.error?.kind !== "file" && (
                <button type="button" className={small} onClick={() => retryJob(job.id)}>
                  Try again
                </button>
              )}
              {job.status !== "running" && (
                <button type="button" aria-label={`Close: ${job.name}`} className="shrink-0 px-1 text-sm text-[var(--color-ns-dim)] hover:text-[var(--color-ns-text)]" onClick={() => dismissJob(job.id)}>
                  ✕
                </button>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
