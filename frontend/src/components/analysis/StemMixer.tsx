import { useEffect, useState } from "react";
import { StemFileMixer } from "../stems/StemFileMixer";
import { BusyCard } from "../ui";
import { ALLOWED_EXT, PRESETS, fmtBytes } from "../../lib/stemJob";
import { dismissJob, resultOf, startJob, useJobs, useShownHere } from "../../lib/jobs/store";
import { stemsOf, type StemsJobData } from "../../lib/jobs/stemsJob";
import { useMvp } from "../../lib/MvpContext";
import type { StemResults } from "../../lib/stemJob";

type Mode = "two_stems" | "standard4" | "six_stems";
const MODES: { value: Mode; label: string }[] = [
  { value: "two_stems", label: "2 stems · vocals + music" },
  { value: "standard4", label: "4 stems · vocals, drums, bass, other" },
  { value: "six_stems", label: "6 stems · + guitar, piano (beta)" },
];

/** A file name the backend accepts: the real one when it has a known extension, else one guessed from the MIME type. */
export function uploadName(fileName: string | undefined, mime: string): string {
  const ext = (fileName?.split(".").pop() ?? "").toLowerCase();
  if (fileName && (ALLOWED_EXT as readonly string[]).includes(ext)) return fileName;
  const guess = mime.includes("wav") ? "wav" : mime.includes("webm") ? "webm" : mime.includes("audio/mp4") ? "m4a" : mime.includes("mp4") ? "mp4" : "mp3";
  return `song.${guess}`;
}

/**
 * Splits the song already open on the Analysis page with Demucs (the same
 * backend as the Stems page) and mixes the stems here, so nobody uploads twice.
 */
export function StemMixer({ audioUrl, fileName }: { audioUrl: string; fileName?: string }) {
  const { libraryId } = useMvp();
  const [mode, setMode] = useState<Mode>("standard4");
  const [opening, setOpening] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<StemResults | null>(null);
  // A job of the app: it goes on when this page is left, and its stems are here when the user is back.
  const job = useJobs().findLast((j) => j.kind === "stems" && j.data.page === "/analysis" && j.data.song === (fileName ?? ""));
  useShownHere(job);
  const done = job?.status === "ready" ? job : null;

  useEffect(() => {
    if (!done) return setResults(null);
    let live = true;
    void Promise.resolve(resultOf<StemResults>(done.id) ?? stemsOf(done))
      .then((res) => live && setResults(res))
      .catch(() => live && dismissJob(done.id)); // the server has deleted them
    return () => {
      live = false;
    };
  }, [done]);

  const start = async () => {
    setError(null);
    setOpening(true);
    if (job) dismissJob(job.id);
    try {
      const blob = await fetch(audioUrl).then((r) => r.blob());
      const file = new File([blob], uploadName(fileName, blob.type), { type: blob.type });
      const data: StemsJobData = {
        page: "/analysis", song: fileName ?? "", libraryId, size: file.size, type: file.type,
        request: { upload_id: null, track: file.name, mode, stems: PRESETS[mode], custom_stems: [], format: "wav", quality: "balanced", split_vocals: false, split_drums: false },
      };
      startJob("stems", file.name, data, file);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Separation failed.");
    } finally {
      setOpening(false);
    }
  };

  const busy = opening || job?.status === "running";
  const progress = job?.percent ?? 0;
  const message = job?.detail || "Sending the song to the separator…";
  const problem = error ?? (job?.status === "failed" ? (job.error?.message ?? "Separation failed.") : null);
  return (
    <div className="mt-4">
      <fieldset className="flex flex-wrap gap-2" disabled={busy}>
        <legend className="sr-only">Stems to make</legend>
        {MODES.map((m) => (
          <label
            key={m.value}
            className={`cursor-pointer rounded-lg border px-3 py-1.5 text-xs font-semibold ${
              mode === m.value
                ? "border-[var(--color-ns-purple)] bg-[var(--color-ns-purple)] text-white"
                : "border-[var(--color-ns-border-strong)] text-[var(--color-ns-text)] hover:border-[var(--color-ns-purple-light)]"
            }`}
          >
            <input type="radio" name="analysis-stem-mode" value={m.value} checked={mode === m.value} onChange={() => setMode(m.value)} className="sr-only" />
            {m.label}
          </label>
        ))}
      </fieldset>

      <button type="button" onClick={start} disabled={busy} className="btn-primary mt-3 py-2 text-xs">
        {busy ? (
          <>
            <span className="spinner" />
            <span>Separating… {Math.round(progress)}%</span>
          </>
        ) : (
          <span>{results ? "Run again" : job?.status === "failed" ? "Try again" : "Separate stems"}</span>
        )}
      </button>
      {busy && (
        <div className="mt-3">
          <BusyCard title="Separating the stems…" percent={progress} detail={`${message ? `${message} ` : ""}Takes about as long as the song itself.`} />
        </div>
      )}
      {problem && <p role="alert" className="mt-3 text-xs text-[var(--color-ns-coral)]">{problem}</p>}

      {results && (
        <div className="mt-4">
          {results.notice && <p className="mb-3 text-xs text-[var(--color-ns-amber)]">{results.notice}</p>}
          <StemFileMixer stems={results.stems} />
          <ul className="flex flex-wrap gap-2 text-xs">
            {results.stems.map((s) => (
              <li key={s.id}>
                <a href={s.url} download={s.filename} className="text-[var(--color-ns-purple-light)] underline-offset-2 hover:underline">
                  Download {s.label} ({fmtBytes(s.size_bytes)})
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="mt-3 text-[11px] text-[var(--color-ns-dim)]">
        AI separation (Demucs) on our server. Separation is never perfect: a little of one instrument can be heard in another stem.
      </p>
    </div>
  );
}
