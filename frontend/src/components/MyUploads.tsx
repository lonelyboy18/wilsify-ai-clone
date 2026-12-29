import { useCallback, useEffect, useState } from "react";
import { API_URL } from "../lib/apiUrl";
import { apiFetch, UPLOADS_CHANGED, usePublicConfig } from "../lib/publicMode";

interface ServerSong {
  fileHash: string;
  name: string;
  busy: boolean;
  /** Seconds since 1970. */
  deletedBy: number;
}

const clockTime = (seconds: number) => new Date(seconds * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

/** The user's songs that are still on the server, each with "Delete now". Shows nothing when public mode is off. */
export function MyUploads({ className = "" }: { className?: string }) {
  const { publicMode, keepHours } = usePublicConfig();
  const [songs, setSongs] = useState<ServerSong[]>([]);
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await apiFetch(`${API_URL}/api/uploads`);
      if (res.ok) setSongs(((await res.json()) as { uploads: ServerSong[] }).uploads);
    } catch {
      // offline: the list stays as it was
    }
  }, []);

  useEffect(() => {
    if (!publicMode) return;
    void load();
    const refresh = () => void load();
    window.addEventListener(UPLOADS_CHANGED, refresh);
    return () => window.removeEventListener(UPLOADS_CHANGED, refresh);
  }, [publicMode, load]);

  async function remove(song: ServerSong) {
    setMessage(null);
    try {
      const res = await apiFetch(`${API_URL}/api/uploads/${song.fileHash}`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) throw new Error();
      const { status } = res.ok ? ((await res.json()) as { status: string }) : { status: "deleted" };
      setMessage(
        status === "deleting"
          ? `"${song.name}" is hidden now and will be deleted as soon as the running job has finished with it.`
          : `"${song.name}" and everything made from it were deleted from our server.`,
      );
    } catch {
      setMessage(`Couldn't delete "${song.name}". Check your connection and try again.`);
    }
    await load();
  }

  if (!publicMode || (!songs.length && !message)) return null;
  return (
    <section aria-label="Your songs on our server" className={`rounded-2xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-4 ${className}`}>
      <h2 className="text-sm font-semibold text-[var(--color-ns-text)]">Your songs on our server</h2>
      <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
        Only you can open them. They are deleted {keepHours} hours after you last use them. Your saved chords stay in My songs.
      </p>
      <ul className="mt-2 space-y-2">
        {songs.map((s) => (
          <li key={s.fileHash} className="flex items-center justify-between gap-3 rounded-xl bg-[var(--color-ns-raised)] px-3 py-2">
            <span className="min-w-0">
              <span className="block truncate text-xs font-semibold text-[var(--color-ns-text)]">{s.name}</span>
              <span className="block text-[11px] text-[var(--color-ns-muted)]">{s.busy ? "In use" : `Deleted by ${clockTime(s.deletedBy)}`}</span>
            </span>
            <button type="button" onClick={() => void remove(s)} aria-label={`Delete ${s.name} now`} className="btn-secondary shrink-0 px-3 py-1.5 text-xs font-semibold">
              Delete now
            </button>
          </li>
        ))}
      </ul>
      {message && (
        <p role="status" className="mt-2 text-xs text-[var(--color-ns-text)]">
          {message}
        </p>
      )}
    </section>
  );
}
