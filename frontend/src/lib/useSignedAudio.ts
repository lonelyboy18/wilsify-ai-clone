import { useCallback, useEffect, useRef, useState } from "react";
import { API_URL } from "./apiUrl";
import { apiFetch, usePublicConfig } from "./publicMode";

const RENEW_PAUSE_MS = 3000;

/**
 * The address a plain <audio> element can play for a song's copy on the server.
 *
 * Public mode: the copy is private, and an <audio> element can't send the sign-in. So this asks the server (with the
 * sign-in in a header) for a link that only opens this file and dies after some minutes. Call `renew` when the player
 * reports an error: the new link takes over and the playback clock continues where it was. Any other address, and every
 * address with public mode off, is returned as it is.
 */
export function useSignedAudio(address: string | null): { url: string | null; renew: () => void } {
  const { publicMode } = usePublicConfig();
  const path = publicMode && address?.startsWith(`${API_URL}/api/audio/`) ? address.slice(API_URL.length) : null;
  const [signed, setSigned] = useState<{ path: string; url: string | null } | null>(null);
  const askedAt = useRef(0);

  const ask = useCallback(async (p: string) => {
    askedAt.current = Date.now();
    try {
      const res = await apiFetch(`${API_URL}${p}/link`, { method: "POST" });
      // Not there any more (deleted, or its time is up): say there is no audio instead of showing a broken player.
      if (!res.ok) return setSigned({ path: p, url: null });
      const { url } = (await res.json()) as { url: string };
      setSigned({ path: p, url: `${API_URL}${url}` });
    } catch {
      // offline: the next error or visit asks again
    }
  }, []);

  useEffect(() => {
    if (path) void ask(path);
  }, [path, ask]);

  const renew = useCallback(() => {
    // The pause stops a file that really can't be played from asking for links forever.
    if (path && Date.now() - askedAt.current > RENEW_PAUSE_MS) void ask(path);
  }, [path, ask]);

  if (!path) return { url: address, renew };
  return { url: signed?.path === path ? signed.url : null, renew };
}
