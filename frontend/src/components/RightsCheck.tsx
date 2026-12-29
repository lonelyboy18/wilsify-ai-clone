import { useState } from "react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { confirmRights, usePublicConfig } from "../lib/publicMode";

/** The tick every upload needs in public mode. `ok` is always true, and `box` empty, when the mode is off. */
export function useRights(disabled = false): { ok: boolean; box: ReactNode; reset: () => void } {
  const { publicMode, keepHours, maxHours } = usePublicConfig();
  const [ticked, setTicked] = useState(false);
  if (!publicMode) return { ok: true, box: null, reset: () => {} };
  return {
    ok: ticked,
    reset: () => setTicked(false),
    box: (
      <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-card)] p-3.5">
        <input
          type="checkbox"
          checked={ticked}
          disabled={disabled}
          onChange={(e) => {
            setTicked(e.target.checked);
            if (e.target.checked) confirmRights();
          }}
          className="ns-check mt-0.5"
        />
        <span className="text-xs leading-relaxed text-[var(--color-ns-muted)]">
          <strong className="text-[var(--color-ns-text)]">I have the right to use this file.</strong> It stays private to you and is
          deleted {keepHours} hours after you last use it, at most {maxHours} hours after the upload.{" "}
          <Link to="/terms" className="underline">
            Terms
          </Link>
        </span>
      </label>
    ),
  };
}
