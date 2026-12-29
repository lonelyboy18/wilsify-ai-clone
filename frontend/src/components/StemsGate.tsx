import type { ReactNode } from "react";
import { usePublicConfig } from "../lib/publicMode";
import { useRights } from "./RightsCheck";
import { EmptyState } from "./ui";

/**
 * Stands in front of the stems page, which itself knows nothing about public mode. The server decides (PUBLIC_STEMS and
 * an approved splitter, see backend services/stem_separation.py); with the mode off the page is shown as it always was.
 */
export function StemsGate({ children }: { children: ReactNode }) {
  const { publicMode, stems } = usePublicConfig();
  const rights = useRights();
  if (!stems) {
    return (
      <div className="mx-auto max-w-3xl p-6">
        <EmptyState title="Stem splitter" body="This isn't available in this version of Wilsify." />
      </div>
    );
  }
  if (!publicMode) return <>{children}</>;
  return (
    <>
      <div className="mx-auto max-w-5xl px-4 pt-6 sm:px-6">{rights.box}</div>
      <div inert={!rights.ok} className={rights.ok ? undefined : "opacity-60"}>
        {children}
      </div>
    </>
  );
}
