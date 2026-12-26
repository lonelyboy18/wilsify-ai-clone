import { useId } from "react";
import { MARK_DETAILS, MARK_SHAPE, MARK_VIEWBOX, WORDMARK_AI, WORDMARK_VIEWBOX, WORDMARK_WILSIFY } from "./logoPaths";

/** The Wilsify AI logo: the instrument "W", with or without the script name. `size` is the height of the mark. */
export function Logo({ size = 32, withText = true }: { size?: number; withText?: boolean }) {
  const gradient = useId();
  return (
    <span className="logo inline-flex items-center gap-2.5">
      <svg height={size} viewBox={MARK_VIEWBOX} className="logo-mark flex-shrink-0" style={{ width: size * 1.722 }} role={withText ? undefined : "img"} aria-hidden={withText || undefined} aria-label={withText ? undefined : "Wilsify AI"}>
        <defs>
          <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="35" y1="106" x2="180" y2="5">
            <stop offset="0" stopColor="light-dark(#0E2D82, #336EEE)" />
            <stop offset="0.55" stopColor="light-dark(#1F6BDD, #4AA2FF)" />
            <stop offset="1" stopColor="light-dark(#51C1FC, #95E3FF)" />
          </linearGradient>
        </defs>
        <path d={MARK_SHAPE} fill={`url(#${gradient})`} fillRule="evenodd" />
        <path d={MARK_DETAILS} fill="light-dark(#06123D, #17307A)" fillRule="evenodd" />
      </svg>
      {withText && (
        <svg height={size * 0.78} viewBox={WORDMARK_VIEWBOX} className="flex-shrink-0" style={{ width: size * 0.78 * 4.157 }} role="img" aria-label="Wilsify AI">
          <path d={WORDMARK_WILSIFY} fill="light-dark(#0B1B4D, #FFFFFF)" fillRule="evenodd" />
          <path d={WORDMARK_AI} fill="light-dark(#1E9BE0, #7FDCFF)" fillRule="evenodd" />
        </svg>
      )}
    </span>
  );
}
