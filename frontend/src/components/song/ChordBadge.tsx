import { chordColors, displayChord } from "../../lib/chordSync";

interface ChordBadgeProps {
  /** The text to show (already transposed / simplified). */
  label: string;
  /** Used only for the colour, so a chord keeps its colour while it is transposed. */
  colorKey: string;
  active?: boolean;
  /** Low-confidence detection: shown with a dotted underline and a hint. */
  uncertain?: boolean;
  /** Suggested for feel, not detected: shown with a + and a dashed edge. */
  idea?: boolean;
  selected?: boolean;
  fontSize: number;
  title?: string;
  onClick?: () => void;
}

function isPassingOrSlash(symbol: string): boolean {
  return symbol.includes("/") || /dim|aug|alt|sus2|b5|#5|add9/i.test(symbol);
}

/** One chord above its lyric. A real button: keyboard reachable, announces its state. */
export function ChordBadge({ label, colorKey, active, uncertain, idea, selected, fontSize, title, onClick }: ChordBadgeProps) {
  const c = chordColors(colorKey);
  const isPassing = isPassingOrSlash(label) || isPassingOrSlash(colorKey);

  // Palette: Main chords: blue tone. Passing/slash/filler chords: distinct amber tone.
  const badgeColors = isPassing
    ? {
        fg: "light-dark(#8a4b00, #ffc655)",
        bg: "light-dark(#ffe9bd, rgba(255, 180, 35, 0.16))",
        border: "light-dark(#ffcf70, rgba(255, 180, 35, 0.4))",
        activeBg: "light-dark(#a85c00, #ffb423)",
        activeGlow: "0 0 0 3px rgba(255, 180, 35, 0.35)",
      }
    : {
        fg: "light-dark(#1456e0, #9cc0ff)",
        bg: "light-dark(#e1ecff, rgba(143, 180, 255, 0.16))",
        border: "light-dark(#bfd7ff, rgba(143, 180, 255, 0.35))",
        activeBg: "light-dark(#1456e0, #9cc0ff)",
        activeGlow: "0 0 0 3px rgba(20, 86, 224, 0.25)",
      };

  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      aria-pressed={selected}
      data-active={active || undefined}
      className="chord-badge rounded-md px-1.5 font-bold leading-tight tracking-tight focus-visible:outline-2 focus-visible:outline-offset-2"
      style={{
        fontSize,
        fontFamily: "'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, monospace",
        color: active ? "light-dark(#ffffff, #0b1020)" : badgeColors.fg,
        background: active ? badgeColors.activeBg : badgeColors.bg,
        border: `1px ${idea ? "dashed" : "solid"} ${active ? "transparent" : badgeColors.border}`,
        boxShadow: active ? badgeColors.activeGlow : undefined,
        outline: selected && !active ? `1.5px dashed ${c.border}` : undefined,
        outlineOffset: selected && !active ? -1 : undefined,
        transform: active ? "scale(1.18)" : undefined,
        transition: "transform 120ms ease, background-color 120ms ease, box-shadow 120ms ease",
        textDecoration: uncertain ? "underline dotted" : undefined,
        textUnderlineOffset: 3,
      }}
    >
      {idea ? "+" : ""}
      {displayChord(label)}
      {uncertain && (
        <sup aria-hidden="true" className="ml-0.5 text-[0.65em] font-semibold opacity-70">
          ?
        </sup>
      )}
    </button>
  );
}
