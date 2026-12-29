import { useEffect, useRef } from "react";
import { STRINGS, type PlayedNote } from "../../lib/guitar/fretting";

const DOTS = [3, 5, 7, 9, 12, 15, 17, 19, 21];
const LEFT = 26;
const TOP = 12;
const ROW = 20;
const FRET = 46;

const x = (fret: number) => (fret === 0 ? LEFT - 12 : LEFT + (fret - 0.5) * FRET);

/** The neck seen as on the TAB (thin E on top): what sounds now, and faintly the next notes. */
export function GuitarNeck({ now, next, highest, capo }: { now: PlayedNote[]; next: PlayedNote[]; highest: number; capo: number }) {
  const frets = Math.max(12, Math.min(22, highest));
  const y = (string: number) => TOP + (string - 1) * ROW;
  const width = LEFT + frets * FRET + 6;
  // On a phone the neck is wider than the screen: keep the hand in view.
  const box = useRef<HTMLDivElement>(null);
  const hand = now.find((n) => n.fret > 0)?.fret ?? null;
  useEffect(() => {
    const el = box.current;
    if (!el || hand === null || el.scrollWidth <= el.clientWidth) return;
    const at = (x(hand) / width) * el.scrollWidth;
    if (at < el.scrollLeft + 40 || at > el.scrollLeft + el.clientWidth - 40) el.scrollLeft = at - el.clientWidth / 2;
  }, [hand, width]);
  const dot = (n: PlayedNote, on: boolean) => (
    <g key={`${on}${n.index}`} opacity={on ? 1 : 0.35} data-testid={on ? "neck-now" : "neck-next"}>
      <circle cx={x(n.fret)} cy={y(n.string)} r={9} fill={on ? "var(--color-ns-purple)" : "var(--color-ns-bg)"} stroke="var(--color-ns-purple-light)" strokeWidth={1.5} />
      <text x={x(n.fret)} y={y(n.string) + 3.8} textAnchor="middle" fontSize={11} fontWeight={700} fill={on ? "#fff" : "var(--color-ns-text)"}>{n.fret}</text>
    </g>
  );
  return (
    <div ref={box} className="mt-3 overflow-x-auto rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg)] p-2">
      <svg role="img" aria-label={now.length ? `Guitar neck: ${now.map((n) => `string ${n.string} fret ${n.fret}`).join(", ")}` : "Guitar neck"}
        viewBox={`0 0 ${width} ${y(6) + 26}`} className="block h-auto w-full" style={{ minWidth: frets * 34 }}>
        {DOTS.filter((f) => f <= frets).map((f) => (
          <circle key={f} cx={x(f)} cy={(y(3) + y(4)) / 2} r={3.5} fill="var(--color-ns-border-bright)" />
        ))}
        {Array.from({ length: frets + 1 }, (_, f) => (
          <line key={f} x1={LEFT + f * FRET} x2={LEFT + f * FRET} y1={y(1)} y2={y(6)} stroke="var(--color-ns-border-bright)" strokeWidth={f === 0 ? 5 : 1.5} />
        ))}
        {STRINGS.map((s) => (
          <line key={s} x1={LEFT} x2={LEFT + frets * FRET} y1={y(s)} y2={y(s)} stroke="var(--color-ns-muted)" strokeWidth={0.6 + s * 0.25} />
        ))}
        {DOTS.filter((f) => f <= frets).map((f) => (
          <text key={f} x={x(f)} y={y(6) + 22} textAnchor="middle" fontSize={11} fill="var(--color-ns-muted)">{f}</text>
        ))}
        {capo > 0 && <text x={2} y={y(6) + 22} fontSize={11} fill="var(--color-ns-muted)">Capo {capo}</text>}
        {next.filter((n) => !now.some((m) => m.string === n.string && m.fret === n.fret)).map((n) => dot(n, false))}
        {now.map((n) => dot(n, true))}
      </svg>
    </div>
  );
}
