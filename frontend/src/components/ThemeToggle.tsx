import { useEffect, useRef } from "react";
import { flushSync } from "react-dom";
import { useSettings } from "../lib/settings/settingsContext";

const STRING_MS = 1500;
const stringPath = (bend: number) => `M4 19Q34 ${(19 + bend).toFixed(1)} 64 19`;

/** Light/dark switch: a guitar pick that slides along a string and plucks it. The new theme opens as a circle from here. */
export function ThemeToggle() {
  const { resolvedTheme, update, reduceMotion } = useSettings();
  const string = useRef<SVGPathElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const frame = useRef(0);
  const dark = resolvedTheme === "dark";
  const label = dark ? "Switch to light theme" : "Switch to dark theme";

  useEffect(() => () => cancelAnimationFrame(frame.current), []);

  function pluck() {
    cancelAnimationFrame(frame.current);
    const began = performance.now();
    const step = (now: number) => {
      const t = Math.max(0, now - began) / STRING_MS;
      const bend = t < 1 ? 22 * Math.sin(t * Math.PI * 11) * (1 - t) ** 2 : 0;
      string.current?.setAttribute("d", stringPath(bend));
      if (t < 1) frame.current = requestAnimationFrame(step);
    };
    frame.current = requestAnimationFrame(step);
  }

  function toggle() {
    const apply = () => update("app", { appearance: dark ? "light" : "dark" });
    if (reduceMotion) {
      apply();
      return;
    }
    pluck();
    const box = button.current?.getBoundingClientRect();
    if (!box || typeof document.startViewTransition !== "function") {
      apply();
      return;
    }
    const root = document.documentElement.style;
    root.setProperty("--reveal-x", `${box.left + box.width / 2}px`);
    root.setProperty("--reveal-y", `${box.top + box.height / 2}px`);
    document.startViewTransition(() => flushSync(apply));
  }

  return (
    <button
      ref={button}
      type="button"
      onClick={toggle}
      aria-label={label}
      title={label}
      className="group relative h-10 w-[70px] shrink-0 overflow-hidden rounded-xl border border-[var(--color-ns-border)] bg-[var(--color-ns-bg-2)] transition-colors hover:border-[var(--color-ns-border-strong)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-ns-purple-light)]"
    >
      <svg width="68" height="38" viewBox="0 0 68 38" className="absolute inset-0" fill="none" aria-hidden="true">
        <path ref={string} d={stringPath(0)} stroke="light-dark(#8db6ff, #4a70cf)" strokeWidth="2" strokeLinecap="round" />
      </svg>
      <span
        className="absolute left-1 top-1 h-[30px] w-[30px] transition-transform duration-[1000ms] ease-[cubic-bezier(0.45,0.05,0.2,1)]"
        style={{ transform: dark ? "translateX(30px) rotate(360deg)" : undefined }}
      >
        <svg width="30" height="30" viewBox="0 0 30 30" className="transition-transform duration-200 group-hover:-rotate-12" aria-hidden="true">
          <path d="M5.2 5.6C10.5 2 19.5 2 24.8 5.6c2.4 1.7 2.3 4.4 1.3 7.2C24 18.7 20.3 24 16.6 27.6c-1 1-2.2 1-3.2 0C9.7 24 6 18.7 3.9 12.8 2.9 10 2.8 7.3 5.2 5.600Z" fill={dark ? "#ffb423" : "#1456e0"} />
          {dark ? (
            <path d="M19.6 14.300A5.6 5.6 0 0 1 12.7 7.400a5.6 5.6 0 1 0 6.9 6.900Z" fill="#0a1b3d" />
          ) : (
            <g stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round">
              <circle cx="15" cy="12" r="2.6" fill="#ffffff" stroke="none" />
              <path d="M15 6.200v.8M15 17v.8M9.2 12h.8M20 12h.8M10.9 7.900l.6.6M18.5 15.500l.6.6M19.1 7.900l-.6.6M11.5 15.500l-.6.6" />
            </g>
          )}
        </svg>
      </span>
    </button>
  );
}
