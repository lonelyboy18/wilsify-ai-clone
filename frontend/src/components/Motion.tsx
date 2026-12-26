import { useEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";

/** Checks both OS reduced-motion preference and the in-app Settings → Reduce Motion toggle. */
export function isReducedMotion(): boolean {
  if (typeof window === "undefined") return true;
  if (document.documentElement.getAttribute("data-reduce-motion") === "true") return true;
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Route-level entrance wrapper. Uses transform + opacity only so it never causes layout shift.
 */
export function PageTransition({ routeKey, children }: { routeKey: string; children: ReactNode }) {
  return (
    <div key={routeKey} className="motion-page-enter min-w-0 flex-1">
      {children}
    </div>
  );
}

/**
 * Scroll-triggered reveal (fade + subtle 10px rise). Plays once when scrolled into view,
 * and falls back to immediately visible if IntersectionObserver is unavailable or reduced-motion is on.
 */
export function Reveal({
  children,
  delay = 0,
  className = "",
  immediate = false,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
  /** Skip IntersectionObserver and animate immediately on mount (best for above-the-fold hero items). */
  immediate?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(() => immediate || isReducedMotion() || typeof IntersectionObserver === "undefined");

  useEffect(() => {
    if (visible) return;
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { rootMargin: "0px 0px -32px 0px", threshold: 0.05 },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [visible]);

  const style: CSSProperties =
    delay > 0 ? { transitionDelay: `${delay}ms`, animationDelay: `${delay}ms` } : {};

  if (immediate) {
    return (
      <div className={`motion-enter ${className}`} style={style}>
        {children}
      </div>
    );
  }

  return (
    <div
      ref={ref}
      className={`motion-reveal ${visible ? "is-visible" : ""} ${className}`}
      style={style}
    >
      {children}
    </div>
  );
}

/**
 * Smooth ease-out counter for numeric stats (minutes, XP, streak, BPM, chord counts).
 * Respects reduced-motion and uses tabular-nums so digits never jitter horizontally.
 */
export function AnimatedNumber({
  value,
  duration = 650,
  format = (n) => String(Math.round(n)),
  className = "",
}: {
  value: number;
  duration?: number;
  format?: (n: number) => string;
  className?: string;
}) {
  const safeTarget = Number.isFinite(value) ? value : 0;
  const [display, setDisplay] = useState(() => (isReducedMotion() || safeTarget === 0 ? safeTarget : 0));
  const prevRef = useRef<number>(isReducedMotion() || safeTarget === 0 ? safeTarget : 0);

  useEffect(() => {
    if (isReducedMotion() || typeof requestAnimationFrame === "undefined") {
      prevRef.current = safeTarget;
      setDisplay(safeTarget);
      return;
    }
    const from = prevRef.current;
    const delta = safeTarget - from;
    if (Math.abs(delta) < 0.01) {
      setDisplay(safeTarget);
      return;
    }

    let rafId = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      // Cubic ease-out for crisp deceleration
      const eased = 1 - Math.pow(1 - t, 3);
      const next = from + delta * eased;
      setDisplay(next);
      if (t < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        prevRef.current = safeTarget;
        setDisplay(safeTarget);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [safeTarget, duration]);

  return <span className={`tabular-nums ${className}`}>{format(display)}</span>;
}
