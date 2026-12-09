/**
 * The scrolling timeline: chord blocks and strum arrows on top, then one lane per instrument
 * (string lines with fret badges, or a piano roll), moving left past a fixed NOW line.
 *
 * Drawn on a canvas in a requestAnimationFrame loop that reads `getNow()` (the <audio>
 * element's currentTime, or the live stream clock) every frame, so scrolling stays smooth at
 * the display's refresh rate however often new data arrives. Only visible slices are drawn
 * (binary search into the sorted slice list).
 *
 * Parallel columns: everything in one slice (its chord change, strum and every note on every
 * string) is drawn at one x, xAt(slice.time); a faint column line joins them.
 */
import { useEffect, useRef } from "react";
import {
  STRING_LABELS,
  chordAtTime,
  computeLayout,
  isMelody,
  noteY,
  pianoY,
  visibleSlices,
  xAt,
} from "../../lib/timeline/model";
import type { Lane, Layout, TimelineState } from "../../lib/timeline/model";
import type { InstrumentNote, InstrumentView, TimelineSlice } from "../../lib/timeline/types";

export interface TimelineCanvasProps {
  getNow: () => number;
  getState: () => TimelineState;
  view: InstrumentView;
  /** "playback": NOW at 30 % with the song ahead; "live": NOW near the right edge. */
  mode: "playback" | "live";
  pxPerSecond?: number;
  height?: number;
  beats?: number[];
}

const PALETTE = {
  bg: "#070d1c",
  lane: "#0d1630",
  grid: "#202e50",
  text: "#f4f6ff",
  muted: "#a5b1cc",
  chord: "#6c4dff",
  passing: "#f5b84b",
  down: "#22c7d9",
  up: "#ff6578",
  pluck: "#55d69a",
  key: "#f5b84b",
  chordTone: "#8b5cf6",
  chordBass: "#4da3ff",
  melody: "#ff6578",
  leftHand: "#4da3ff",
  rightHand: "#8b5cf6",
  playhead: "#f4f6ff",
};

function noteColor(n: InstrumentNote): string {
  if (isMelody(n)) return PALETTE.melody;
  if (n.role === "chord_bass" || n.role === "root" || n.role === "bass") return PALETTE.chordBass;
  return PALETTE.chordTone;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawChords(ctx: CanvasRenderingContext2D, L: Layout, slices: TimelineSlice[], all: TimelineSlice[], now: number, from: number, to: number) {
  // Spans: from each chord change to the next one.
  const spans: { start: number; symbol: string; passing: boolean }[] = [];
  const first = chordAtTime(all, from);
  if (first) spans.push({ start: from, symbol: first.symbol, passing: first.is_passing });
  for (const s of slices) {
    if (s.time < from || !s.chord?.changed) continue;
    if (spans.length && Math.abs(spans[spans.length - 1].start - s.time) < 1e-3) spans.pop();
    spans.push({ start: s.time, symbol: s.chord.symbol, passing: s.chord.is_passing });
  }
  spans.forEach((span, i) => {
    const end = i + 1 < spans.length ? spans[i + 1].start : to;
    if (span.symbol === "N") return;
    const x0 = xAt(L, span.start, now);
    const x1 = xAt(L, end, now);
    const w = Math.max(2, x1 - x0 - 2);
    const active = span.start <= now && now < end;
    ctx.globalAlpha = active ? 1 : 0.7;
    roundRect(ctx, x0 + 1, L.chordTop, w, L.chordHeight, 6);
    if (span.passing) {
      ctx.fillStyle = "rgba(245,184,75,0.18)";
      ctx.fill();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = PALETTE.passing;
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      ctx.fillStyle = active ? PALETTE.chord : "rgba(108,77,255,0.55)";
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = span.passing ? PALETTE.passing : PALETTE.text;
    ctx.font = `${span.passing ? 600 : 700} ${span.passing ? 11 : 13}px "Plus Jakarta Sans", system-ui, sans-serif`;
    ctx.textBaseline = "middle";
    const label = w < 26 && !span.passing ? span.symbol.slice(0, 3) : span.symbol;
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0 + 1, L.chordTop, Math.max(w, 40), L.chordHeight);
    ctx.clip();
    ctx.fillText(label, x0 + 7, L.chordTop + L.chordHeight / 2 + 1);
    ctx.restore();
  });
}

function drawStrum(ctx: CanvasRenderingContext2D, L: Layout, s: TimelineSlice, x: number) {
  const st = s.strum;
  if (!st) return;
  const size = 6 + 8 * Math.min(1, Math.max(0, st.strength));
  const y = L.strumY;
  const color =
    st.articulation === "arpeggio_pluck" ? PALETTE.pluck : st.articulation === "key_strike" ? PALETTE.key : st.direction === "up" ? PALETTE.up : PALETTE.down;
  ctx.fillStyle = color;
  ctx.strokeStyle = color;
  if (st.direction === "down" || st.direction === "up") {
    const dir = st.direction === "down" ? 1 : -1;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y - (dir * size) / 2);
    ctx.lineTo(x, y + (dir * size) / 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - 4, y + (dir * size) / 2 - dir * 4);
    ctx.lineTo(x, y + (dir * size) / 2 + dir);
    ctx.lineTo(x + 4, y + (dir * size) / 2 - dir * 4);
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.arc(x, y, 2 + size / 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawLaneFrame(ctx: CanvasRenderingContext2D, lane: Lane, width: number) {
  ctx.fillStyle = PALETTE.lane;
  roundRect(ctx, 0, lane.top, width, lane.height, 8);
  ctx.fill();
  if (lane.instrument === "piano") {
    for (let m = (lane.minMidi ?? 36); m <= (lane.maxMidi ?? 84); m++) {
      if (m % 12 !== 0) continue;
      const y = pianoY(lane, m);
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    return;
  }
  ctx.strokeStyle = "#34466f";
  lane.strings.forEach((y, i) => {
    ctx.lineWidth = lane.instrument === "bass" ? 1.6 : 0.8 + i * 0.22;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  });
}

function drawLaneLabels(ctx: CanvasRenderingContext2D, lane: Lane) {
  ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
  ctx.textBaseline = "middle";
  if (lane.instrument === "piano") {
    for (let m = (lane.minMidi ?? 36); m <= (lane.maxMidi ?? 84); m += 12) {
      ctx.fillStyle = "rgba(7,13,28,0.85)";
      ctx.fillRect(2, pianoY(lane, m) - 7, 22, 14);
      ctx.fillStyle = PALETTE.muted;
      ctx.fillText(`C${Math.floor(m / 12) - 1}`, 4, pianoY(lane, m));
    }
    return;
  }
  const labels = STRING_LABELS[lane.instrument];
  lane.strings.forEach((y, i) => {
    ctx.fillStyle = "rgba(7,13,28,0.9)";
    ctx.fillRect(2, y - 7, 14, 14);
    ctx.fillStyle = PALETTE.muted;
    ctx.fillText(labels[i], 5, y);
  });
}

function drawNotes(ctx: CanvasRenderingContext2D, L: Layout, lane: Lane, s: TimelineSlice, x: number, now: number) {
  const notes = s.instruments[lane.instrument];
  if (!notes?.length) return;
  for (const n of notes) {
    const y = noteY(lane, n);
    if (y === null) continue;
    const sounding = s.time <= now && now < s.time + n.duration;
    const color = noteColor(n);
    const len = Math.max(2, n.duration * L.pxPerSecond);
    if (lane.instrument === "piano") {
      const h = Math.max(3, lane.height / ((lane.maxMidi ?? 84) - (lane.minMidi ?? 36) + 1) - 1);
      ctx.globalAlpha = sounding ? 1 : 0.8;
      ctx.fillStyle = isMelody(n) ? PALETTE.melody : n.hand === "left" ? PALETTE.leftHand : PALETTE.rightHand;
      roundRect(ctx, x, y - h / 2, len, h, Math.min(3, h / 2));
      ctx.fill();
      ctx.globalAlpha = 1;
      continue;
    }
    // Sustain trail along the string, then the fret badge at the column's x.
    ctx.globalAlpha = 0.28;
    ctx.fillStyle = color;
    ctx.fillRect(x, y - 2, len, 4);
    ctx.globalAlpha = 1;
    const r = 9;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = sounding ? color : "#101a34";
    ctx.fill();
    ctx.lineWidth = isMelody(n) ? 2.4 : 1.6;
    ctx.strokeStyle = color;
    ctx.stroke();
    ctx.fillStyle = PALETTE.text;
    ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(n.fret ?? "·"), x, y + 0.5);
    ctx.textAlign = "left";
  }
}

export function TimelineCanvas({ getNow, getState, view, mode, pxPerSecond = 160, height = 460, beats }: TimelineCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const props = useRef({ getNow, getState, view, mode, pxPerSecond, beats });
  // The draw loop reads the latest props through this ref (it is not restarted when they change).
  useEffect(() => {
    props.current = { getNow, getState, view, mode, pxPerSecond, beats };
  }, [getNow, getState, view, mode, pxPerSecond, beats]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    const ctx = canvas?.getContext?.("2d") ?? null;
    if (!canvas || !wrap || !ctx) return; // no canvas support (tests): nothing to draw
    let raf = 0;
    let width = wrap.clientWidth || 800;
    const dpr = window.devicePixelRatio || 1;
    const resize = () => {
      width = wrap.clientWidth || 800;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };
    resize();
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    observer?.observe(wrap);

    const draw = () => {
      const { getNow: nowFn, getState: stateFn, view: v, mode: m, pxPerSecond: pps, beats: bts } = props.current;
      const now = nowFn();
      const state = stateFn();
      const L = computeLayout(width, height, v, pps, m === "live" ? 0.85 : 0.3);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = PALETTE.bg;
      ctx.fillRect(0, 0, width, height);

      const from = now - L.playheadX / pps;
      const to = now + (width - L.playheadX) / pps;
      for (const lane of L.lanes) drawLaneFrame(ctx, lane, width);

      if (bts?.length) {
        ctx.strokeStyle = "rgba(52,70,111,0.45)";
        ctx.lineWidth = 1;
        for (const b of bts) {
          if (b < from || b > to) continue;
          const x = xAt(L, b, now);
          ctx.beginPath();
          ctx.moveTo(x, L.lanes[0]?.top ?? 0);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
      }

      // Not analysed yet (a file still streaming in): shade the part of the song still to come.
      if (m === "playback" && !state.complete && state.analysedUntil < to) {
        const x = Math.max(0, xAt(L, state.analysedUntil, now));
        ctx.fillStyle = "rgba(7,13,28,0.6)";
        ctx.fillRect(x, 0, width - x, height);
        ctx.fillStyle = PALETTE.muted;
        ctx.font = '600 11px "Plus Jakarta Sans", system-ui, sans-serif';
        if (width - x > 140) ctx.fillText("Analysing…", x + 10, height - 12);
      }

      const vis = visibleSlices(state.slices, from - 2, to);
      drawChords(ctx, L, vis, state.slices, now, from, to);
      for (const s of vis) {
        if (s.time < from - 1) continue;
        const x = xAt(L, s.time, now);
        const items = (s.strum ? 1 : 0) + (s.chord?.changed ? 1 : 0) + Object.values(s.instruments).reduce((a, n) => a + (n?.length ?? 0), 0);
        if (items >= 2) {
          ctx.strokeStyle = "rgba(244,246,255,0.10)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x, L.chordTop + L.chordHeight);
          ctx.lineTo(x, height);
          ctx.stroke();
        }
        drawStrum(ctx, L, s, x);
        for (const lane of L.lanes) drawNotes(ctx, L, lane, s, x, now);
      }
      for (const lane of L.lanes) drawLaneLabels(ctx, lane);

      ctx.strokeStyle = PALETTE.playhead;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(L.playheadX, 0);
      ctx.lineTo(L.playheadX, height);
      ctx.stroke();
      ctx.fillStyle = PALETTE.playhead;
      ctx.font = '700 9px "Plus Jakarta Sans", system-ui, sans-serif';
      ctx.fillText("NOW", L.playheadX + 4, height - 8);
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      observer?.disconnect();
    };
  }, [height]);

  return (
    <div ref={wrapRef} className="w-full overflow-hidden rounded-2xl border border-[var(--color-ns-border)]">
      <canvas ref={canvasRef} role="img" aria-label="Scrolling chord, strum and note timeline" />
    </div>
  );
}
