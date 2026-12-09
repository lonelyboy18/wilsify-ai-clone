import { render, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { emptyTimeline } from "../../lib/timeline/model";
import type { TimelineState } from "../../lib/timeline/model";
import { TimelineCanvas } from "./TimelineCanvas";

/** A 2D context that records every call (jsdom has no canvas). */
function recordingContext() {
  const calls: { name: string; args: unknown[] }[] = [];
  const ctx = new Proxy(
    {},
    {
      get(_t, prop: string) {
        if (prop === "calls") return calls;
        return (...args: unknown[]) => {
          calls.push({ name: prop, args });
        };
      },
      set() {
        return true; // fillStyle, font, lineWidth, ...
      },
    },
  );
  return { ctx, calls };
}

let recorder: ReturnType<typeof recordingContext>;

beforeEach(() => {
  recorder = recordingContext();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(recorder.ctx as unknown as CanvasRenderingContext2D);
});
afterEach(() => vi.restoreAllMocks());

function state(): TimelineState {
  return {
    ...emptyTimeline(),
    complete: true,
    duration: 10,
    analysedUntil: 10,
    slices: [
      {
        time: 1.0,
        duration: 1,
        chord: { symbol: "G", root: "G", quality: "maj", bass: null, is_passing: false, confidence: 0.9, changed: true },
        strum: { is_hit: true, strength: 0.9, articulation: "down_heavy", direction: "down" },
        instruments: {
          guitar: [
            { note: "G2", midi: 43, role: "chord_bass", duration: 1, string: 6, string_name: "E", fret: 3 },
            { note: "A4", midi: 69, role: "melody", duration: 0.5, string: 1, string_name: "E", fret: 5 },
          ],
          piano: [{ note: "G2", midi: 43, role: "chord_bass", duration: 1, hand: "left" }],
        },
      },
      {
        time: 2.0,
        duration: 0.2,
        chord: { symbol: "Cmaj7/B", root: "C", quality: "maj7", bass: "B", is_passing: true, confidence: 0.7, changed: true },
        instruments: {},
      },
    ],
  };
}

describe("TimelineCanvas drawing", () => {
  it("draws chord labels, strum arrow and fret badges for a slice in one column", async () => {
    const s = state();
    render(<TimelineCanvas getNow={() => 1.0} getState={() => s} view="all" mode="playback" />);
    await waitFor(() => expect(recorder.calls.some((c) => c.name === "fillText" && c.args[0] === "Cmaj7/B")).toBe(true));
    const texts = recorder.calls.filter((c) => c.name === "fillText").map((c) => c.args[0]);
    expect(texts).toEqual(expect.arrayContaining(["G", "3", "5", "NOW", "e", "E"]));
    // Fret badges "3" and "5" of the slice at t=1.0 sit at the playhead's x (now = 1.0).
    const badgeX = recorder.calls.filter((c) => c.name === "fillText" && (c.args[0] === "3" || c.args[0] === "5")).map((c) => c.args[1]);
    const nowX = recorder.calls.find((c) => c.name === "fillText" && c.args[0] === "NOW")!.args[1] as number;
    expect(new Set(badgeX).size).toBe(1);
    expect(badgeX[0]).toBe(nowX - 4); // "NOW" is drawn 4 px right of the playhead line
    // The strum arrow's shaft is drawn at the same x as the badges.
    const shaftX = recorder.calls.filter((c) => c.name === "moveTo").map((c) => c.args[0]);
    expect(shaftX).toContain(badgeX[0]);
  });

  it("draws nothing broken when there is no data and in live mode", async () => {
    render(<TimelineCanvas getNow={() => 0} getState={() => emptyTimeline()} view="guitar" mode="live" />);
    await waitFor(() => expect(recorder.calls.some((c) => c.name === "fillText" && c.args[0] === "NOW")).toBe(true));
  });
});
