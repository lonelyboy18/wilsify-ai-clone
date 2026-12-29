/** The Progress page shows only what was really logged. It used to draw made-up minutes and percentages. */
import { screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { getPracticeActivity } from "../lib/practiceLog";
import { installFakeFetch } from "../test/fakeNetwork";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { renderApp } from "../test/renderApp";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

const NOW = new Date(2026, 11, 30, 12); // a Wednesday
const run = (day: number, minutes: number, songName = "a.mp3") =>
  ({ id: `${day}-${minutes}`, songName, startedAt: new Date(2026, 11, day, 10).toISOString(), durationSeconds: minutes * 60, tempoUsed: 1, chordsPracticed: ["C"], weakChordCounts: {} });

beforeEach(() => {
  resetFakeSupabase();
  installFakeFetch();
  localStorage.setItem("wilsify_practice_sessions_v1", JSON.stringify([run(28, 10), run(30, 4), run(30, 1), run(27, 7), run(9, 20, "b.mp3")]));
});
afterEach(() => vi.useRealTimers());

it("adds the minutes up per day of this week, and per week", () => {
  expect(getPracticeActivity("weekly", NOW).map((d) => d.minutes)).toEqual([10, 0, 5, 0, 0, 0, 0]);
  expect(getPracticeActivity("monthly", NOW).map((d) => d.minutes)).toEqual([20, 0, 7, 15]);
});

it("the page shows those numbers and no invented percentages", async () => {
  vi.useFakeTimers({ now: NOW, toFake: ["Date"] });
  await renderApp({ session: makeSession(), path: "/dashboard" });
  expect(await screen.findByRole("img", { name: "Mon: 10 min" })).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "Tue: no practice" })).toBeInTheDocument();
  expect(screen.getByText("5 logged practice runs")).toBeInTheDocument();
  expect(screen.getByRole("main").textContent).not.toMatch(/\d%/);
  expect(screen.getAllByText("Not measured yet")).toHaveLength(2);
});
