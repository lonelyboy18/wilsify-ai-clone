/** The analysis page names the engine by its display name, "Wavo 1", and only for results that came from it. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { seedSong } from "../test/fixtures";
import type { AnalysisResult } from "../lib/api";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

const session = makeSession();

async function openAnalysis(engine: AnalysisResult["engine"]) {
  seedSong(undefined, { engine, aiSummary: "I – IV – V in C." });
  await renderApp({ session, path: "/analysis" });
  await screen.findByText(/Wilsify AI Musician's Breakdown/);
  return within(screen.getByRole("main"));
}

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
});

describe("engine label on the analysis page", () => {
  it("shows Wavo 1 for its results", async () => {
    const main = await openAnalysis("wavo");
    expect(main.getByText("Powered by Wavo 1")).toBeInTheDocument();
  }, 60_000);

  it("still shows it for songs saved under the engine's older id", async () => {
    const main = await openAnalysis("older-id" as AnalysisResult["engine"]);
    expect(main.getByText("Powered by Wavo 1")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain("older-id");
  }, 60_000);

  it.each(["v2", "pipeline", undefined] as const)("shows nothing new when the engine is %s", async (engine) => {
    const main = await openAnalysis(engine);
    expect(main.queryByText(/Wavo|Powered by/i)).not.toBeInTheDocument();
  }, 60_000);
});
