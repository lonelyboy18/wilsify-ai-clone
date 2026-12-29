/** The analysis page names the engine behind the result, and warns when the chosen one could not run. */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { seedSong } from "../test/fixtures";
import type { AnalysisResult } from "../lib/api";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

const session = makeSession();

async function openAnalysis(engine: AnalysisResult["engine"], more: Partial<AnalysisResult> = {}) {
  seedSong(undefined, { ...more, engine, aiSummary: "I – IV – V in C." });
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

  it("shows the exact version when the result has it", async () => {
    const main = await openAnalysis("wavo", { engineVersion: "1.2" });
    expect(main.getByText("Powered by Wavo 1.2")).toBeInTheDocument();
    expect(main.queryByRole("alert")).not.toBeInTheDocument();
  }, 60_000);

  it.each([["v2", "Basic engine (v2)"], ["pipeline", "Pipeline engine"], [undefined, "Engine unknown"]] as const)("names %s as %s, never Wavo", async (engine, label) => {
    const main = await openAnalysis(engine);
    expect(main.getByText(label)).toBeInTheDocument();
    expect(main.queryByText(/Wavo|Powered by/i)).not.toBeInTheDocument();
  }, 60_000);

  it("warns when Wavo's model was missing", async () => {
    const main = await openAnalysis("v2", { engineFallback: true, engineWarning: "Wavo's model file is missing, so the basic engine was used. Chords may be less accurate." });
    expect(main.getByRole("alert")).toHaveTextContent("Wavo's model file is missing");
  }, 60_000);
});
