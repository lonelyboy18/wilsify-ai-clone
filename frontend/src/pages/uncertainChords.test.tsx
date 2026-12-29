/** "Show uncertain chords" counts on the Chord sheet page and its preview, as it does on the Analysis page. */
import { beforeEach, expect, it, vi } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import { renderApp } from "../test/renderApp";
import { makeSession, resetFakeSupabase } from "../test/fakeSupabase";
import { installFakeAudio } from "../test/fakeAudio";
import { installFakeFetch } from "../test/fakeNetwork";
import { seedSong } from "../test/fixtures";
import { DEFAULT_SETTINGS } from "../lib/settings/model";

vi.mock("../lib/supabase", async () => (await import("../test/fakeSupabase")).fakeSupabaseModule());

beforeEach(() => {
  resetFakeSupabase();
  installFakeAudio();
  installFakeFetch();
});

it.each([true, false])("setting on = %s", async (showUncertain) => {
  localStorage.setItem("wilsify_settings_v1", JSON.stringify({ ...DEFAULT_SETTINGS, practice: { ...DEFAULT_SETTINGS.practice, showUncertain, chordView: "advanced" } }));
  const chords = [["C", 0.9], ["G", 0.2], ["Am", 0.9]] as const;
  const saved = seedSong("unsure.mp3", {
    chordProgression: chords.map((c) => c[0]),
    chordTimeline: chords.map(([chord, confidence], i) => ({ chord, confidence, start: i * 2, end: i * 2 + 2, alternative: "D7" })),
  });
  const page = () => within(screen.getByRole("main"));
  const marks = () => [...screen.getByRole("main").querySelectorAll("sup")].filter((s) => s.textContent?.trim() === "?").length;
  const { user } = await renderApp({ session: makeSession(), path: `/song/${saved.id}` });
  await page().findAllByRole("button", { name: /^G/ });
  expect(marks()).toBe(showUncertain ? 1 : 0);
  expect(Boolean(page().queryByText(/Some chords may need correction/))).toBe(showUncertain);

  await user.click(page().getByRole("button", { name: "Analysis Overview" }));
  await page().findByRole("button", { name: "Show notes" });
  await waitFor(() => expect(marks()).toBe(showUncertain ? 2 : 0)); // the timeline and the sheet preview
  expect(Boolean(page().queryByText(/may need correction/))).toBe(showUncertain);
}, 20_000);
