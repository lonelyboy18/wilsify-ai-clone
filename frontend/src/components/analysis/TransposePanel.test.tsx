/** "Change to key": the shortest move first, the other octave only when asked for, and Find my key moving sound and chords together. */
import { useState } from "react";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { installFakeAudio } from "../../test/fakeAudio";
import { NO_TRANSPOSE, soundingShift, transposeChord, type TransposeSettings } from "../../lib/transpose";
import { SettingsProvider } from "../../lib/settings/SettingsProvider";
import { TransposePanel } from "./TransposePanel";

const sung = vi.hoisted(() => ({ hz: 0 }));
vi.mock("../../lib/tuner/pitch", async (original) => ({
  ...(await original<typeof import("../../lib/tuner/pitch")>()),
  yinPitch: () => (sung.hz ? { frequency: sung.hz, confidence: 0.99 } : null),
}));

vi.mock("../../lib/tuner/microphone", () => ({
  MicController: class {
    open = async () => ({ fftSize: 2048, sampleRate: 44100, read: () => {} });
    close = () => {};
  },
}));

let settings: TransposeSettings = NO_TRANSPOSE;
function Page({ audio, start = NO_TRANSPOSE }: { audio: boolean; start?: TransposeSettings }) {
  const [s, set] = useState(start);
  settings = s;
  return <TransposePanel settings={s} onChange={set} originalKey="Eb Major" audioAvailable={audio} audioPending={null} audioError={null} suggestions={[]} />;
}
const open = (audio = true, start?: TransposeSettings) => {
  render(<SettingsProvider><Page audio={audio} start={start} /></SettingsProvider>);
  return userEvent.setup();
};
const picker = () => screen.getByRole("combobox", { name: "Change to key" });
const pick = async (user: ReturnType<typeof userEvent.setup>, name: RegExp) =>
  user.selectOptions(picker(), within(picker()).getByRole("option", { name }));
const octaves = () => screen.queryAllByRole("radio").map((r) => `${r.textContent}${r.getAttribute("aria-checked") === "true" ? " *" : ""}`);

beforeEach(() => {
  installFakeAudio();
  sung.hz = 0;
  settings = NO_TRANSPOSE;
});
afterEach(() => vi.restoreAllMocks());

describe("Change to key", () => {
  it("Eb to F goes up 2, with Low as the other choice", async () => {
    const user = open();
    await pick(user, /^F major/);
    expect(settings).toEqual({ capo: 0, chordsOnly: 0, audio: 2 });
    expect(octaves()).toEqual(["Same octaveE♭ to F, up 2 *", "LowE♭ to F, down 10. Big change, may sound unnatural."]);
  });

  it("Eb to Db goes down 2, with High as the other choice", async () => {
    const user = open();
    await pick(user, /^D♭ major/);
    expect(settings.audio).toBe(-2);
    await user.click(screen.getByRole("radio", { name: /^High/ }));
    expect(settings.audio).toBe(10);
  });

  it("Low moves only the recording: the chord names stay the same, and Same octave goes back", async () => {
    const user = open();
    await pick(user, /^F major/);
    const names = () => ["Eb", "Bb/D", "Cm7"].map((c) => transposeChord(c, soundingShift(settings)));
    const before = names();
    await user.click(screen.getByRole("radio", { name: /^Low/ }));
    expect(settings).toEqual({ capo: 0, chordsOnly: 0, audio: -10 });
    expect(names()).toEqual(before);
    expect(picker()).toHaveDisplayValue(/^F major/);
    await user.click(screen.getByRole("radio", { name: /^Same octave/ }));
    expect(settings.audio).toBe(2);
  });

  it("a new key goes back to Same octave", async () => {
    const user = open();
    await pick(user, /^F major/);
    await user.click(screen.getByRole("radio", { name: /^Low/ }));
    await pick(user, /^G major/);
    expect(settings.audio).toBe(4);
    expect(octaves()[0]).toBe("Same octaveE♭ to G, up 4 *");
  });

  it("Eb to A waits for up or down, and marks neither", async () => {
    const user = open();
    await pick(user, /^A major/);
    expect(settings.audio).toBe(0);
    expect(picker()).toHaveDisplayValue(/^A major/);
    expect(octaves()).toEqual(["UpE♭ to A, up 6", "DownE♭ to A, down 6"]);
    await user.click(screen.getByRole("radio", { name: /^Down/ }));
    expect(settings.audio).toBe(-6);
    expect(octaves()).toEqual(["UpE♭ to A, up 6", "DownE♭ to A, down 6 *"]);
  });

  it("the original key moves nothing and has no other octave", async () => {
    const user = open(true, { capo: 0, chordsOnly: 0, audio: 2 });
    await pick(user, /^E♭ major/);
    expect(settings.audio).toBe(0);
    expect(octaves()).toEqual([]);
  });

  it("chords that were renamed before are not moved twice", async () => {
    const user = open(true, { capo: 3, chordsOnly: 2, audio: 0 });
    await pick(user, /^G major/);
    expect(settings).toEqual({ capo: 3, chordsOnly: 0, audio: 4 });
  });

  it("the up and down buttons stop at 6, and from Low they come back to the same octave", async () => {
    const user = open(true, { capo: 0, chordsOnly: 0, audio: 5 });
    const up = screen.getByRole("button", { name: "Raise audio and chords transpose" });
    await user.click(up);
    expect(settings.audio).toBe(6);
    expect(up).toBeDisabled();
    await pick(user, /^F major/);
    await user.click(screen.getByRole("radio", { name: /^Low/ }));
    await user.click(up);
    expect(settings.audio).toBe(3);
  });

  it("can't be used without the recording", () => {
    open(false);
    expect(picker()).toBeDisabled();
  });
});

describe("Find my key", () => {
  /** C3 to C5: the best fit for Eb is F#, up 3. */
  async function sing(user: ReturnType<typeof userEvent.setup>) {
    await user.click(screen.getByRole("button", { name: "Find my key" }));
    sung.hz = 130.81;
    await vi.waitFor(() => expect(screen.getByRole("button", { name: /lowest/ })).toBeEnabled(), 5000);
    await user.click(screen.getByRole("button", { name: /lowest/ }));
    sung.hz = 523.25;
    await vi.waitFor(() => expect(screen.getByRole("button", { name: /highest/ })).toBeEnabled(), 5000);
    await user.click(screen.getByRole("button", { name: /highest/ }));
  }

  it("moves the recording and the chords together, once", async () => {
    const user = open(true, { capo: 2, chordsOnly: 1, audio: 0 });
    await sing(user);
    expect(screen.getByText(/You may be singing an octave above or below the recording\./)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^Use / }));
    expect(settings).toEqual({ capo: 2, chordsOnly: 0, audio: 3 });
    expect(screen.queryByText(/still in the old key/)).not.toBeInTheDocument();
  }, 20_000);

  it("without the recording it moves the chords and says the recording stays", async () => {
    const user = open(false);
    await sing(user);
    await user.click(screen.getByRole("button", { name: /^Use / }));
    expect(settings).toEqual({ capo: 0, chordsOnly: 3, audio: 0 });
    expect(screen.getByText(/Only the chords change\. The recording is still in the old key\./)).toBeInTheDocument();
  }, 20_000);
});
