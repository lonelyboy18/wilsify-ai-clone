import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Timeline } from "./Timeline";

const firstChunk = {
  type: "chunk",
  index: 0,
  start: 0,
  end: 15,
  is_last: false,
  elapsed_seconds: 1.1,
  metadata: { tuning_hz: 440, bpm: 118, time_signature: "4/4", duration: 30, initial_key: "G Major", current_key: "G Major" },
  key_segments: [{ start: 0, end: 15, key: "G Major", confidence: 0.9 }],
  timeline_slices: [
    {
      time: 0,
      duration: 0.5,
      chord: { symbol: "G", root: "G", quality: "maj", bass: null, is_passing: false, confidence: 0.9, changed: true },
      strum: { is_hit: true, strength: 0.8, articulation: "down_heavy", direction: "down" },
      instruments: { guitar: [{ note: "G2", midi: 43, role: "chord_bass", duration: 0.5, string: 6, string_name: "E", fret: 3 }] },
    },
  ],
};

// jsdom has no object URLs; give the page fakes for these tests only.
const urlStatics = URL as unknown as { createObjectURL?: unknown; revokeObjectURL?: unknown };
beforeEach(() => {
  urlStatics.createObjectURL = () => "blob:song";
  urlStatics.revokeObjectURL = () => {};
});
afterEach(() => {
  vi.unstubAllGlobals();
  delete urlStatics.createObjectURL;
  delete urlStatics.revokeObjectURL;
});

describe("Timeline page", () => {
  it("shows the four sources and the instrument switcher", () => {
    render(<Timeline />);
    expect(screen.getByRole("button", { name: /live mic/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /browser tab audio/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/media link/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/audio file/i)).toBeInTheDocument();
    const radios = screen.getAllByRole("radio");
    expect(radios.map((r) => r.textContent)).toEqual(["Guitar 6-String", "Bass 4-String", "Ukulele 4-String", "Piano Roll", "All Parallel"]);
    fireEvent.click(screen.getByRole("radio", { name: "All Parallel" }));
    expect(screen.getByRole("radio", { name: "All Parallel" })).toHaveAttribute("aria-checked", "true");
  });

  it("uploads a file, shows the first 15 s at once and follows the rest", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/api/timeline/file")) {
        return new Response(JSON.stringify({ job_id: "j1", events_url: "/e", poll_url: "/p", status: "running", file_name: "song.mp3", warnings: [], first_chunk: firstChunk }), { status: 200 });
      }
      return new Response(JSON.stringify({ status: "running", events: [] }), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<Timeline />);
    const file = new File([new Uint8Array(16)], "song.mp3", { type: "audio/mpeg" });
    fireEvent.change(screen.getByLabelText(/audio file/i), { target: { files: [file] } });
    await waitFor(() => expect(screen.getByText(/ready to play/i)).toBeInTheDocument());
    expect(fetchMock.mock.calls[0][0]).toContain("/api/timeline/file");
    expect(await screen.findByRole("img", { name: /timeline/i })).toBeInTheDocument(); // after the next HUD snapshot
    expect(screen.getByLabelText(/song playback/i)).toHaveAttribute("src", "blob:song");
    await waitFor(() => expect(screen.getAllByText("G Major").length).toBeGreaterThan(0));
    expect(screen.getByText("118")).toBeInTheDocument();
  });

  it("shows a readable error when the upload is refused", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "Unsupported file type." }), { status: 415 })));
    render(<Timeline />);
    fireEvent.change(screen.getByLabelText(/audio file/i), { target: { files: [new File(["x"], "a.txt")] } });
    await waitFor(() => expect(screen.getByText("Unsupported file type.")).toBeInTheDocument());
  });
});
