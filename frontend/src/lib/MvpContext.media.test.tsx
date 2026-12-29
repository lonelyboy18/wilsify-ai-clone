import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MvpProvider, useMvp } from "./MvpContext";
import type { AnalysisResult } from "./api";
import * as mediaStore from "./mediaStore";

const analysis = {
  fileName: "Clip.mp4", fileSizeBytes: 5, key: "G", bpm: 90, chordProgression: ["G"],
  chordTimeline: [{ chord: "G", start: 0, end: 4, confidence: 0.9 }],
} as unknown as AnalysisResult;

function Probe() {
  const { audioUrl, setSong, setAnalysis } = useMvp();
  return (
    <button
      onClick={() => {
        setSong({ libraryId: null, fileName: "Clip.mp4", fileSizeBytes: 5, audioUrl: null, isSampleAudio: false });
        setAnalysis(analysis);
      }}
    >
      {audioUrl ?? "no file"}
    </button>
  );
}

describe("reopening a song", () => {
  beforeEach(() => {
    URL.createObjectURL = vi.fn(() => "blob:clip");
    URL.revokeObjectURL = vi.fn();
  });

  it("plays its own file again when this browser still has it", async () => {
    const recall = vi.spyOn(mediaStore, "recallMedia").mockResolvedValue(new Blob(["video"]));
    render(<MvpProvider><Probe /></MvpProvider>);
    screen.getByRole("button").click();
    await waitFor(() => expect(screen.getByRole("button").textContent).toBe("blob:clip"));
    expect(recall).toHaveBeenCalledWith("Clip.mp4|5");
  });

  it("asks for the file as before when it is gone", async () => {
    vi.spyOn(mediaStore, "recallMedia").mockResolvedValue(null);
    render(<MvpProvider><Probe /></MvpProvider>);
    screen.getByRole("button").click();
    await waitFor(() => expect(mediaStore.recallMedia).toHaveBeenCalled());
    expect(screen.getByRole("button").textContent).toBe("no file");
  });
});
