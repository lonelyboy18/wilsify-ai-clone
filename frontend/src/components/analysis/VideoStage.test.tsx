import { render, screen } from "@testing-library/react";
import { createRef } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VideoStage } from "./VideoStage";

describe("VideoStage", () => {
  afterEach(() => vi.restoreAllMocks());

  it("shows a video that finished loading before the page was on screen", () => {
    vi.spyOn(HTMLVideoElement.prototype, "videoWidth", "get").mockReturnValue(640); // no loadedmetadata event is fired
    render(<VideoStage src="blob:clip" audioRef={createRef<HTMLAudioElement>()} />);
    expect(screen.getByLabelText("Song video").className).not.toContain("hidden");
    expect(screen.queryByLabelText("Audio only")).toBeNull();
  });

  it("keeps the note screen for an audio file", () => {
    vi.spyOn(HTMLVideoElement.prototype, "videoWidth", "get").mockReturnValue(0);
    render(<VideoStage src="blob:tone" audioRef={createRef<HTMLAudioElement>()} />);
    expect(screen.getByLabelText("Audio only")).toBeTruthy();
  });
});
