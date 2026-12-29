/**
 * Live input for the timeline: microphone (getUserMedia) or a browser tab's audio
 * (getDisplayMedia), streamed to /ws/live-analyze as 32-bit float PCM.
 *
 * The browser's speech processing (echo cancellation, noise suppression, auto gain) is turned
 * off: it removes exactly the overtones and attacks the analysis listens for. An AudioWorklet
 * receives 128-sample blocks and batches them into ~20 ms packets, so the socket carries ~50
 * small messages a second rather than ~375 tiny ones.
 */
import { accessToken, getPublicConfig } from "../publicMode";
import { liveSocketUrl } from "./api";
import type { InstrumentId, LiveFrame } from "./types";

export type LiveSource = "microphone" | "browser_tab";

const RAW_AUDIO: MediaTrackConstraints = {
  echoCancellation: false,
  noiseSuppression: false,
  autoGainControl: false,
  channelCount: 1,
};

/** The worklet, inlined so it needs no separate public file. */
const WORKLET = `
class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = Math.round((options.processorOptions.batchSeconds || 0.02) * sampleRate);
    this.buf = new Float32Array(this.size);
    this.n = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const ch = input.length;
      const len = input[0].length;
      for (let i = 0; i < len; i++) {
        let v = 0;
        for (let c = 0; c < ch; c++) v += input[c][i];
        this.buf[this.n++] = v / ch;
        if (this.n === this.size) {
          this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
          this.buf = new Float32Array(this.size);
          this.n = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
`;

export class LiveCaptureError extends Error {}

export async function openSource(source: LiveSource): Promise<MediaStream> {
  const media = navigator.mediaDevices;
  if (source === "microphone") {
    if (!media?.getUserMedia) throw new LiveCaptureError("This browser cannot use the microphone.");
    try {
      return await media.getUserMedia({ audio: RAW_AUDIO, video: false });
    } catch (e) {
      throw new LiveCaptureError(
        e instanceof DOMException && e.name === "NotAllowedError"
          ? "Microphone access was blocked. Allow it in the browser's site settings and try again."
          : "Could not open the microphone.",
      );
    }
  }
  if (!getPublicConfig().tabAudio) throw new LiveCaptureError("Recording another browser tab isn't available in this version of Wilsify.");
  if (!media?.getDisplayMedia) throw new LiveCaptureError("This browser cannot capture tab audio. Try Chrome or Edge.");
  let stream: MediaStream;
  try {
    // Video must be requested for tab capture; only the audio track is used.
    stream = await media.getDisplayMedia({ video: true, audio: RAW_AUDIO });
  } catch {
    throw new LiveCaptureError("Tab capture was cancelled.");
  }
  if (stream.getAudioTracks().length === 0) {
    stream.getTracks().forEach((t) => t.stop());
    throw new LiveCaptureError('No audio was shared. Pick a browser tab and tick "Share tab audio".');
  }
  return stream;
}

export interface LiveConnectionHandlers {
  onFrame: (frame: LiveFrame) => void;
  onReady?: () => void;
  onError: (message: string) => void;
  onClose?: () => void;
}

export class LiveConnection {
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private socket: WebSocket | null = null;
  private stream: MediaStream | null = null;
  private stopped = false;
  private source: LiveSource;
  private instrument: InstrumentId;
  private handlers: LiveConnectionHandlers;

  constructor(source: LiveSource, instrument: InstrumentId, handlers: LiveConnectionHandlers) {
    this.source = source;
    this.instrument = instrument;
    this.handlers = handlers;
  }

  /** The AudioContext clock: frame times are seconds of audio sent, which this matches. */
  get audioContext(): AudioContext | null {
    return this.ctx;
  }

  async start(): Promise<void> {
    this.stream = await openSource(this.source);
    // A tab share can be ended from the browser's own "Stop sharing" bar.
    this.stream.getTracks().forEach((t) => (t.onended = () => this.stop()));
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    try {
      await this.ctx.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    const input = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, "pcm-capture", { processorOptions: { batchSeconds: 0.02 } });
    input.connect(this.node);

    const signIn = getPublicConfig().publicMode ? { access_token: await accessToken() } : {};
    const socket = new WebSocket(liveSocketUrl());
    socket.binaryType = "arraybuffer";
    this.socket = socket;
    socket.onopen = () =>
      socket.send(
        JSON.stringify({
          type: "start",
          sample_rate: this.ctx?.sampleRate ?? 48000,
          format: "f32",
          channels: 1,
          source: this.source,
          instrument: this.instrument,
          ...signIn,
        }),
      );
    socket.onmessage = (msg) => {
      const data = JSON.parse(String(msg.data)) as { type: string; message?: string };
      if (data.type === "frame") this.handlers.onFrame(data as LiveFrame);
      else if (data.type === "ready") {
        // Only stream once the server is ready: the first samples define its clock.
        this.node!.port.onmessage = (e: MessageEvent<ArrayBuffer>) => {
          if (socket.readyState === WebSocket.OPEN) socket.send(e.data);
        };
        this.handlers.onReady?.();
      } else if (data.type === "error") this.handlers.onError(data.message ?? "The live analyser reported an error.");
    };
    socket.onerror = () => {
      if (!this.stopped) this.handlers.onError("Lost the connection to the live analyser.");
    };
    socket.onclose = () => {
      if (!this.stopped) this.stop();
      this.handlers.onClose?.();
    };
  }

  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    try {
      if (this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "stop" }));
    } catch {
      /* closing anyway */
    }
    this.socket?.close();
    this.node?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    void this.ctx?.close();
    this.handlers.onClose?.();
  }
}
