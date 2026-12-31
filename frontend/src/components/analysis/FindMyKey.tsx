import { useEffect, useRef, useState } from "react";
import { MicController, type MicrophoneSession } from "../../lib/tuner/microphone";
import { yinPitch } from "../../lib/tuner/pitch";
import { frequencyToMidiFloat, midiToNoteName } from "../../lib/tuner/notes";
import { fitKey, heldNote, type KeyFit } from "../../lib/findMyKey";
import { transposeKey } from "../../lib/transpose";
import { useNotation } from "../../lib/useNotation";

/** Singing range searched: ~D2 to ~C6. */
const FMIN = 70;
const FMAX = 1100;
const MIN_CONFIDENCE = 0.8;

type Step = { kind: "idle" } | { kind: "low" } | { kind: "high"; low: number } | { kind: "result"; fit: KeyFit } | { kind: "error"; message: string };

interface Props {
  /** Detected key of the original recording, e.g. "G Major". */
  originalKey: string;
  /** Without the recording only the chords can move, and the user is told so. */
  audioAvailable: boolean;
  /** Moves the song from its original key by `shift` semitones. */
  onApply: (shift: number) => void;
}

function signed(n: number): string {
  return n > 0 ? `+${n}` : n < 0 ? `−${Math.abs(n)}` : "0";
}

/**
 * Feature 11: sing your lowest and highest comfortable notes, get your range and the key to sing
 * this song in. Pitch comes from the Tuner's YIN detector; audio never leaves the browser.
 */
export function FindMyKey({ originalKey, audioAvailable, onApply }: Props) {
  const displayKey = useNotation(originalKey).key;
  const [step, setStep] = useState<Step>({ kind: "idle" });
  const [live, setLive] = useState<number | null>(null);
  const [held, setHeld] = useState<number | null>(null);
  const controller = useRef(new MicController());
  const frames = useRef<number[]>([]);
  const raf = useRef(0);

  const stopMic = () => {
    cancelAnimationFrame(raf.current);
    controller.current.close();
    setLive(null);
    setHeld(null);
  };
  useEffect(() => stopMic, []);

  const listen = (mic: MicrophoneSession) => {
    const buffer = new Float32Array(mic.fftSize);
    const tick = () => {
      mic.read(buffer);
      const r = yinPitch(buffer, mic.sampleRate, FMIN, FMAX, { rmsGate: 0.01, octaveGuard: "lower" });
      if (r && r.confidence >= MIN_CONFIDENCE) {
        const midi = frequencyToMidiFloat(r.frequency);
        frames.current.push(midi);
        if (frames.current.length > 300) frames.current.splice(0, 150);
        setLive(Math.round(midi));
        setHeld(heldNote(frames.current));
      } else setLive(null);
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
  };

  const start = async () => {
    frames.current = [];
    setStep({ kind: "low" });
    try {
      const mic = await controller.current.open(() => {
        stopMic();
        setStep({ kind: "error", message: "The microphone stopped. Press Find my key to try again." });
      });
      if (mic) listen(mic);
    } catch (e) {
      stopMic();
      setStep({ kind: "error", message: e instanceof Error ? e.message : "Couldn't start the microphone." });
    }
  };

  const confirm = () => {
    if (held === null) return;
    frames.current = [];
    setHeld(null);
    if (step.kind === "low") return setStep({ kind: "high", low: held });
    if (step.kind !== "high") return;
    stopMic();
    const fit = fitKey(originalKey, step.low, held);
    setStep(
      fit
        ? { kind: "result", fit }
        : { kind: "error", message: "Your highest note came out at or below your lowest. Press Find my key and try again." },
    );
  };

  const cancel = () => {
    stopMic();
    setStep({ kind: "idle" });
  };

  const box = "mt-4 rounded-xl border border-[var(--color-ns-mint)]/35 bg-[var(--color-ns-mint)]/[0.07] p-4";

  if (step.kind === "idle" || step.kind === "error") {
    return (
      <div className={`${box} flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between`}>
        <div>
          <p className="text-sm font-bold text-[var(--color-ns-text)]">Find my key</p>
          <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">
            {step.kind === "error" ? (
              <span className="text-[var(--color-ns-coral)]">{step.message}</span>
            ) : (
              "Sing your lowest and highest comfortable notes, and we'll suggest the key that fits your voice for this song."
            )}
          </p>
        </div>
        <button type="button" onClick={start} className="btn-primary shrink-0 px-3.5 py-2 text-xs sm:text-sm">
          Find my key
        </button>
      </div>
    );
  }

  if (step.kind === "result") {
    const { fit } = step;
    const target = displayKey(transposeKey(originalKey, fit.shift));
    return (
      <div className={box} role="status">
        <p className="text-sm font-bold text-[var(--color-ns-text)]">
          Your range: {fit.lowNote} to {fit.highNote}
          <span className="ml-2 font-normal text-[var(--color-ns-muted)]">closest to {fit.voice}</span>
        </p>
        <p className="mt-1 text-xs text-[var(--color-ns-muted)]">
          {fit.shift === 0
            ? `The original key, ${displayKey(originalKey)}, already suits your voice.`
            : `Sing this song in ${target}, ${signed(fit.shift)} semitone${Math.abs(fit.shift) === 1 ? "" : "s"} from ${displayKey(originalKey)}.`}{" "}
          {fit.narrow ? "Your range came out under an octave, so some notes may still feel tight. " : ""}
          This is an estimate from the song's key; if it still feels high or low, move it one step. You may be singing an
          octave above or below the recording.
        </p>
        {fit.shift !== 0 && !audioAvailable && (
          <p className="mt-1.5 text-xs font-semibold text-[var(--color-ns-text)]">Only the chords change. The recording is still in the old key.</p>
        )}
        <div className="mt-3 flex flex-wrap gap-2">
          {fit.shift !== 0 && (
            <button type="button" onClick={() => onApply(fit.shift)} className="btn-primary px-3.5 py-2 text-xs sm:text-sm">
              Use {target}
            </button>
          )}
          <button type="button" onClick={start} className="btn-secondary px-3.5 py-2 text-xs sm:text-sm">
            Try again
          </button>
        </div>
      </div>
    );
  }

  const which = step.kind === "low" ? "lowest" : "highest";
  return (
    <div className={box} role="status">
      <p className="text-sm font-bold text-[var(--color-ns-text)]">
        Step {step.kind === "low" ? 1 : 2} of 2: sing and hold your {which} comfortable note
      </p>
      <p className="mt-0.5 text-xs text-[var(--color-ns-muted)]">
        {step.kind === "low"
          ? "Go as low as you can without croaking or whispering, on an easy \"ah\"."
          : `Your lowest was ${midiToNoteName(step.low)}. Now go as high as you can without straining or switching to a thin falsetto.`}
      </p>
      <p className="mt-3 font-heading text-3xl font-extrabold tabular-nums text-[var(--color-ns-text)]" aria-live="polite">
        {live === null ? "…" : midiToNoteName(live)}
      </p>
      <p className="text-[0.6875rem] text-[var(--color-ns-dim)]">{held === null ? "Hold a steady note…" : `Holding ${midiToNoteName(held)}`}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button type="button" onClick={confirm} disabled={held === null} className="btn-primary px-3.5 py-2 text-xs sm:text-sm disabled:opacity-40">
          That's my {which}
        </button>
        <button type="button" onClick={cancel} className="btn-secondary px-3.5 py-2 text-xs sm:text-sm">
          Cancel
        </button>
      </div>
    </div>
  );
}
