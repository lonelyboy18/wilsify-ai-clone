import { useEffect, useRef, useState } from "react";
import { useSettings } from "../lib/settings/settingsContext";
import { useLocation, useNavigate } from "react-router-dom";
import { usePublicConfig } from "../lib/publicMode";
import { useRights } from "../components/RightsCheck";
import { MyUploads } from "../components/MyUploads";
import {
  ALLOWED_UPLOAD_EXTENSIONS,
  extractYouTubeVideoId,
  validateUploadFile,
  validateMediaLink,
  validateYouTubeUrl,
  type AnalysisErrorKind,
  type YouTubeVideo,
} from "../lib/api";
import { MicRecorder } from "../components/upload/MicRecorder";
import { YouTubeBrowser } from "../components/upload/YouTubeBrowser";
import { VideoFilePreview, YouTubePreview } from "../components/upload/MediaPreview";
import { AnalysisProgressScreen } from "../components/upload/AnalysisProgressScreen";
import { dataOf, runOf, startAnalysis } from "../lib/jobs/analysisJob";
import { dismissJob, keptFor, retryJob, useJobs, useShownHere } from "../lib/jobs/store";
import { useOpenSong } from "../lib/jobs/useOpenSong";


function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}



type Source = "mic" | "link" | "files" | "social";

const SOURCES: { id: Source; label: string; hint: string; icon: React.ReactNode }[] = [
  {
    id: "mic",
    label: "Microphone",
    hint: "Record live singing or playing",
    icon: (
      <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <rect x="9" y="2" width="6" height="12" rx="3" fill="currentColor" stroke="none" />
        <path d="M5 11a7 7 0 0 0 14 0M12 18v4" />
      </svg>
    ),
  },
  {
    id: "link",
    label: "Paste a Link",
    hint: "YouTube, Instagram, TikTok and more",
    icon: (
      <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
        <circle cx="12" cy="12" r="9.5" />
        <path d="M2.5 12h19M12 2.5c2.6 2.8 3.8 6 3.8 9.5s-1.2 6.7-3.8 9.5c-2.6-2.8-3.8-6-3.8-9.5S9.4 5.3 12 2.5Z" />
      </svg>
    ),
  },
  {
    id: "files",
    label: "Browse files",
    hint: "MP3, WAV, M4A, FLAC, MP4, MOV, WEBM",
    icon: (
      <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round">
        <path d="M3 6.5A1.5 1.5 0 0 1 4.5 5h4.6l2 2.2h8.4A1.5 1.5 0 0 1 21 8.7v9.8a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5Z" />
      </svg>
    ),
  },
  {
    id: "social",
    label: "YouTube Search",
    hint: "Search YouTube or paste a video link",
    icon: (
      <svg width="30" height="30" viewBox="0 0 24 24" aria-hidden="true">
        <rect x="2" y="5" width="20" height="14" rx="4.5" fill="currentColor" />
        <path d="M10 9.2v5.6l4.8-2.8Z" fill="#050A18" />
      </svg>
    ),
  },
];

const SOCIAL_PLATFORMS: { name: string; pattern: RegExp }[] = [
  { name: "YouTube Shorts", pattern: /youtube\.com\/shorts\//i },
  { name: "YouTube Music", pattern: /music\.youtube\.com/i },
  { name: "YouTube", pattern: /(youtube\.com|youtu\.be)/i },
  { name: "Instagram", pattern: /(^|\.|\/)instagram\.com/i },
  { name: "TikTok", pattern: /(^|\.|\/)tiktok\.com/i },
  { name: "Facebook", pattern: /(^|\.|\/)(facebook\.com|fb\.watch)/i },
  { name: "X", pattern: /(^|\.|\/)(x\.com|twitter\.com)/i },
  { name: "SoundCloud", pattern: /(^|\.|\/)soundcloud\.com/i },
  { name: "Vimeo", pattern: /(^|\.|\/)vimeo\.com/i },
  { name: "Reddit", pattern: /(^|\.|\/)(reddit\.com|redd\.it)/i },
  { name: "Twitch", pattern: /(^|\.|\/)twitch\.tv/i },
  { name: "Suno", pattern: /(^|\.|\/)suno\.(com|ai)/i },
];

function detectPlatform(url: string): string | null {
  return SOCIAL_PLATFORMS.find((p) => p.pattern.test(url))?.name ?? null;
}

/** Optional router state: Home's drop zone hands over a file or the sample choice. */
export interface UploadLocationState {
  file?: File;
  sample?: boolean;
}

export function Upload() {
  const navigate = useNavigate();
  const { settings } = useSettings();
  const location = useLocation();
  const handoff = (location.state ?? {}) as UploadLocationState;
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [source, setSource] = useState<Source>("files");
  const [selectedFile, setSelectedFile] = useState<File | null>(handoff.file instanceof File ? handoff.file : null);
  const [recordedFile, setRecordedFile] = useState<File | null>(null);
  const [linkUrl, setLinkUrl] = useState("");
  const [ytVideo, setYtVideo] = useState<YouTubeVideo | null>(null);
  const [usingSample, setUsingSample] = useState(Boolean(handoff.sample) && !(handoff.file instanceof File));
  const [errorMessage, setErrorMessage] = useState<string | null>(() =>
    handoff.file instanceof File ? validateUploadFile(handoff.file) : null,
  );
  const [ownTick, setOwnTick] = useState(false);
  const { links } = usePublicConfig();
  // The analysis belongs to the app (lib/jobs). Coming back here while one runs, or after it stopped, shows it again.
  const jobs = useJobs();
  const [watching, setWatching] = useState<string | null>(null);
  const [adding, setAdding] = useState(Boolean(handoff.file || handoff.sample));
  const analyses = jobs.filter((j) => j.kind === "analysis");
  const job = analyses.find((j) => j.id === watching) ?? (adding ? undefined : (analyses.find((j) => j.status === "running") ?? analyses.find((j) => j.status === "failed")));
  useShownHere(job);
  useEffect(() => {
    if (job && !adding) setWatching(job.id); // so it is still shown when it is finished
  }, [job, adding]);
  // A link that can't be used: back to the form, with the link still in it.
  const badLink = job?.status === "failed" && job.error?.kind === "link" ? job : null;
  useEffect(() => {
    if (!badLink) return;
    const { link, sourceType } = dataOf(badLink);
    setSource(sourceType === "youtube" ? "social" : link ? "link" : "files");
    setLinkUrl(link ?? "");
    setErrorMessage(badLink.error!.message);
    setWatching(null);
    setAdding(true);
    dismissJob(badLink.id);
  }, [badLink]);
  const openSong = useOpenSong();
  const rights = useRights();
  const rightsConfirmed = rights.box ? rights.ok : ownTick;

  /** Back to the form. `drop`: take this analysis off the list as well. */
  function backToForm(drop?: string) {
    if (drop) dismissJob(drop);
    setWatching(null);
    setAdding(true);
    setErrorMessage(null);
  }

  function switchToFileUpload() {
    if (job) backToForm(job.id);
    setSource("files");
    setErrorMessage(null);
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0] ?? null;
    setSelectedFile(file);
    rights.reset(); // the tick is about one file
    setUsingSample(false);
    setErrorMessage(file ? validateUploadFile(file) : null);
    e.target.value = "";
  }

  function handleUseSample() {
    setSelectedFile(null);
    setUsingSample(true);
    setErrorMessage(null);
  }

  function cancelAnalysis(id: string) {
    backToForm(id);
    setErrorMessage("You stopped the analysis. Nothing was saved.");
  }

  function handleAnalyze() {
    setErrorMessage(null);

    if (source === "files" && !usingSample) {
      const validationError = validateUploadFile(selectedFile);
      if (validationError) {
        setErrorMessage(validationError);
        return;
      }
    } else if (source === "mic") {
      const validationError = validateUploadFile(recordedFile);
      if (validationError) {
        setErrorMessage(validationError);
        return;
      }
    } else if (source === "social" || source === "link") {
      const linkError = source === "link" ? validateMediaLink(linkUrl) : validateYouTubeUrl(linkUrl);
      if (linkError) {
        setErrorMessage(linkError);
        return;
      }
    }

    if (!rightsConfirmed) {
      setErrorMessage("Please confirm you own this audio or have the right to use it before analyzing.");
      return;
    }

    const notify = settings.notifications.analysisFinished;
    let id: string;
    if (usingSample) {
      id = startAnalysis("Wilsify Demo Track.wav", { origin: "sample", sourceType: "sample", notify });
    } else if (source === "files" || source === "mic") {
      const file = (source === "files" ? selectedFile : recordedFile)!;
      id = startAnalysis(file.name, { origin: "file", sourceType: source === "mic" ? "mic" : "file", size: file.size, type: file.type, notify }, file);
    } else {
      // "Downloads over Wi-Fi only" — only enforceable where the browser reports the connection type.
      const connection = (navigator as Navigator & { connection?: { type?: string } }).connection;
      if (settings.app.wifiOnly && connection?.type === "cellular") {
        setErrorMessage("You're on mobile data and \u201cDownloads over Wi-Fi only\u201d is on. Connect to Wi-Fi, or turn it off in Settings \u2192 App.");
        return;
      }
      id = startAnalysis(ytVideo?.title || linkUrl.trim(), { origin: "link", sourceType: source === "social" ? "youtube" : "link", link: linkUrl.trim(), notify });
    }
    setWatching(id);
    setAdding(false);
    // The next song starts from an empty form.
    setSelectedFile(null);
    setRecordedFile(null);
    setLinkUrl("");
    setYtVideo(null);
    setUsingSample(false);
    setOwnTick(false);
    rights.reset();
  }

  const hasInput =
    source === "files"
      ? selectedFile !== null || usingSample
      : source === "mic"
        ? recordedFile !== null
        : linkUrl.trim().length > 0;
  const pastedVideoId = extractYouTubeVideoId(linkUrl);
  const canAnalyze = hasInput && rightsConfirmed;
  const platform = source === "social" || source === "link" ? detectPlatform(linkUrl) : null;

  if (job && !badLink) {
    const { libraryId } = dataOf(job);
    return (
      <div className="mx-auto flex min-h-[calc(100vh-140px)] max-w-2xl flex-col justify-center px-4 py-8 sm:px-6 sm:py-12">
        <AnalysisProgressScreen
          fileName={job.name}
          origin={dataOf(job).origin}
          {...(job.status === "ready" ? { phase: "complete" as const, upload: null, server: null } : runOf(job))}
          error={job.status === "failed" ? { kind: job.error!.kind as AnalysisErrorKind, message: job.error!.message } : null}
          onCancel={() => cancelAnalysis(job.id)}
          onRetry={() => retryJob(job.id)}
          onChooseAnother={() => backToForm(job.id)}
          onUploadFallback={switchToFileUpload}
          onOpen={
            libraryId
              ? () => {
                  openSong(libraryId, keptFor<File>(job.id));
                  dismissJob(job.id);
                  navigate("/analysis");
                }
              : undefined
          }
          onAddAnother={() => backToForm(job.status === "ready" ? job.id : undefined)}
        />
      </div>
    );
  }

  return (
    <div className="mx-auto flex min-h-[calc(100vh-140px)] max-w-2xl flex-col justify-center px-4 py-8 sm:px-6 sm:py-12">
      <div className="mb-7 text-center sm:mb-8">
        <h1 className="font-heading text-2xl font-bold tracking-tight text-content sm:text-3xl">
          Select media
        </h1>
        <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-content-muted">
          {links ? "Record live, choose an audio or video file, or paste a link." : "Record live, or choose an audio or video file."} Wilsify extracts the audio and maps its key, tempo, and chords.
        </p>
      </div>

      <div className="ns-card relative overflow-hidden p-5 sm:p-7">
        <input
          ref={fileInputRef}
          type="file"
          accept={`audio/*,video/*,${ALLOWED_UPLOAD_EXTENSIONS.join(",")}`}
          onChange={handleFileChange}
          className="hidden"
        />

        {/* Source picker */}
        <div role="tablist" aria-label="Media source" className="mb-6 grid grid-cols-2 gap-3 sm:gap-4">
          {SOURCES.filter((s) => links || (s.id !== "link" && s.id !== "social")).map((s) => {
            // The sample track is its own choice, so no tile looks selected while it is.
            const active = source === s.id && !usingSample;
            return (
              <button
                key={s.id}
                type="button"
                role="tab"
                aria-selected={active}
                                onClick={() => {
                  // Switching source starts clean: the hidden file input is emptied
                  // (MicRecorder stops its stream tracks when it unmounts).
                  if (s.id !== source && fileInputRef.current) fileInputRef.current.value = "";
                  setSource(s.id);
                  setUsingSample(false);
                  setErrorMessage(null);
                  if (s.id === "files") fileInputRef.current?.click();
                }}
                onDragOver={s.id === "files" ? (e) => e.preventDefault() : undefined}
                onDrop={
                  s.id === "files"
                    ? (e) => {
                        e.preventDefault();
                        const file = e.dataTransfer.files?.[0];
                        if (file) {
                          setSource("files");
                          setSelectedFile(file);
                          rights.reset();
                          setUsingSample(false);
                          setErrorMessage(validateUploadFile(file));
                        }
                      }
                    : undefined
                }
                className={`motion-press flex flex-col items-center gap-2 rounded-xl border px-3 py-4 text-center disabled:cursor-not-allowed disabled:opacity-60 sm:py-5 ${
                  active
                    ? "border-primary/60 bg-primary/10 text-content"
                    : "border-ns-border bg-ns-bg-2/70 text-content-muted hover:border-ns-border-strong hover:bg-ns-raised hover:text-content"
                }`}
              >
                <span className={active ? (s.id === "social" ? "text-[#FF4D5E]" : "text-primary") : ""}>{s.icon}</span>
                <span className="font-heading text-sm font-semibold sm:text-base">{s.label}</span>
                <span className="hidden text-[0.6875rem] leading-snug text-content-dim sm:block">{s.hint}</span>
              </button>
            );
          })}
        </div>

        {source === "mic" && <MicRecorder onRecorded={setRecordedFile}  />}

        {links && source === "social" && (
          <div className="mb-4">
            <YouTubeBrowser
              selected={ytVideo}
                            onFallbackToUpload={switchToFileUpload}
              onSelect={(video) => {
                setYtVideo(video);
                setLinkUrl(video?.url ?? "");
                setErrorMessage(null);
              }}
            />
          </div>
        )}

        {links && (source === "link" || source === "social") && (
          <div className="rounded-2xl border border-ns-border bg-white/[0.015] p-5">
            <label htmlFor="media-link" className="text-xs font-semibold uppercase tracking-wider text-content-muted">
              {source === "social" ? "Or paste a YouTube video link" : "Video or song link"}
            </label>
            <div className="mt-2 flex items-center gap-2 rounded-xl border border-ns-border bg-ns-raised px-3 focus-within:border-primary/60">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" className="flex-shrink-0 text-content-dim" aria-hidden="true">
                <path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
              <input
                id="media-link"
                type="url"
                inputMode="url"
                autoComplete="off"
                spellCheck={false}
                value={linkUrl}
                                aria-invalid={Boolean(errorMessage && (source === "social" || source === "link"))}
                aria-describedby={errorMessage && (source === "social" || source === "link") ? "upload-error-message" : undefined}
                onChange={(e) => {
                  setLinkUrl(e.target.value);
                  setYtVideo(null);
                  setErrorMessage(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && canAnalyze) void handleAnalyze();
                }}
                placeholder={source === "social" ? "https://www.youtube.com/watch?v=..." : "Paste a YouTube, Instagram, TikTok, ... link"}
                style={{ boxShadow: "none", outline: "none" }}
                className="min-w-0 flex-1 border-0 bg-transparent py-3 text-sm text-content placeholder:text-content-dim focus:outline-none focus:ring-0"
              />
              {platform && (
                <span className="flex-shrink-0 rounded-full bg-primary/15 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-primary">
                  {platform}
                </span>
              )}
            </div>
            {!ytVideo && pastedVideoId && <YouTubePreview videoId={pastedVideoId} />}
            <div className="mt-3 flex flex-wrap gap-1.5">
              {(source === "social"
                ? ["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"]
                : ["YouTube", "Instagram", "TikTok", "Facebook", "X / Twitter", "SoundCloud", "Vimeo", "Suno", "and more"]
              ).map((p) => (
                <span key={p} className="rounded-md border border-ns-border bg-ns-raised px-2 py-0.5 text-[0.625rem] font-medium text-content-muted">
                  {p}
                </span>
              ))}
            </div>
            <p className="mt-3 text-[0.6875rem] leading-relaxed text-content-dim">
              Single public videos or tracks only · up to 20 minutes · you are responsible for having rights to analyze the selected video · temporary audio is deleted immediately after analysis.
            </p>
          </div>
        )}

        {source === "files" && (
        <>
        {/* Selected File Card */}
        {selectedFile && (
          <div className="motion-enter mt-4 flex items-center justify-between rounded-xl border border-primary/30 bg-primary/10 p-3.5">
            <div className="flex items-center gap-3 min-w-0">
              <span className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-lg bg-primary/20 text-primary">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                  <path d="M9 18V5l12-2v13" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                  <circle cx="6" cy="18" r="3" stroke="currentColor" strokeWidth="2" />
                  <circle cx="18" cy="16" r="3" stroke="currentColor" strokeWidth="2" />
                </svg>
              </span>
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold text-content sm:text-sm">{selectedFile.name}</p>
                <p className="text-[0.6875rem] text-content-dim">{formatBytes(selectedFile.size)}</p>
              </div>
            </div>
            <div className="flex items-center gap-2 flex-shrink-0">
              {validateUploadFile(selectedFile) ? (
                <span className="rounded-full bg-pink/15 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-pink">
                  Invalid
                </span>
              ) : (
                <span className="motion-pop rounded-full bg-ns-mint/15 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-ns-mint">
                  Ready
                </span>
              )}
              <button
                type="button"
                aria-label="Remove selected file"
                onClick={() => {
                  setSelectedFile(null);
                  setErrorMessage(null);
                }}
                className="flex h-6 w-6 items-center justify-center rounded text-content-dim hover:text-content"
              >
                ✕
              </button>
            </div>
          </div>
        )}
        {selectedFile && !validateUploadFile(selectedFile) && <VideoFilePreview file={selectedFile} />}

        <div className="my-5 flex items-center gap-3">
          <div className="h-px flex-1 bg-glass" />
          <span className="text-[0.6875rem] font-semibold tracking-wider text-content-dim">OR</span>
          <div className="h-px flex-1 bg-glass" />
        </div>

        {/* Sample Track Option */}
        <button
          type="button"
          onClick={handleUseSample}
                    className={`flex w-full items-center justify-between rounded-xl border p-4 text-left transition-all disabled:cursor-not-allowed disabled:opacity-50 ${
            usingSample
              ? "border-primary/60 bg-primary/10 shadow-[0_2px_16px_rgba(108,77,255,0.15)]"
              : "border-ns-border bg-white/[0.02] hover:border-ns-border-strong hover:bg-white/[0.04]"
          }`}
        >
          <div className="flex items-center gap-3 min-w-0">
            <span className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-xl bg-primary/15 text-primary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <polygon points="5 3 19 12 5 21 5 3" fill="currentColor" />
              </svg>
            </span>
            <div className="min-w-0">
              <p className="text-sm font-semibold text-content">Sample Track</p>
              <p className="text-xs text-content-muted">
                A short original song, made in your browser — see a real analysis without a file.
              </p>
            </div>
          </div>
          {usingSample && (
            <span className="motion-pop rounded-full bg-primary/20 px-2.5 py-0.5 text-[0.6875rem] font-semibold text-primary">
              Selected
            </span>
          )}
        </button>
        </>
        )}

        {/* Rights attestation */}
        {rights.box ? <div className="mt-5">{rights.box}</div> : <label className="mt-5 flex cursor-pointer items-start gap-3 rounded-xl border border-glass bg-white/[0.02] p-3.5 transition-colors hover:border-glass-strong">
          <input
            type="checkbox"
            checked={rightsConfirmed}
            onChange={(e) => setOwnTick(e.target.checked)}
                        className="ns-check mt-0.5"
          />
          <span className="text-xs leading-relaxed text-content-muted">
            I confirm I own this audio or have the right to analyze it for personal practice. Attestations are logged with timestamps — no raw audio is retained beyond analysis.
          </span>
        </label>}

        {errorMessage && (
          <div
            id="upload-error-message"
            role="alert"
            className="alert alert-error mt-4 flex flex-col gap-2 rounded-xl border border-pink/30 bg-pink/10 p-3 text-xs text-pink"
          >
            <div className="flex items-center gap-2">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" className="mt-px flex-shrink-0 text-pink" aria-hidden="true">
                <circle cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="2" />
                <path d="M12 7.5v5.5M12 16.5v.01" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
              <span>{errorMessage}</span>
            </div>
            {(source === "social" || source === "link") && (
              <div>
                <button
                  type="button"
                  onClick={switchToFileUpload}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-ns-border bg-ns-raised px-3 py-1.5 text-xs font-semibold text-content hover:border-ns-border-strong"
                >
                  Upload audio file directly
                </button>
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          onClick={handleAnalyze}
          disabled={!canAnalyze}
          className="btn-primary motion-press mt-6 w-full py-3 text-sm font-semibold sm:text-[0.9375rem]"
        >
          Analyze Song
        </button>

      </div>
      <MyUploads className="mt-6" />
    </div>
  );
}
