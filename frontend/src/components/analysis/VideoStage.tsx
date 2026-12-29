import { useEffect, useRef, useState, type RefObject } from "react";

/** How far the picture may drift from the sound before it is pulled back (s). */
const MAX_DRIFT = 0.25;

interface VideoStageProps {
  /** The uploaded file itself. An audio file, or no file (Library, server copy), shows the note screen. */
  src: string | null;
  /** Cover image of a pasted link, shown when there is no video picture. */
  poster?: string | null;
  /** The player's <audio>: it stays the clock and the sound; the video only follows it, muted. */
  audioRef: RefObject<HTMLAudioElement | null>;
}

/**
 * The uploaded video, playing in step with the analysis player. Following the
 * audio (instead of playing the sound itself) keeps the picture in sync when
 * the audio is a pitch-shifted or server copy of the same song.
 */
export function VideoStage({ src, poster = null, audioRef }: VideoStageProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [hasVideo, setHasVideo] = useState(false);
  const [posterFailed, setPosterFailed] = useState(false);

  // A local file can finish loading before React has put this page on screen, and then
  // loadedmetadata is never heard. So also ask the element itself once it is mounted.
  useEffect(() => {
    if (videoRef.current && videoRef.current.videoWidth > 0) setHasVideo(true);
  }, [src]);

  useEffect(() => {
    const audio = audioRef.current;
    const video = videoRef.current;
    if (!audio || !video || !hasVideo) return;
    const follow = () => {
      video.playbackRate = audio.playbackRate;
      if (Math.abs(video.currentTime - audio.currentTime) > MAX_DRIFT) video.currentTime = audio.currentTime;
      if (audio.paused && !video.paused) video.pause();
      else if (!audio.paused && video.paused) void video.play().catch(() => {});
    };
    const events = ["play", "pause", "seeked", "ratechange", "timeupdate"] as const;
    events.forEach((e) => audio.addEventListener(e, follow));
    follow();
    return () => events.forEach((e) => audio.removeEventListener(e, follow));
  }, [audioRef, hasVideo]);

  return (
    <div className="relative mx-5 mt-5 flex aspect-video items-center justify-center overflow-hidden rounded-xl bg-black sm:mx-7 sm:aspect-auto sm:h-[55vh]">
      {src && (
        <video
          ref={videoRef}
          src={src}
          muted
          playsInline
          preload="auto"
          aria-label="Song video"
          onLoadedMetadata={(e) => setHasVideo(e.currentTarget.videoWidth > 0)}
          className={`h-full w-full object-contain ${hasVideo ? "" : "hidden"}`}
        />
      )}
      {!hasVideo && poster && !posterFailed && (
        <img
          src={poster}
          alt="Song cover"
          referrerPolicy="no-referrer"
          onError={() => setPosterFailed(true)}
          className="h-full w-full object-contain"
        />
      )}
      {!hasVideo && (!poster || posterFailed) && (
        <svg width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className="text-[var(--color-ns-muted)]" aria-label="Audio only">
          <path d="M9 18V5l12-2v13" />
          <circle cx="6" cy="18" r="3" />
          <circle cx="18" cy="16" r="3" />
        </svg>
      )}
    </div>
  );
}
