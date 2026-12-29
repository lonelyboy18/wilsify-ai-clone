import { useEffect, useState } from "react";

/** The picture of a chosen file, when it has one. Audio files show nothing here. */
export function VideoFilePreview({ file }: { file: File }) {
  const [url, setUrl] = useState<string | null>(null);
  const [hasPicture, setHasPicture] = useState(false);

  useEffect(() => {
    const next = URL.createObjectURL(file);
    setUrl(next);
    setHasPicture(false);
    return () => URL.revokeObjectURL(next);
  }, [file]);

  if (!url) return null;
  return (
    <video
      src={url}
      controls
      playsInline
      preload="metadata"
      aria-label={`Preview of ${file.name}`}
      onLoadedMetadata={(e) => setHasPicture(e.currentTarget.videoWidth > 0)}
      className={`mt-3 max-h-[360px] w-full rounded-xl bg-black object-contain ${hasPicture ? "" : "hidden"}`}
    />
  );
}

export function YouTubePreview({ videoId }: { videoId: string }) {
  return (
    <div className="relative mt-3 aspect-video w-full overflow-hidden rounded-xl bg-black">
      <iframe
        key={videoId}
        src={`https://www.youtube-nocookie.com/embed/${videoId}?autoplay=0&rel=0`}
        title="Preview of the pasted video"
        allow="autoplay; encrypted-media; picture-in-picture"
        allowFullScreen
        className="absolute inset-0 h-full w-full"
      />
    </div>
  );
}
