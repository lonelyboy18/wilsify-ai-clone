import { useCallback } from "react";
import { getSavedById } from "../library";
import { useMvp } from "../MvpContext";

/** Makes a Library song the one that is open in the app. Its sound comes back by itself when this browser still has the file. */
export function useOpenSong() {
  const { libraryId: openId, setSong, setAnalysis } = useMvp();
  return useCallback(
    (libraryId: string, file?: File | null) => {
      const song = getSavedById(libraryId);
      if (!song || (openId === song.id && !file)) return;
      setSong({
        libraryId: song.id,
        fileName: song.fileName,
        fileSizeBytes: song.analysis.fileSizeBytes ?? 0,
        audioUrl: file ? URL.createObjectURL(file) : null,
        isSampleAudio: false,
      });
      setAnalysis(song.analysis);
    },
    [openId, setSong, setAnalysis],
  );
}

