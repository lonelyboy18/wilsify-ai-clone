import { isChordView, type ChordView } from "./chordViews";
import { useSettings } from "./settings/settingsContext";

/** The chosen view is one setting, so Analysis, Chord sheet and Practice always agree. */
export function useChordView(): [ChordView, (view: ChordView) => void] {
  const { settings, update } = useSettings();
  const stored = settings.practice.chordView;
  return [isChordView(stored) ? stored : "intermediate", (chordView) => update("practice", { chordView })];
}
