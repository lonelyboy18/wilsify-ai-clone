# Launch readiness

22 Dec 2026, branch `wilbur`, code at `593a4cd`. Every number below was measured on that commit.

**Verdict: not ready for a paid launch.** The licence guard works, but tempo, beats and chords have never been scored on real songs.

## 1. Accuracy on the 20 real clips

Run `20261222-162516`: 20 clips, no errors, no regressions. `ground_truth.csv` holds only the key, for 19 clips.

| Metric | v2 | wavo | Clips with a true answer |
| --- | --- | --- | --- |
| `key_correct` | 94.7% (18/19) | 94.7% (18/19) | 19 |
| `key_related` | 94.7% (18/19) | 100% (19/19) | 19 |
| `bpm_abs_error`, `bpm_within_1` | not measurable | not measurable | 0 |
| `chord_root_acc`, `progression_chord_recall` | not measurable | not measurable | 0 |
| `beat_f` | not measurable | not measurable | 0 |
| Seconds per clip, mean / max | 3.49 / 6.14 | 1.55 / 2.96 | 20 |

Wrong key: v2 on TEST_006, wavo on TEST_011. The two engines agree on tempo within 2 BPM on 13 of 20 clips.

## 2. Default engine: `v2` stays

Promotion needs wavo to tie or beat v2 on key, tempo and chords. Key is a tie. **Blocked by `bpm_abs_error` and
`progression_chord_recall` / `chord_root_acc`: no clip has a true tempo or chords.** wavo is ahead on synthetic songs,
but it was trained on that kind of audio, so that does not count here. To unblock: fill BPM and chords in
`ground_truth.csv`, then import and evaluate again.

GuitarSet fine-tune: not run, `tmp/guitarset/` does not exist.

## 3. Commercial licence checklist (`COMMERCIAL_SAFE_MODE=1`)

PASS = may be used in production. BLOCKED = the server refuses it before importing or downloading.

| Component | Status | In safe mode |
| --- | --- | --- |
| v2 (librosa), wavo (our model) | PASS | all song analysis |
| faster-whisper (MIT) | PASS | lyrics, on the full mix; accuracy not measured |
| Basic Pitch (Apache-2.0), PANNs (CC-BY-4.0, credited) | PASS | unchanged |
| `htdemucs` | BLOCKED | stem splitter off (503); other tools use the full mix |
| `btc-chord`, `lv-chordia`, `allin1` | BLOCKED | the `pipeline` engine becomes `v2` |
| `homr` (AGPL-3.0) | BLOCKED | photo scanning off; removed from `requirements.txt` |
| `homr` in `backend/venv` | **ACTION** | still installed on the laptop: `pip uninstall homr` |
| Production environment | **ACTION** | no deployment config in the repo sets safe mode: set `COMMERCIAL_SAFE_MODE=1` on the server |

Sources and wording: `THIRD_PARTY_NOTICES.md`. Not legal advice.

## 4. Tests

| Run | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- |
| The five release test files (laptop, Linux VM) | 94 | 0 | 0 | 0 |
| Full backend suite (cloud, Linux) | 939 | 14 | 4 | 8 |

The 14 failures and 4 errors were there before this work (packages missing on the test machine). Not tested: Windows,
the real models running with safe mode off, real faster-whisper lyrics (tests use a stand-in).

## 5. `git status` after the release commit (backend, ml_training)

```
 M backend/services/wavo/decode.py
 M backend/services/wavo/engine.py
 M backend/tests/test_wavo.py
```

These three are a half/double-tempo change that was already in the working tree, left uncommitted on purpose. On 360
synthetic songs it fixed 3 tempos and broke 15. Nothing was pushed; no model files or audio were committed.
