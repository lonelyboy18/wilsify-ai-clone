# wavo: final report

22 Dec 2026. Built on commit 3880503, branch `wilbur`. All numbers were measured. Per-iteration detail: `EXPERIMENT_LOG.md`.

## Result

| | Target | v2 before | v2 now | wavo |
| --- | --- | --- | --- | --- |
| Reference clips, exact key (19) | 18 | 15 | 18 | 18 |
| Reference clips, exact or relative key | - | 16 | 18 | 19 |
| Synthetic: chord root | 0.88 | 0.690* | 0.698 | 0.943 |
| Synthetic: full chord symbol | 0.82 | 0.496* | 0.506 | 0.852 |
| Synthetic: slash bass | - | - | 0.436 | 0.665 |
| Synthetic: beat F (70 ms) | 0.85 | 0.474* | 0.480 | 0.901 |
| Synthetic: downbeat F | - | 0.440* | 0.444 | 0.909 |
| Synthetic: tempo within 4% / also counting double and half | - | - | 0.58 / 0.79 | 0.78 / 0.90 |
| Synthetic: meter | - | 0.762* | 0.750 | 0.830 |

Synthetic = 100 validation songs of 40 s, scored end to end. \* first 80 of them.
Wrong clips: v2 TEST_006 (D for G), wavo TEST_011 (E minor for G or E major).

## What these numbers do not show

- **Chord, beat, tempo and meter accuracy on real recordings is unknown.** The clips only have key labels. The synthetic
  songs come from the same generator as the training songs, so they flatter wavo and are hard on v2.
- On the real clips the two engines agree on the chord root 67% of the time. Nothing here says which one is right.
- 19 songs is a small test: one song is 5 points. The clips were scored after each iteration but never tuned on.
- Tempo can still come out at half or double speed (TEST_005: 65 against v2's 130). 6/8 is the weakest meter, and
  TEST_002 and TEST_017 are reported as 6/8 and need checking by ear.
- Not run on Windows. The clips were scored in a Linux VM on the laptop.

That is why v2 stays the default.

## Speed and memory (laptop CPU, Linux VM)

| | v2 | wavo | Limit |
| --- | --- | --- | --- |
| Mean per clip, including ffmpeg | 2.6 s | 1.1 s | - |
| Slowest clip | 4.5 s | 2.2 s | - |
| Per 60 s of audio, warm | - | 0.5 s | 2.5 s |
| Peak memory, longest clip (137 s) | - | 407 MB | 800 MB |

No stem separation. Chords per minute on the clips: 17 to 58, so no flicker.

## The model

6.6 M parameters, 26 MB file (opset 17), difference from PyTorch 8e-7. Trained on 9,000 generated 24 s clips on a 2-core
CPU, about 4 hours over three rounds. Weights are not in git: `artifacts/wavo_1_0.wavo` and `.pt`.

## Changes from the plan

- Committed on `wilbur`, not a new branch, as Wilbur asked.
- GuitarSet was not used: its site was blocked from the training machine. The loader was only tested on a made-up file.
- The lowest filters are slightly shorter than strict constant-Q, because a true C1 filter is 1.6 s long and blurs chord changes.
- v2's beat tracker was not changed. wavo is the answer to drumless recordings.
- The v2 key change broke one clip while fixing four, so `--fail-on-regression` reports TEST_006.

## Licences

See `LICENSES.md`. Training used our own generated audio and one MIT soundfont. No pretrained weights and no
non-commercial data. The app itself still ships Demucs, BTC and others for its other features; that is unchanged.

## Tests

Full suite in the workspace: 840 passed, 14 failed, 4 errors. On the laptop VM: 753 passed, 48 failed, 4 errors. Every one of those
failures also happens without these changes; they come from packages missing in those environments and timing checks.
17 new tests pass.

## Use it

In `backend/.env` set `ANALYSIS_ENGINE=wavo` and restart. If the model file is missing, the app logs a warning and uses v2.

    cd backend
    python -m evaluation.run_evaluation --engines v2,wavo --out-dir ../ml_training/eval_runs

## Full GPU training

    bash ml_training/train_gpu.sh        # 20,000 clips, 40 epochs; setup is described at the top of the file

Not run: no GPU was available.

## What would help most

1. Timed chords and beats for real songs (the ground-truth sheet), at least 6 clips to start. Without them nobody can
   say whether wavo should become the default.
2. GuitarSet as real training audio.

## Files

Changed: `backend/services/analysis_engine.py`, `backend/main.py`, `backend/evaluation/run_evaluation.py`,
`backend/.env.example`. Added: `backend/services/wavo/`, `backend/tests/test_wavo.py`,
`backend/tests/test_key_scoring.py`, `ml_training/`. Not touched: `sheet_scan.py`, `Sheet.tsx`, `Chords.tsx`,
`AiTutorDrawer.tsx`, `.env`.
