# Experiment log

22 Dec 2026, CPU only (2 cores). Every number was measured. "Synthetic" = 100 validation songs of 40 s that were never
trained on, scored end to end with `score_synth.py`. "Clips" = the 20 reference clips, exact key / key counting relative
major-minor, out of 19. Clips were scored after each iteration and never used for training or for choosing settings.

| Step | Synthetic root | symbol | slash bass | beat F | meter | key | Clips key | Kept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 before this work | 0.690* | 0.496* | - | 0.474* | 0.762* | 0.479* | 15 / 16 | - |
| v2 with refitted key scoring | 0.698 | 0.506 | 0.436 | 0.480 | 0.750 | 0.630 | 18 / 18 | yes |
| 1. first full training, 8 epochs, 6,000 clips | 0.937 | 0.821 | 0.353 | 0.889 | 0.710 | 0.794 | 18 / 19 | yes |
| 2. slash frames weighted x4, meter head, 4 more epochs | 0.937 | 0.841 | 0.646 | 0.901 | 0.810 | 0.804 | 17 / 19 | yes |
| 3. key decision refitted from chord cues + network | - | - | - | - | - | no gain | not run | no |
| 4. 24 s windows (was 12 s), 3,000 new clips, 2 more epochs | 0.943 | 0.852 | 0.665 | 0.901 | 0.830 | 0.794 | 18 / 19 | **yes, final** |

\* first 80 of the 100 songs.

## Notes

**v2 key scoring.** The dominant bias showed up on synthetic songs too: v2 answered the V chord's key in 19% of 684
songs. Adding "share of chords that belong to the key", cadences, first/last chord and V-I moves, with weights from a
logistic regression on those songs, cut that to 12%. It fixed TEST_001, 003, 011 and 014 and broke TEST_006 (G -> D).
The dead secondary-dominant branch is now reachable; chord accuracy on synthetic songs did not change (0.690 / 0.495).

**1 -> 2.** Slash chords were missed because only about one frame in ten has a bass that is not the root. Weighting those
frames fixed most of it. TEST_003 moved from B flat major to its relative, G minor.

**3, rolled back.** Fitted on 628 songs, checked by cross-validation on 771: it fixed 13 keys and broke 15. The keys
left over are mostly relative pairs, where the same chord loop fits both.

**Decoder settings** (change cost, key costs, meter weight) were swept on 160 other songs. Results were flat, so the
starting values stayed, except the slash margin (0.35 -> 0), which gained 0.035 on slash bass.

**4.** The idea was that longer windows help with relative keys. On synthetic songs key accuracy did not move (0.804 ->
0.794, one song), but chords, slash bass and meter improved. TEST_003 is B flat major again. The 17 <-> 18 changes on the
clips are single songs and prove nothing by themselves.

Stopped after iteration 4: every target in the plan was met.

## 24 Dec 2026: version 1.1, real guitar

Version 1 fine-tuned with `fine_tune.py` (4 epochs, about 75 minutes on 2 CPU cores): 603 clips made from GuitarSet players
00-02, progressions 1 and 2, mixed with 1,300 generated songs per epoch. The new weights had gained on guitar and lost a
little on generated songs, so the two versions were blended. 70% new was best on the setting-choosing data (players 00-02,
progression 3, and 150 generated songs) and was fixed before the test data was looked at. Tested once, share right in %:

| | tempo (4%) | or half/double | key | time signature | beats | chord root | major/minor chord |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New players, new progression (30): 1.0 | 63.3 | 76.7 | 90.0 | 80.0 | 60.8 | 66.7 | 63.6 |
| New players, new progression (30): **1.1** | 66.7 | 86.7 | 96.7 | 93.3 | 77.5 | 76.6 | 74.6 |
| All test players (90): 1.0 | 58.9 | 82.2 | 71.1 | 83.3 | 60.1 | 66.0 | 61.2 |
| All test players (90): **1.1** | 75.6 | 90.0 | 77.8 | 95.6 | 78.2 | 74.9 | 72.0 |
| Full band, tinyAAM (20): 1.0 | 65.0 | 95.0 | 55.0 | 90.0 | 87.6 | 95.6 | 93.0 |
| Full band, tinyAAM (20): **1.1** | 70.0 | 95.0 | 55.0 | 85.0 | 87.7 | 96.3 | 94.1 |

The first two rows are the fairest: all players in GuitarSet play the same 30 pieces. Reference clips: key 18 of 19, as before.
Worse: one full-band time signature, and "key or its relative" on full band (80 to 65). Generated songs, per frame: root 0.949
to 0.942, symbol 0.848 to 0.831.
