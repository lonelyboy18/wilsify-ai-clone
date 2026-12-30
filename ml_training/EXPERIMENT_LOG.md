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

## 25 Dec 2026: version 1.2, extra-note chords

Goal: name 7, maj7, m7, sus, add9 and quick passing chords better. `synth_dataset.py --rich` made 4,000 songs where most chords
have an extra note and many bars hold a chord of half a beat to one beat. Version 1.1 was fine-tuned for 5 epochs (guitar clips
twice, 600 older songs, 1,600 rich songs per epoch; more weight on quality and change). Blends of 40, 70 and 100% new were
compared after decoding on player 00-02's progression 3, 150 generated songs and 150 rich songs. 70% was picked by hand: 100%
named more extra notes but also put them on plain chords (15% of plain chords in rich songs, against 11%). This was fixed
before the test data was looked at. Tested once, share right in %:

| | tempo (4%) | or half/double | key | time signature | beats | chord root | major/minor chord |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New players, new progression (30): 1.1 | 66.7 | 86.7 | 96.7 | 93.3 | 77.5 | 76.6 | 74.6 |
| New players, new progression (30): **1.2** | 80.0 | 93.3 | 96.7 | 100.0 | 81.0 | 78.4 | 76.1 |
| All test players (90): 1.1 | 75.6 | 90.0 | 77.8 | 95.6 | 78.2 | 74.9 | 72.0 |
| All test players (90): **1.2** | 82.2 | 93.3 | 80.0 | 98.9 | 82.6 | 76.3 | 74.2 |
| Full band, tinyAAM (20): 1.1 | 70.0 | 95.0 | 55.0 | 85.0 | 87.7 | 96.3 | 94.1 |
| Full band, tinyAAM (20): **1.2** | 70.0 | 95.0 | 65.0 | 85.0 | 87.2 | 96.1 | 93.5 |

Full chord names on the test players, by seconds, against the chords both annotations agree on:

| | all | extra-note chords | 7 | maj7 | m7 | sus2 | sus4 | dim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1 | 62.6 | 47.1 | 67 | 31 | 34 | 0 | 10 | 69 |
| **1.2** | 65.2 | 51.4 | 72 | 38 | 37 | 0 | 12 | 73 |

An extra-note name is right 57% of the time, as before. Rich songs: full names 61.7 to 69.4, chords under half a second 30 to
37. Those songs also helped to pick the blend. Reference clips: key 18 of 19, as before.
Still weak: sus chords on real guitar (only 26 to 53 seconds to test on) and very quick chords. Changing the decoder's change
cost did not help the quick ones, so its settings stayed. Real recordings of those chords are the next thing to try.

## 29 Dec 2026: v2, Wavo 1.2 and lv-chordia on the same recordings (nothing was trained)

`python -m evaluation.compare_engines`, mir_eval 0.8.2, share of seconds right in %. Players 03-05: no engine learned from them, but
two of the three chord progressions are ones Wavo learned from other players. lv-chordia is measured only; it stays blocked in the product.

| | root | major/minor | sevenths | full |
| --- | --- | --- | --- | --- |
| Clear parts, checked labels (1,729 s): v2 | 70.6 | 70.2 | 56.3 | 53.8 |
| Wavo 1.2 | 91.3 | 89.7 | 78.5 | 77.3 |
| lv-chordia | 88.3 | 89.9 | 82.3 | 79.3 |
| ALL parts, old labels (2,742 s): v2 | 57.2 | 55.9 | 44.0 | 42.3 |
| Wavo 1.2 | 78.9 | 77.9 | 68.3 | 66.5 |
| lv-chordia | 77.0 | 76.7 | 68.7 | 65.5 |

Wavo beats v2 on everything. Against lv-chordia only the root on clear parts is a sure difference (+1.3 to +5.0).
Overlap: Wavo learned from players 00-02; v2 (written rules, key weights fitted on made songs) and lv-chordia (1,217 songs from other
collections, listed in the package) from none.

**Plain chord when the whole name is unsure** (`python -m evaluation.safer_names`). Development result, not a final test. One limit for
"95% of shown major/minor names are right", set on two of players 03-05 and tested on the third. The app was not changed.

| | limits | full name | simplified | "?" | shown major/minor right |
| --- | --- | --- | --- | --- | --- |
| Clear parts: today | 0.50 | 72.0 | 0 | 27.3 | 96.7 |
| Clear parts: tried | 0.44-0.51 | 82.7 | 6.5 | 10.2 | 94.7 |
| ALL parts: today | 0.50 | 59.9 | 0 | 39.1 | 94.7 |
| ALL parts: tried, limits set on ALL parts | 0.73-0.75 | 43.0 | 6.3 | 49.7 | 94.8 |
| ALL parts: tried, limits from the clear parts | 0.44-0.51 | 71.1 | 7.2 | 20.8 | 89.6 |

Of the names that were simplified, the whole name was right 84% of the time on clear parts: simplifying hides more right maj7 and m7 than wrong ones.

## 30 Dec 2026: v2's tuning fix on real guitar (nothing was trained, the setting is off)

v2 measures how far a recording is out of tune in semitones and hands it to a function that wants thirds of a semitone, so only a third is
corrected. `V2_FULL_TUNING=1` corrects all of it. It is off by default. `python -m evaluation.robustness --fix`: 85 GuitarSet clips of players 00-02,
clear parts, major/minor right in %. Rule written before the run: clean clips lose at most 1 point, and 20, 30 and 40 cents off, both ways, improve
with a 95% range above zero. **Passed.** A clip counts as worse or better from 1 point.

| cents | off | on | change (95% range) | clips worse / better / same |
| --- | --- | --- | --- | --- |
| clean | 75.6 | 75.2 | -0.4 (-2.0 to +1.2) | 34 / 31 / 20 |
| -50 | 9.0 | 72.9 | +63.8 (+57.5 to +69.5) | 2 / 80 / 3 |
| -40 | 20.0 | 75.9 | +56.0 (+50.7 to +60.9) | 2 / 81 / 2 |
| -30 | 47.9 | 74.9 | +27.0 (+21.7 to +32.4) | 9 / 67 / 9 |
| -20 | 68.2 | 75.2 | +6.9 (+4.3 to +9.8) | 23 / 48 / 14 |
| -10 | 73.3 | 74.0 | +0.7 (-1.4 to +2.5) | 20 / 34 / 31 |
| +10 | 74.9 | 73.7 | -1.2 (-4.1 to +1.9) | 39 / 29 / 17 |
| +20 | 62.1 | 75.8 | +13.7 (+8.8 to +18.8) | 17 / 60 / 8 |
| +30 | 25.8 | 72.6 | +46.8 (+39.6 to +53.0) | 5 / 76 / 4 |
| +40 | 7.5 | 57.1 | +49.5 (+40.7 to +57.9) | 5 / 61 / 19 |
| +50 | 1.3 | 1.1 | -0.2 (-2.1 to +2.5) | 11 / 5 / 69 |

The average hides swings: of the clean clips 12 lost more than 10 points and 5 won more than 10. The worst, 00_Jazz1-200-B, fell from 91.5 to 0: the
tuning was measured well (4 cents), but v2 then heard one long G/B instead of B and E7. So the rule was passed, but a drop of up to 2 points on clean
clips is not ruled out.

At 50 cents a song lies exactly between two keys, so no correction can know the right name. Not measured: full bands and players 03-05.

## 30 Dec 2026: the genre test. Made songs, not real songs (nothing was trained)

`python -m evaluation.score_genres`: 208 locked test-only songs in 13 genres, share of seconds right in %. The songs are clean and close to what Wavo
learned from, so its numbers here are not its accuracy on records.

Every second counts. Where the app shows "?", the first lines score the chord the engine had in mind, for v2 and Wavo alike; the others count every "?" as wrong.

| | root | major/minor | sevenths | full | "?" |
| --- | --- | --- | --- | --- | --- |
| v2, hidden chord | 83.4 | 82.2 | 44.9 | 40.6 | 2 |
| Wavo 1.2, hidden chord | 99.1 | 99.1 | 95.3 | 92.9 | 6 |
| v2, "?" is wrong | 82.5 | 81.5 | 44.6 | 40.2 | 2 |
| Wavo 1.2, "?" is wrong | 93.1 | 94.8 | 91.7 | 88.6 | 6 |

Weakest by full chord, "?" as wrong: Wavo Afrobeat 71.9, country/folk 79.4, pop 83.6; v2 jazz 16.7, Afrobeat 26.2, bossa/samba 30.8.
Sevenths leaves out sus and dim, which it has no name for; full counts them. v2 gets its few sus4 and dim chords right more often than its sevenths
in blues and bossa/samba, so its full score is the higher one there.

Phone sound, major/minor (`python -m evaluation.robustness --score-only`):

| | "?" | hidden chord | "?" is wrong |
| --- | --- | --- | --- |
| guitar, clean: v2 / Wavo | 4 / 14 | 75.6 / 94.0 | 73.7 / 83.4 |
| guitar, phone: v2 / Wavo | 6 / 23 | 71.0 / 91.4 | 68.0 / 75.2 |
| full band, clean: v2 / Wavo | 2 / 28 | 82.4 / 93.6 | 81.3 / 69.9 |
| full band, phone: v2 / Wavo | 6 / 48 | 72.0 / 83.6 | 69.4 / 49.3 |

Wavo learned from guitar players 00-02, so its guitar rows only show the drop. On full bands with every "?" as wrong, v2 scores higher than Wavo,
because Wavo shows "?" for many chords it has right.
