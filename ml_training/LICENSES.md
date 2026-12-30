# Licence record for wavo

Everything that touched the weights in `artifacts/wavo_1_0.wavo`. Checked 22 Dec 2026. Not legal advice.

## Training data

| Source | Licence | Used for |
| --- | --- | --- |
| Songs composed by `data/synth_dataset.py` (progressions in `data/theory.py`) | our own code | all training and validation clips |
| `frontend/public/sounds/FluidR3Mono_GM.sf3` | MIT (Frank Wen 2000-2002, 2008; Michael Cowgill 2014-16; see `FluidR3Mono_License.md` next to it) | sampled guitars, keys, basses, drums, lead instruments |
| Karplus-Strong strings, formant voice, noise and rooms in `data/synth_dataset.py` | our own code | the rest of the sound |
| GuitarSet (Xi et al., ISMIR 2018) | CC-BY-4.0, attribution needed | version 1.1 only: 60 recordings of players 00-02 (progressions 1 and 2) and their 60 solo takes for training, 30 more (progression 3) for choosing the blend. From https://zenodo.org/records/3371780. Commercial use is allowed with credit. Credit is in `THIRD_PARTY_NOTICES.md`. `data/guitarset_labels_v2.csv` holds chord labels we changed: each row has the old label, the new one and the reason (made by `data/clean_guitarset.py` from GuitarSet's own notes). The original files are not changed. Nothing has been trained with it yet |

The MIT licence asks that its copyright notice stays with copies of the soundfont. Keep `FluidR3Mono_License.md` in the app.

The 20 reference clips (`TEST_001`-`TEST_020`) were never used for training or for choosing settings. They were only scored.

No pretrained weights were used: training starts from random numbers. Demucs, BTC, lv-chordia, All-In-One, homr, madmom,
MUSDB18, Isophonics, UsPop2002, Robbie Williams and Harmonix were not used in any form.

## Test-only songs in thirteen genres (made 29-30 Dec 2026)

`data/genre_test.py` and `data/genre_test_manifest.json`. **Never used for training, tuning or choosing settings.** The songs stay on the
laptop, outside git. Our own chord patterns; no song was copied.

| Soundfont | Licence | Fingerprint (SHA-256) | Where |
| --- | --- | --- | --- |
| FluidR3Mono_GM.sf3 (half of the songs) | MIT, as above | `cfcd66d89e8386823400eca64934b14fbea7bf48ba1f00d21189af1262794ec2` | shipped with the website |
| GeneralUser GS 2.0.3 by S. Christian Collins (half of the songs) | GeneralUser GS License v2.0: free for any music, private or commercial, and in software. Its author can't be fully sure where every sample came from, so it is used for these test sounds only and **not shipped with the app** | `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe` | not in git; https://github.com/mrbumpy409/GeneralUser-GS (`documentation/LICENSE.txt`, read 29 Dec 2026) |

## Software

| Package | Licence | Where |
| --- | --- | --- |
| numpy, scipy | BSD-3-Clause | engine and training |
| onnxruntime | MIT | engine |
| librosa | ISC | audio loading and resampling |
| soundfile | BSD-3-Clause (bundles libsndfile, LGPL-2.1) | audio loading |
| soxr (through librosa) | LGPL-2.1-or-later | resampling, dynamically linked |
| torch | BSD-3-Clause, with permissively licensed parts | training only |
| onnx | Apache-2.0 | training only (export) |
| numba | BSD-2-Clause | training only (synthesis); already a librosa dependency |
| tinysoundfont | MIT | training only (plays the soundfont) |
