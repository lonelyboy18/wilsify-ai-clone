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
