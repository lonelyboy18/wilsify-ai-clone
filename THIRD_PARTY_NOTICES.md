# Third-party notices

Models, sounds and libraries whose licence matters for shipping Wilsify AI. Checked 22 Dec 2026. This is an engineering
record, not legal advice: have a lawyer check it before a paid launch.

## Attribution required (CC-BY-4.0)

**PANNs pretrained models** (tells talking from singing, `backend/services/sheet_generation.py`). Qiuqiang Kong, Yin Cao,
Turab Iqbal, Yuxuan Wang, Wenwu Wang, Mark D. Plumbley, "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio
Pattern Recognition", arXiv:1912.10211. Weights: https://zenodo.org/records/3987831, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used unmodified. The `panns-inference` code is MIT.

**GuitarSet** (training recordings for the `onnx_v1` model from version 1.1 on). Q. Xi, R. Bittner, J. Pauwels, X. Ye,
J. P. Bello, "GuitarSet: A Dataset for Guitar Transcription", ISMIR 2018, https://zenodo.org/records/3371780, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed for training: other speeds, mixed takes, phone sound.
Show this credit in the app too (an "About" or "Credits" page).

## Allowed in production

| Component | Licence | Note |
| --- | --- | --- |
| `onnx_v1` model | ours | trained on our own generated audio and, from 1.1 on, GuitarSet (credit above), see `ml_training/LICENSES.md` |
| FluidR3Mono_GM soundfont | MIT | keep `frontend/public/sounds/FluidR3Mono_License.md` |
| faster-whisper and OpenAI Whisper weights | MIT | official sizes only in safe mode |
| Basic Pitch, code and weights | Apache-2.0 | the model card lists MAESTRO, iKala and MedleyDB among its training data; their own terms are stricter |
| Score Reader, code and weights | Apache-2.0 | reads sheet music photos; its model card says it was trained only on the author's own generated pages. Keep its LICENSE and NOTICE |
| M2M100 418M, code and weights | MIT | offline lyrics translation (Meta) |
| Beat This!, code and weights | MIT | its authors warn that some training data is under limited licences; not reached in safe mode |
| onnxruntime, FastAPI, music21, librosa | MIT / BSD / ISC | |
| soxr, lameenc, libsndfile | LGPL | used as separate, replaceable libraries |

## Blocked by `COMMERCIAL_SAFE_MODE=1`

`backend/services/license_guard.py` refuses these before anything is imported or downloaded.

| Component | Used for | Why |
| --- | --- | --- |
| `htdemucs`, `htdemucs_6s` weights | stem splitter, vocal isolation | licence unclear. The code is MIT, and the README says nothing separate about the weights. Trained on MUSDB18-HQ (research use) and 800 other songs. Copies are labelled MIT by some and CC-BY-NC by others |
| `puar-playground/btc-chord` | chords in the `pipeline` engine | trained on research-only chord datasets |
| `lv-chordia` | fallback chords | package is MIT; weights trained on research-only chord datasets |
| `allin1` | song sections | trained on research-only data; depends on madmom, whose models are non-commercial |

Not used: `homr` (AGPL-3.0; offering it over a network means publishing our source).
