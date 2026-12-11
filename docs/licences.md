# Licences and Data Provenance

## Synthetic Sandbox Data (`feed/`)
- All images (`feed/media/*.jpg`, `feed/known_originals/*.jpg`), audio clips (`feed/media/*.wav`), video clips (`feed/media/*.avi`), and feed metadata (`feed/feed.json`, `feed/fresh_feed.json`, `feed/fact_checks.json`) were generated procedurally by `feed/generate_data.py` with zero personal data or third-party copyrighted media.

## Core Python Dependencies
| Package | Licence | Purpose |
|---|---|---|
| `streamlit` | Apache-2.0 | Interactive reviewer dashboard |
| `pillow` | HPND (MIT-style) | Image I/O, EXIF reading, ELA, perceptual hashing |
| `numpy` | BSD-3-Clause | Array signal processing & FFT forensics |
| `scipy` | BSD-3-Clause | 2D DCT perceptual hashing |
| `scikit-learn` | BSD-3-Clause | Multilingual word/char TF-IDF & cosine similarity |
| `pandas` | BSD-3-Clause | Queue tables & evaluation summaries |
| `altair` | BSD-3-Clause | Cross-platform spread timeline charts |
| `matplotlib` | PSF-based | Confusion matrix & calibration reliability plots |
| `pydantic` | MIT | Interface contract validation |
| `pytest` | MIT | Automated test suite |

## Optional Pretrained Models (Disabled by Default Offline)
- `umm-maybe/AI-image-detector` (Hugging Face, Apache-2.0 / check model card before commercial use) — enabled only when `ENABLE_HF_MODELS=1`.
- `openai/whisper-tiny` (MIT) — optional live ASR when `ENABLE_HF_MODELS=1`.
- `motheecreator/Deepfake-audio-detection` (check Hugging Face model card) — optional live audio spoof check when `ENABLE_HF_MODELS=1`.
