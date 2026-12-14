# Proactive Deepfake and Disinformation Agent

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=kishore302408/deepfake-disinfo-agent&branch=main&mainModule=dashboard/app.py)

**[🔗 Live demo](https://kishore302408-deepfake-disinfo-agent-dashboardapp-jofozo.streamlit.app/)**

An autonomous multi-modal agentic system built for **CyberPeace ISR Hackathon — Problem 1: Agentic AI Tools**. It continuously watches simulated social, messaging, and video feeds, orchestrates 8 forensic verification tools, detects coordinated multi-account spread, ranks items by `confidence × harm × spread`, and explains every verdict in plain language — choosing `"uncertain"` instead of guessing when evidence is weak or conflicting.

## Deploy to Streamlit Community Cloud

Click the button above or open **[Deploy on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=kishore302408/deepfake-disinfo-agent&branch=main&mainModule=dashboard/app.py)** (or go to [share.streamlit.io](https://share.streamlit.io/) -> **Create app**):

- **Repository:** `kishore302408/deepfake-disinfo-agent`
- **Branch:** `main`
- **Main file path:** `dashboard/app.py`
- **Optional App Secrets** (only needed if you want LLM tool-calling enabled instead of the built-in offline rule agent):
  ```toml
  OPENAI_API_KEY = "sk-..."
  ```

## Quick Start (Local One-Command Run)

```bash
pip install -r requirements.txt
python run_demo.py
```

Other modes:

```bash
# Run the full agent pipeline from CLI and print top priority queue
python run_demo.py --mode pipeline

# Run evaluation, calibration, and unseen-generator benchmarks
python run_demo.py --mode eval

# Run automated test suite (contracts, 8 tools, agent, and Streamlit AppTest)
pytest -q
```

> **Offline & Zero-Key Ready:** Works 100% offline with built-in signal forensics, multilingual (English, Hindi, Tamil) fact-check retrieval, rule-based agentic fallback, and precomputed `feed/demo_cache.json`. If `OPENAI_API_KEY` is set, the LLM tool-calling orchestrator activates automatically.

## Repository Structure

```text
deepfake-disinfo-agent/
├── agent/                  # Schemas, SQLite storage, triage/reliability, reasoning, LLM loop, watcher, pipeline
├── dashboard/              # Streamlit reviewer dashboard & theme config
├── tools/                  # 8 modular forensic tools (one file per tool) + shared contract helper
├── eval/                   # Precision/recall/F1, calibration reliability curves, unseen-generator tests
├── feed/                   # Synthetic media generator, known_originals/, fact_checks.json, feed.json, fresh_feed.json, demo_cache.json
├── docs/                   # Architecture, decisions log, responsible-AI notes, licences, evaluation report, abstract outline
├── tests/                  # Pytest suite including Streamlit AppTest
├── run_demo.py             # One-command launcher
└── requirements.txt
```

## The 8 Forensic Tools

1. [`tools/metadata_provenance.py`](tools/metadata_provenance.py): EXIF camera tags, AI generator software tags, capture-date conflicts, edit traces, C2PA/JUMBF markers.
2. [`tools/near_duplicate.py`](tools/near_duplicate.py): 64-bit dHash + DCT pHash lookup against `feed/known_originals/` to catch recycled archival photos.
3. [`tools/ai_image_detector.py`](tools/ai_image_detector.py): Ensemble of Error Level Analysis (ELA), 2D FFT checkerboard/radial spectral forensics, RGB residual correlation, JPEG blockiness protection, and optional HuggingFace pipeline.
4. [`tools/video_deepfake.py`](tools/video_deepfake.py): Frame sampling (MJPEG AVI / GIF / MP4), skin/face-ROI artifact scoring, and temporal flicker detection with anomalous frame ranges.
5. [`tools/voice_spoof.py`](tools/voice_spoof.py): WAV waveform & spectral forensics (digital silence dropouts, >5.2 kHz vocoder energy, F0 pitch jitter CV) + optional HF audio spoof pipeline.
6. [`tools/speech_claim_check.py`](tools/speech_claim_check.py): Speech transcription (Whisper when enabled, cached ASR sidecar offline) + hybrid word/char n-gram retrieval over 55 EN/HI/TA fact-checks.
7. [`tools/cross_modal.py`](tools/cross_modal.py): Cross-checks captions against spoken transcripts and archival photo dates to flag `misleading_context`.
8. [`tools/spread_coordination.py`](tools/spread_coordination.py): Clusters near-identical posts from new accounts inside a time window across `social -> messaging -> video`.

## Interface Contracts

- **Feed item (`feed/feed.json`)**: `{"id", "type", "path", "caption", "account", "account_age_days", "platform", "timestamp"}`
- **Tool output**: `{"tool", "result", "score", "evidence"}`
- **Final verdict**: `{"item_id", "verdict", "confidence", "evidence", "explanation", "priority", "tool_trace"}`

## Documentation

- [Architecture & Worked Example](docs/architecture.md)
- [Evaluation Report](docs/evaluation_report.md)
- [Engineering Decisions Log](docs/decisions.md)
- [Responsible AI & Limitations](docs/responsible_ai.md)
- [Licences & Provenance](docs/licences.md)
- [Abstract Slide Outline](docs/abstract_outline.md)
