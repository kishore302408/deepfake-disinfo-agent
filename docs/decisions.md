# Engineering Decisions Log

| Date | Decision | Choice Made | Alternatives Considered | Rationale |
|---|---|---|---|---|
| Day 0 | Interface Contracts | Strict Pydantic schemas (`FeedItem`, `ToolOutput`, `FinalVerdict`) with 4-key tool output | Ad-hoc dicts per tool | Lets agent, dashboard, and all 8 tools evolve independently without breaking integration. |
| Day 1 | Zero-Dependency Synthetic Media | Procedural Pillow images, 16kHz PCM WAVs, and pure-Python RIFF MJPEG `.avi` clips | Downloading third-party datasets or requiring `ffmpeg` | Guarantees 100% synthetic sandbox-safe media with zero real personal data and instant offline execution. |
| Day 2 | Perceptual Hash Threshold | Combined dHash + DCT pHash with Hamming threshold `<= 7/64` | Single dHash at `<= 10/64` | Eliminated false archival collisions on visually similar sky/bridge layouts while preserving cropped/compressed match recall. |
| Day 3 | Multilingual Claim Retrieval | Hybrid word + character 3–5 n-gram TF-IDF over 55 EN/HI/TA claims (`sim >= 0.38`) | English-only word TF-IDF or mandatory neural download | Works seamlessly across English, Hindi Devanagari, and Tamil offline without model download failures. |
| Day 4 | Agent Orchestration & Fallback | OpenAI tool-calling loop with deterministic rule-based triage & conflict synthesis fallback | LLM-only orchestration | Keeps system fully functional offline or if API keys/quotas fail during live demos. |
| Day 5 | Storage & Persistence | SQLite (`verdicts`, `feedback`, `tool_cache`) with explicit per-operation connection close | In-memory JSON only | Survives dashboard reloads, supports human feedback logging, and avoids Windows file-lock errors. |
| Day 6 | Abstain-First Calibration | Explicit `uncertain` verdict path when primary detector is inconclusive or confidence `< 0.62` | Binary real/fake forced classification | Prevents confident false alarms on low-resolution thumbnails and unseen generator families. |
