# System Architecture & Worked Example

## Architecture Overview

```mermaid
flowchart LR
    F["Simulated Feed (feed.json / fresh_feed.json)"] --> W["Watcher & FeedSimulator"]
    W --> A["Agent Orchestrator (LLM Tool-Calling / Rule Fallback)"]
    A --> T1["1. Metadata & Provenance"]
    A --> T2["2. Near-Duplicate Hash"]
    A --> T3["3. AI-Image Ensemble"]
    A --> T4["4. Video Deepfake Check"]
    A --> T5["5. Voice-Spoof Detector"]
    A --> T6["6. Speech & EN/HI/TA Claim Check"]
    A --> T7["7. Cross-Modal Consistency"]
    A --> T8["8. Spread & Coordination"]
    T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8 --> R["Reasoning, Conflict Resolution & Abstain Band"]
    R --> P["Priority Engine (confidence × harm × spread)"]
    P --> DB["SQLite Store (verdicts, tool_cache, feedback)"]
    DB --> UI["Streamlit Reviewer Dashboard"]
```

## Worked Example: Recycled 2019 Flood Photo (`post_018`)

1. **Incoming Post**: `post_018` (`type: image`, `platform: social`, `account_age_days: 5`, `timestamp: 2027-01-10T10:22:00`, caption: *"URGENT: Chembarambakkam dam wall collapsed today causing sudden citywide flooding!"*).
2. **Tool 1 (`metadata_provenance`)**: `inconclusive` (`0.48`) — EXIF stripped by platform re-encoding.
3. **Tool 2 (`near_duplicate`)**: `recycled_match` (`0.98+`) — matches `orig_flood_2019.jpg` (captured `2019-11-14`, Chennai).
4. **Tool 3 (`image_classifier`)**: `real` (`0.14`) — the photo itself is genuine camera imagery, not AI-generated!
5. **Tool 6 (`speech_claim_check`)**: `contradicted` (`0.96`) — matches `fc_004` (State Disaster Management Authority debunking the 2019 recycled flood rumour).
6. **Tool 7 (`cross_modal`)**: `mismatch` (`0.91`) — 2027 breaking caption contradicts 2019 archival origin.
7. **Reasoning & Conflict Resolution**: Although `image_classifier` says `real`, `near_duplicate` + `cross_modal` resolve the conflict as **`misleading_context`** (not `real` and not `likely_fake`), ranked high in the priority queue (`violence/disaster` harm weight = `1.00`) with a clear plain-language explanation for the reviewer.
