"""Triage routing and fault-tolerant tool execution (timeouts, retries, caching)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

from agent.storage import AgentStorage
from tools import (
    ai_image_detector,
    cross_modal,
    metadata_provenance,
    near_duplicate,
    speech_claim_check,
    spread_coordination,
    video_deepfake,
    voice_spoof,
)
from tools.base import get_field, make_tool_output

logger = logging.getLogger(__name__)

TOOL_DESCRIPTIONS: dict[str, str] = {
    "metadata_provenance": "Inspect EXIF camera tags, editing software traces, dates, and C2PA markers.",
    "near_duplicate": "Check perceptual image hashes against the local index of known archival originals.",
    "image_classifier": "Run ensemble AI-image forensics (ELA, FFT spectrum, sensor noise) on images.",
    "video_deepfake": "Sample video frames, score face regions, and check temporal consistency.",
    "voice_spoof": "Analyze audio waveforms for synthetic TTS pitch rigidity and vocoder artefacts.",
    "speech_claim_check": "Transcribe speech if present and match caption/transcript against fact-checks.",
    "cross_modal": "Compare caption against spoken transcript or archival photo provenance for mismatches.",
    "spread_coordination": "Detect bursts of near-identical posts from new accounts across platforms.",
}


def select_tools_for_item(item: dict[str, Any]) -> list[str]:
    """Deterministic triage plan per media type."""
    media_type = get_field(item, "type", "text")
    if media_type == "image":
        return [
            "metadata_provenance",
            "near_duplicate",
            "image_classifier",
            "speech_claim_check",
            "cross_modal",
            "spread_coordination",
        ]
    if media_type == "audio":
        return [
            "metadata_provenance",
            "voice_spoof",
            "speech_claim_check",
            "cross_modal",
            "spread_coordination",
        ]
    if media_type == "video":
        return [
            "metadata_provenance",
            "video_deepfake",
            "speech_claim_check",
            "cross_modal",
            "spread_coordination",
        ]
    return [
        "speech_claim_check",
        "spread_coordination",
    ]


def _invoke_tool(
    tool_name: str,
    item: dict[str, Any],
    base_dir: Path | None,
    feed_context: list[dict[str, Any]] | None,
    campaigns: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if tool_name == "metadata_provenance":
        return metadata_provenance.run(item, base_dir=base_dir)
    if tool_name == "near_duplicate":
        return near_duplicate.run(item, base_dir=base_dir)
    if tool_name == "image_classifier":
        return ai_image_detector.run(item, base_dir=base_dir)
    if tool_name == "video_deepfake":
        return video_deepfake.run(item, base_dir=base_dir)
    if tool_name == "voice_spoof":
        return voice_spoof.run(item, base_dir=base_dir)
    if tool_name == "speech_claim_check":
        return speech_claim_check.run(item, base_dir=base_dir)
    if tool_name == "cross_modal":
        return cross_modal.run(item, base_dir=base_dir)
    if tool_name == "spread_coordination":
        return spread_coordination.run(item, feed_context=feed_context, campaigns=campaigns)
    raise ValueError(f"Unknown tool '{tool_name}'")


def run_tool_safe(
    tool_name: str,
    item: dict[str, Any],
    base_dir: Path | None = None,
    feed_context: list[dict[str, Any]] | None = None,
    campaigns: list[dict[str, Any]] | None = None,
    storage: AgentStorage | None = None,
    timeout_sec: float = 10.0,
    retries: int = 1,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Execute one tool with caching, timeout, retry, and safe fallback."""
    item_id = get_field(item, "id", "unknown")
    # Spread results depend on evolving feed context, so skip static cache for spread_coordination
    can_cache = use_cache and storage is not None and tool_name != "spread_coordination"
    cache_key = f"{item_id}::{tool_name}::{get_field(item, 'path', '')}"
    if can_cache and storage is not None:
        cached = storage.get_cached_tool(cache_key)
        if cached is not None:
            return cached

    last_err = ""
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_invoke_tool, tool_name, item, base_dir, feed_context, campaigns)
                output = fut.result(timeout=timeout_sec)
            if can_cache and storage is not None:
                storage.set_cached_tool(cache_key, output)
            logger.debug("Tool %s on %s finished in %.3fs", tool_name, item_id, time.perf_counter() - t0)
            return output
        except FuturesTimeoutError:
            last_err = f"Timed out after {timeout_sec:.1f}s (attempt {attempt + 1})"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        logger.warning("Tool %s failed on %s: %s", tool_name, item_id, last_err)

    return make_tool_output(
        tool=tool_name,
        result="inconclusive",
        score=0.50,
        evidence=f"Tool failed safely after retries ({last_err}).",
    )
