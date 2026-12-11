"""Shared helpers and strict contract builders for all 8 forensic tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.schemas import ToolOutput

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TOOL_NAMES = (
    "metadata_provenance",
    "near_duplicate",
    "image_classifier",
    "video_deepfake",
    "voice_spoof",
    "speech_claim_check",
    "cross_modal",
    "spread_coordination",
)


def make_tool_output(
    tool: str,
    result: str,
    score: float,
    evidence: str,
) -> dict[str, Any]:
    """Validate and return the exact 4-field tool output contract."""
    validated = ToolOutput(
        tool=tool,
        result=result,
        score=max(0.0, min(1.0, float(score))),
        evidence=evidence.strip() or "No evidence recorded",
    )
    return validated.model_dump()


def resolve_media_path(raw_path: str, base_dir: Path | None = None) -> Path | None:
    """Resolve a feed item's relative media path safely against project root."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    roots = [base_dir] if base_dir is not None else []
    roots.extend([PROJECT_ROOT, Path.cwd()])
    for root in roots:
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    return None


def get_field(item: Any, key: str, default: Any = "") -> Any:
    """Read a field uniformly from either a dict or a FeedItem model."""
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)
