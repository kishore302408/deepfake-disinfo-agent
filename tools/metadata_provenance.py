"""Tool 1: Metadata and provenance inspection (EXIF, edit traces, C2PA markers)."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from tools.base import get_field, make_tool_output, resolve_media_path

AI_SOFTWARE_HINTS = (
    "stable diffusion",
    "stablediffusion",
    "midjourney",
    "dall-e",
    "dalle",
    "comfyui",
    "automatic1111",
    "firefly",
    "ai-imagegen",
    "generative",
    "novelai",
)

EDIT_SOFTWARE_HINTS = (
    "snapseed",
    "lightroom",
    "photoshop",
    "gimp",
    "google photos",
    "instagram",
    "picsart",
)


def _parse_exif_dt(raw: str) -> datetime | None:
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    return None


def inspect_metadata(path: Path) -> dict[str, Any]:
    """Extract structured EXIF, edit traces, and C2PA markers from an image or media file."""
    info: dict[str, Any] = {
        "exists": path.exists(),
        "suffix": path.suffix.lower(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "exif": {},
        "c2pa_present": False,
        "width": 0,
        "height": 0,
    }
    if not path.exists():
        return info

    raw_bytes = path.read_bytes()
    if b"c2pa" in raw_bytes.lower() or b"jumb" in raw_bytes.lower() or b"contentcredentials" in raw_bytes.lower():
        info["c2pa_present"] = True

    if info["suffix"] in {".jpg", ".jpeg", ".png", ".webp"}:
        try:
            with Image.open(path) as img:
                info["width"], info["height"] = img.size
                raw_exif = img.getexif()
                named: dict[str, str] = {}
                for tag_id, val in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    named[str(tag_name)] = str(val)
                info["exif"] = named
        except Exception:
            pass
    return info


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Run metadata and provenance analysis on a feed item."""
    media_type = get_field(item, "type", "text")
    raw_path = get_field(item, "path", "")
    post_ts_raw = get_field(item, "timestamp", "")

    if media_type == "text" or not raw_path:
        return make_tool_output(
            tool="metadata_provenance",
            result="inconclusive",
            score=0.40,
            evidence="Text-only post has no binary media metadata to inspect.",
        )

    path = resolve_media_path(raw_path, base_dir=base_dir)
    if path is None:
        return make_tool_output(
            tool="metadata_provenance",
            result="inconclusive",
            score=0.50,
            evidence=f"Media file not found at '{raw_path}'.",
        )

    meta = inspect_metadata(path)
    exif = meta["exif"]
    software = exif.get("Software", "")
    make = exif.get("Make", "")
    model = exif.get("Model", "")
    dt_orig = exif.get("DateTimeOriginal") or exif.get("DateTime", "")
    sw_lower = software.lower()

    if any(hint in sw_lower for hint in AI_SOFTWARE_HINTS):
        return make_tool_output(
            tool="metadata_provenance",
            result="ai_generated",
            score=0.90,
            evidence=f"Software tag '{software}' indicates AI image generation; no camera hardware EXIF.",
        )

    # Check date conflict between EXIF capture date and post timestamp
    if dt_orig and post_ts_raw:
        exif_dt = _parse_exif_dt(dt_orig)
        try:
            post_dt = datetime.fromisoformat(post_ts_raw)
        except ValueError:
            post_dt = None
        if exif_dt and post_dt:
            delta_days = abs((post_dt - exif_dt).days)
            if delta_days > 180:
                return make_tool_output(
                    tool="metadata_provenance",
                    result="ai_generated",
                    score=0.82,
                    evidence=(
                        f"Metadata date conflict: EXIF DateTimeOriginal is {exif_dt.date()}, "
                        f"while post timestamp is {post_dt.date()} ({delta_days} days apart)."
                    ),
                )

    c2pa_note = " C2PA/JUMBF provenance marker detected." if meta["c2pa_present"] else ""

    if make or model:
        edit_note = f" Edited with {software}." if any(h in sw_lower for h in EDIT_SOFTWARE_HINTS) else ""
        return make_tool_output(
            tool="metadata_provenance",
            result="real",
            score=0.14 if not edit_note else 0.24,
            evidence=(
                f"Valid camera EXIF present ({make} {model}".strip()
                + (f", captured {dt_orig}" if dt_orig else "")
                + ")."
                + edit_note
                + c2pa_note
            ),
        )

    if any(h in sw_lower for h in EDIT_SOFTWARE_HINTS):
        return make_tool_output(
            tool="metadata_provenance",
            result="real",
            score=0.32,
            evidence=f"Photo editing software tag '{software}' found without camera EXIF.{c2pa_note}",
        )

    if meta["suffix"] in {".wav", ".avi", ".mp4", ".webm"}:
        return make_tool_output(
            tool="metadata_provenance",
            result="inconclusive",
            score=0.45,
            evidence=f"Container {meta['suffix']} ({meta['size_bytes'] // 1024} KB) carries no embedded provenance signature.{c2pa_note}",
        )

    dims = f"{meta['width']}x{meta['height']}" if meta["width"] else "unknown size"
    # Stripped EXIF is common on messaging forwards; treat as inconclusive rather than fake
    return make_tool_output(
        tool="metadata_provenance",
        result="inconclusive",
        score=0.48,
        evidence=f"No EXIF camera metadata present ({dims}); metadata may have been stripped by platform re-encoding.{c2pa_note}",
    )
