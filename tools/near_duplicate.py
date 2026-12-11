"""Tool 2: Near-duplicate / reverse-image perceptual hashing against known originals."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.fft import dct

from tools.base import PROJECT_ROOT, get_field, make_tool_output, resolve_media_path

try:
    import imagehash as _imagehash  # type: ignore
except Exception:
    _imagehash = None


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) from luminance gradients."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def compute_phash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit DCT perceptual hash (pHash)."""
    if _imagehash is not None:
        return int(str(_imagehash.phash(img, hash_size=hash_size)), 16)
    size = hash_size * 4
    gray = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct_2d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = dct_2d[:hash_size, :hash_size]
    med = np.median(low.flatten()[1:])
    bits = 0
    for val in (low > med).flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (h1 ^ h2).bit_count()


@lru_cache(maxsize=4)
def load_originals_index(originals_dir_str: str) -> list[dict[str, Any]]:
    """Load and hash all known archival originals once."""
    originals_dir = Path(originals_dir_str)
    index_path = originals_dir / "index.json"
    if not index_path.exists():
        return []
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    indexed: list[dict[str, Any]] = []
    for entry in entries:
        img_path = originals_dir / entry["filename"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as img:
            indexed.append(
                {
                    **entry,
                    "dhash": compute_dhash(img),
                    "phash": compute_phash(img),
                }
            )
    return indexed


def lookup_original(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Find closest archival match for an image item."""
    raw_path = get_field(item, "path", "")
    path = resolve_media_path(raw_path, base_dir=base_dir)
    originals_dir = (base_dir or PROJECT_ROOT) / "feed" / "known_originals"
    if not originals_dir.exists():
        originals_dir = PROJECT_ROOT / "feed" / "known_originals"

    entries = load_originals_index(str(originals_dir.resolve()))
    if path is None or not entries:
        return {"matched": False, "distance": 64, "entry": None}

    with Image.open(path) as img:
        d_q = compute_dhash(img)
        p_q = compute_phash(img)

    best_entry = None
    best_dist = 64
    for entry in entries:
        d_dist = hamming_distance(d_q, entry["dhash"])
        p_dist = hamming_distance(p_q, entry["phash"])
        combined = min(d_dist, p_dist) if abs(d_dist - p_dist) <= 6 else round(0.5 * (d_dist + p_dist))
        if combined < best_dist:
            best_dist = combined
            best_entry = entry

    matched = best_entry is not None and best_dist <= 7
    return {
        "matched": matched,
        "distance": int(best_dist),
        "entry": best_entry,
    }


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Run near-duplicate reverse-image search against the local originals index."""
    media_type = get_field(item, "type", "text")
    if media_type != "image":
        return make_tool_output(
            tool="near_duplicate",
            result="no_match",
            score=0.10,
            evidence=f"Near-duplicate image index lookup skipped for '{media_type}' item.",
        )

    res = lookup_original(item, base_dir=base_dir)
    dist = res["distance"]
    entry = res["entry"]

    if res["matched"] and entry is not None:
        similarity = round(max(0.0, 1.0 - dist / 64.0), 4)
        score = max(0.76, similarity)
        return make_tool_output(
            tool="near_duplicate",
            result="recycled_match",
            score=score,
            evidence=(
                f"Near-duplicate of known original '{entry['filename']}' "
                f"(captured {entry['captured_date']}, {entry['location']}; "
                f"title: '{entry['title']}'; Hamming distance {dist}/64)."
            ),
        )

    return make_tool_output(
        tool="near_duplicate",
        result="no_match",
        score=0.08,
        evidence=f"No match in local originals index (closest Hamming distance {dist}/64).",
    )
