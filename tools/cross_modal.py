"""Tool 7: Cross-modal consistency check (caption vs transcript vs archival/media signals)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tools.base import get_field, make_tool_output
from tools.near_duplicate import lookup_original
from tools.speech_claim_check import get_transcript

BREAKING_HINTS = (
    "today",
    "right now",
    "this morning",
    "tonight",
    "minutes ago",
    "hour ago",
    "breaking",
    "urgent",
    "just happened",
    "live now",
    "अभी",
    "आज",
    "இப்போது",
    "இன்று",
)


def _text_similarity(a: str, b: str) -> float:
    if not a.strip() or not b.strip():
        return 0.0
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    mat = vec.fit_transform([a, b])
    return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])


def run(
    item: Any,
    base_dir: Path | None = None,
    prior_signals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare caption, spoken transcript, and archival/media provenance for mismatches."""
    media_type = get_field(item, "type", "text")
    caption = get_field(item, "caption", "").strip()
    post_ts = get_field(item, "timestamp", "")
    cap_lower = caption.lower()

    if media_type == "text":
        return make_tool_output(
            tool="cross_modal",
            result="inconclusive",
            score=0.40,
            evidence="Text-only post has no secondary visual or audio modality to cross-check.",
        )

    # 1. Check temporal / context mismatch for recycled images
    if media_type == "image":
        orig_res = (prior_signals or {}).get("near_duplicate_lookup") or lookup_original(item, base_dir=base_dir)
        if orig_res.get("matched") and orig_res.get("entry"):
            entry = orig_res["entry"]
            orig_date_str = entry.get("captured_date", "")
            year_gap = 0
            if orig_date_str and post_ts:
                try:
                    orig_dt = datetime.fromisoformat(orig_date_str)
                    post_dt = datetime.fromisoformat(post_ts)
                    year_gap = post_dt.year - orig_dt.year
                except ValueError:
                    year_gap = 0

            claims_breaking = any(h in cap_lower for h in BREAKING_HINTS)
            # Check semantic alignment with original archival title
            title_sim = _text_similarity(caption, entry.get("title", ""))
            if year_gap >= 1 or claims_breaking or title_sim < 0.25:
                return make_tool_output(
                    tool="cross_modal",
                    result="mismatch",
                    score=0.91,
                    evidence=(
                        f"Cross-modal/temporal mismatch: caption frames image as current/breaking "
                        f"event, but visual hash matches archival photo '{entry['filename']}' "
                        f"({orig_date_str}, '{entry['title']}')."
                    ),
                )

        return make_tool_output(
            tool="cross_modal",
            result="consistent",
            score=0.14,
            evidence="Image visual provenance shows no archival date or context conflict with caption.",
        )

    # 2. Audio / Video: compare caption vs spoken transcript
    transcript = (prior_signals or {}).get("transcript") or get_transcript(item, base_dir=base_dir)
    if not transcript or not caption:
        return make_tool_output(
            tool="cross_modal",
            result="inconclusive",
            score=0.42,
            evidence="Missing caption or spoken transcript for audio/video cross-modal check.",
        )

    sim = _text_similarity(caption, transcript)
    if sim < 0.16:
        return make_tool_output(
            tool="cross_modal",
            result="mismatch",
            score=0.89,
            evidence=(
                f"Cross-modal mismatch (similarity={sim:.2f}): post caption ('{caption[:65]}') "
                f"does not match spoken transcript ('{transcript[:75]}')."
            ),
        )

    return make_tool_output(
        tool="cross_modal",
        result="consistent",
        score=0.12,
        evidence=f"Caption aligns with spoken transcript (similarity={sim:.2f}).",
    )
