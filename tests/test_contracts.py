"""Contract tests ensuring FeedItem, all 8 ToolOutputs, and FinalVerdict match Section 2.2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_agent import analyze_item  # noqa: E402
from agent.schemas import FeedItem, FinalVerdict, ToolOutput  # noqa: E402
from tools import (  # noqa: E402
    ai_image_detector,
    cross_modal,
    metadata_provenance,
    near_duplicate,
    speech_claim_check,
    spread_coordination,
    video_deepfake,
    voice_spoof,
)


def _load_feed(name: str = "feed.json") -> list[dict]:
    return json.loads((PROJECT_ROOT / "feed" / name).read_text(encoding="utf-8"))


def test_feed_items_match_contract() -> None:
    for name in ("feed.json", "fresh_feed.json"):
        items = _load_feed(name)
        assert len(items) > 0
        for raw in items:
            parsed = FeedItem(**raw)
            assert set(raw.keys()) == {
                "id",
                "type",
                "path",
                "caption",
                "account",
                "account_age_days",
                "platform",
                "timestamp",
            }
            assert parsed.id == raw["id"]


def test_all_eight_tools_return_exact_four_keys() -> None:
    feed = _load_feed("feed.json")
    campaigns = spread_coordination.detect_campaigns(feed)
    img_item = next(x for x in feed if x["type"] == "image")
    aud_item = next(x for x in feed if x["type"] == "audio")
    vid_item = next(x for x in feed if x["type"] == "video")
    txt_item = next(x for x in feed if x["type"] == "text")

    outputs = [
        metadata_provenance.run(img_item),
        near_duplicate.run(img_item),
        ai_image_detector.run(img_item),
        video_deepfake.run(vid_item),
        voice_spoof.run(aud_item),
        speech_claim_check.run(txt_item),
        cross_modal.run(aud_item),
        spread_coordination.run(txt_item, campaigns=campaigns),
    ]
    for out in outputs:
        assert set(out.keys()) == {"tool", "result", "score", "evidence"}
        validated = ToolOutput(**out)
        assert 0.0 <= validated.score <= 1.0


def test_final_verdict_contract() -> None:
    feed = _load_feed("feed.json")
    campaigns = spread_coordination.detect_campaigns(feed)
    sample = next(x for x in feed if x["id"] == "post_018")
    verdict = analyze_item(sample, base_dir=PROJECT_ROOT, feed_context=feed, campaigns=campaigns, prefer_llm=False)
    dumped = verdict.model_dump()
    assert set(dumped.keys()) == {
        "item_id",
        "verdict",
        "confidence",
        "evidence",
        "explanation",
        "priority",
        "tool_trace",
    }
    assert isinstance(FinalVerdict(**dumped), FinalVerdict)
