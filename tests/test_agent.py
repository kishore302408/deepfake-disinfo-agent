"""Tests for reasoning, priority ranking, reliability wrapper, storage, and watcher."""

from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import triage  # noqa: E402
from agent.pipeline import AgentPipeline  # noqa: E402
from agent.reasoning import synthesize_verdict  # noqa: E402
from agent.schemas import ReviewerFeedback  # noqa: E402
from agent.storage import AgentStorage  # noqa: E402
from agent.watcher import FeedSimulator  # noqa: E402


def test_conflict_resolution_recycled_real_image_is_misleading_context() -> None:
    item = {
        "id": "synthetic_conflict",
        "type": "image",
        "path": "",
        "caption": "URGENT flood today",
        "account": "acct_1",
        "account_age_days": 4,
        "platform": "social",
        "timestamp": "2027-01-10T10:00:00",
    }
    outputs = [
        {"tool": "metadata_provenance", "result": "inconclusive", "score": 0.48, "evidence": "No EXIF"},
        {"tool": "near_duplicate", "result": "recycled_match", "score": 0.94, "evidence": "Matches 2019 flood"},
        {"tool": "image_classifier", "result": "real", "score": 0.14, "evidence": "Natural sensor noise"},
        {"tool": "cross_modal", "result": "mismatch", "score": 0.91, "evidence": "2019 photo vs 2027 caption"},
        {"tool": "spread_coordination", "result": "organic", "score": 0.28, "evidence": "New account"},
    ]
    verdict = synthesize_verdict(item, outputs)
    assert verdict.verdict == "misleading_context"
    assert verdict.confidence >= 0.75
    assert verdict.priority > 0.65


def test_tool_failure_safe_fallback() -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("Simulated tool crash")

    item = {
        "id": "crash_test",
        "type": "text",
        "path": "",
        "caption": "Hello",
        "account": "u1",
        "account_age_days": 100,
        "platform": "social",
        "timestamp": "2027-01-10T10:00:00",
    }
    with patch.object(triage, "_invoke_tool", boom):
        out = triage.run_tool_safe("speech_claim_check", item, retries=1)
    assert out["tool"] == "speech_claim_check"
    assert out["result"] == "inconclusive"
    assert "Simulated tool crash" in out["evidence"]


def test_storage_and_feedback_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        storage = AgentStorage(db_path)
        pipe = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage)
        recs = pipe.run_feed(limit=6, prefer_llm=False)
        assert len(recs) == 6
        # Sorted descending by priority
        assert recs == sorted(recs, key=lambda r: r["priority"], reverse=True)

        storage.log_feedback(
            ReviewerFeedback(
                item_id=recs[0]["item_id"],
                agent_verdict=recs[0]["verdict"],
                reviewer_verdict="uncertain",
                action="override",
                notes="Test override",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )
        fb = storage.list_feedback()
        assert len(fb) == 1
        assert fb[0]["action"] == "override"


def test_feed_simulator_and_fresh_feed_end_to_end() -> None:
    sim = FeedSimulator(PROJECT_ROOT / "feed" / "fresh_feed.json")
    assert len(sim.items) == 16
    first = sim.next_item()
    assert first is not None and first["id"] == "fresh_001"
    assert sim.remaining() == 15

    with tempfile.TemporaryDirectory() as tmp:
        storage = AgentStorage(Path(tmp) / "fresh.db")
        pipe = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage)
        recs = pipe.run_feed(feed_path=PROJECT_ROOT / "feed" / "fresh_feed.json", prefer_llm=False)
        assert len(recs) == 16
        assert any(r["verdict"] == "uncertain" for r in recs)
        assert any(r["verdict"] == "misleading_context" for r in recs)
