"""End-to-end agent pipeline combining watcher, spread detection, analysis, and demo cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.llm_agent import analyze_item
from agent.schemas import FinalVerdict
from agent.storage import AgentStorage
from agent.watcher import FeedSimulator
from tools.base import PROJECT_ROOT
from tools.spread_coordination import detect_campaigns


class AgentPipeline:
    """Coordinates feed ingestion, spread detection, forensic analysis, and storage."""

    def __init__(
        self,
        base_dir: Path = PROJECT_ROOT,
        storage: AgentStorage | None = None,
        abstain_threshold: float = 0.62,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.storage = storage or AgentStorage(self.base_dir / "agent" / "agent_state.db")
        self.abstain_threshold = abstain_threshold

    def run_feed(
        self,
        feed_path: Path | None = None,
        limit: int | None = None,
        use_demo_cache: bool = False,
        prefer_llm: bool = True,
    ) -> list[dict[str, Any]]:
        """Process a feed end-to-end and persist verdicts in SQLite."""
        resolved_feed = feed_path or (self.base_dir / "feed" / "feed.json")
        if use_demo_cache:
            cache_path = self.base_dir / "feed" / "demo_cache.json"
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                for rec in cached[:limit] if limit else cached:
                    verdict = FinalVerdict(
                        item_id=rec["item_id"],
                        verdict=rec["verdict"],
                        confidence=rec["confidence"],
                        evidence=rec["evidence"],
                        explanation=rec["explanation"],
                        priority=rec["priority"],
                        tool_trace=rec["tool_trace"],
                    )
                    self.storage.save_verdict(verdict, rec["item"])
                return self.storage.list_verdicts(order_by_priority=True)

        sim = FeedSimulator(resolved_feed)
        items = sim.items[:limit] if limit else sim.items
        campaigns = detect_campaigns(items)
        for item in items:
            verdict = analyze_item(
                item,
                base_dir=self.base_dir,
                feed_context=items,
                campaigns=campaigns,
                storage=self.storage,
                abstain_threshold=self.abstain_threshold,
                prefer_llm=prefer_llm,
            )
            self.storage.save_verdict(verdict, item)
        return self.storage.list_verdicts(order_by_priority=True)

    def process_single_item(
        self,
        item: dict[str, Any],
        feed_context: list[dict[str, Any]],
        prefer_llm: bool = True,
    ) -> FinalVerdict:
        """Process one arriving item against the rolling feed window."""
        campaigns = detect_campaigns(feed_context)
        verdict = analyze_item(
            item,
            base_dir=self.base_dir,
            feed_context=feed_context,
            campaigns=campaigns,
            storage=self.storage,
            abstain_threshold=self.abstain_threshold,
            prefer_llm=prefer_llm,
        )
        self.storage.save_verdict(verdict, item)
        return verdict

    def build_demo_cache(self, output_path: Path | None = None) -> Path:
        """Precompute offline fallback cache for Demo Mode."""
        out = output_path or (self.base_dir / "feed" / "demo_cache.json")
        self.storage.clear_all()
        records = self.run_feed(prefer_llm=False)
        out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        return out
