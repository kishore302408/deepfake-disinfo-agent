"""Seen vs unseen generator evaluation and unseen fresh_feed.json test."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.pipeline import AgentPipeline  # noqa: E402
from agent.storage import AgentStorage  # noqa: E402
from eval.evaluate import run_evaluation  # noqa: E402
from tools import ai_image_detector  # noqa: E402


def run_unseen_evaluation(reports_dir: Path | None = None) -> dict[str, Any]:
    """Compare seen Generator Family A vs unseen Generator Family B and run fresh_feed.json."""
    out_dir = reports_dir or (PROJECT_ROOT / "eval" / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    feed_items = json.loads((PROJECT_ROOT / "feed" / "feed.json").read_text(encoding="utf-8"))
    feed_labels = json.loads((PROJECT_ROOT / "feed" / "labels.json").read_text(encoding="utf-8"))
    fresh_items = json.loads((PROJECT_ROOT / "feed" / "fresh_feed.json").read_text(encoding="utf-8"))
    fresh_labels = json.loads((PROJECT_ROOT / "feed" / "fresh_labels.json").read_text(encoding="utf-8"))

    seen_ai = [it for it in feed_items if feed_labels[it["id"]]["generator_family"] == "family_a"]
    unseen_ai = [it for it in fresh_items if fresh_labels[it["id"]]["generator_family"] == "family_b"]

    # 1. Image-detector-only recall (without claim-check/metadata assistance)
    seen_det_hits = sum(1 for it in seen_ai if ai_image_detector.run(it)["result"] == "ai_generated")
    unseen_det_hits = sum(1 for it in unseen_ai if ai_image_detector.run(it)["result"] == "ai_generated")
    unseen_det_inc = sum(1 for it in unseen_ai if ai_image_detector.run(it)["result"] == "inconclusive")

    # 2. Full-agent verdict recall (ensemble + claim check + metadata)
    with tempfile.TemporaryDirectory() as tmp:
        s1 = AgentStorage(Path(tmp) / "seen.db")
        seen_recs = {r["item_id"]: r for r in AgentPipeline(PROJECT_ROOT, s1).run_feed(PROJECT_ROOT / "feed" / "feed.json", prefer_llm=False)}
        s2 = AgentStorage(Path(tmp) / "fresh.db")
        fresh_recs = {r["item_id"]: r for r in AgentPipeline(PROJECT_ROOT, s2).run_feed(PROJECT_ROOT / "feed" / "fresh_feed.json", prefer_llm=False)}

    seen_agent_hits = sum(1 for it in seen_ai if seen_recs[it["id"]]["verdict"] == "likely_fake")
    unseen_agent_hits = sum(1 for it in unseen_ai if fresh_recs[it["id"]]["verdict"] == "likely_fake")
    unseen_agent_abstain = sum(1 for it in unseen_ai if fresh_recs[it["id"]]["verdict"] == "uncertain")

    # 3. Full fresh_feed summary
    fresh_eval = run_evaluation(
        feed_path=PROJECT_ROOT / "feed" / "fresh_feed.json",
        labels_path=PROJECT_ROOT / "feed" / "fresh_labels.json",
        reports_dir=Path(tempfile.gettempdir()),
    )

    comparison_rows = [
        {
            "Split": "Seen generator (Family A)",
            "Items": len(seen_ai),
            "Image detector recall": round(seen_det_hits / max(1, len(seen_ai)), 4),
            "Full agent recall": round(seen_agent_hits / max(1, len(seen_ai)), 4),
            "Abstained (uncertain)": 0,
        },
        {
            "Split": "Unseen generator (Family B)",
            "Items": len(unseen_ai),
            "Image detector recall": round(unseen_det_hits / max(1, len(unseen_ai)), 4),
            "Full agent recall": round(unseen_agent_hits / max(1, len(unseen_ai)), 4),
            "Abstained (uncertain)": unseen_agent_abstain,
        },
    ]

    summary = {
        "seen_detector_recall": comparison_rows[0]["Image detector recall"],
        "unseen_detector_recall": comparison_rows[1]["Image detector recall"],
        "unseen_detector_inconclusive": unseen_det_inc,
        "seen_agent_recall": comparison_rows[0]["Full agent recall"],
        "unseen_agent_recall": comparison_rows[1]["Full agent recall"],
        "fresh_feed_exact_accuracy": fresh_eval["exact_accuracy"],
        "fresh_feed_harmful_f1": fresh_eval["harmful_f1"],
        "fresh_feed_false_alarm_rate": fresh_eval["false_alarm_rate"],
        "comparison_rows": comparison_rows,
    }
    (out_dir / "unseen_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_unseen_evaluation(), indent=2))
