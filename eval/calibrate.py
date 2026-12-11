"""Confidence calibration, reliability curve, and abstain-band threshold tuning."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.pipeline import AgentPipeline  # noqa: E402
from agent.storage import AgentStorage  # noqa: E402


def run_calibration(reports_dir: Path | None = None) -> dict[str, Any]:
    """Compute reliability curve bins, ECE, and abstain threshold sweep."""
    out_dir = reports_dir or (PROJECT_ROOT / "eval" / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    feed_p = PROJECT_ROOT / "feed" / "feed.json"
    labels = json.loads((PROJECT_ROOT / "feed" / "labels.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        storage = AgentStorage(Path(tmp) / "cal.db")
        pipe = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage, abstain_threshold=0.62)
        records = pipe.run_feed(feed_path=feed_p, prefer_llm=False)

    bins = [(0.4, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.01)]
    bin_stats: list[dict[str, Any]] = []
    ece = 0.0
    total = len(records)

    for lo, hi in bins:
        subset = [r for r in records if lo <= float(r["confidence"]) < hi]
        if not subset:
            continue
        avg_conf = float(np.mean([r["confidence"] for r in subset]))
        acc = float(np.mean([1.0 if r["verdict"] == labels[r["item_id"]]["verdict"] else 0.0 for r in subset]))
        ece += (len(subset) / max(1, total)) * abs(avg_conf - acc)
        bin_stats.append(
            {
                "bin": f"{lo:.2f}-{min(hi, 1.0):.2f}",
                "count": len(subset),
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(acc, 4),
            }
        )

    # Sweep abstain thresholds
    threshold_sweep: list[dict[str, Any]] = []
    for thr in (0.55, 0.60, 0.62, 0.68, 0.75):
        with tempfile.TemporaryDirectory() as tmp:
            storage = AgentStorage(Path(tmp) / f"sweep_{thr}.db")
            pipe = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage, abstain_threshold=thr)
            recs = pipe.run_feed(feed_path=feed_p, prefer_llm=False)
        acc_all = sum(1 for r in recs if r["verdict"] == labels[r["item_id"]]["verdict"]) / len(recs)
        abstain_n = sum(1 for r in recs if r["verdict"] == "uncertain")
        non_abstain = [r for r in recs if r["verdict"] != "uncertain"]
        selective_acc = (
            sum(1 for r in non_abstain if r["verdict"] == labels[r["item_id"]]["verdict"]) / len(non_abstain)
            if non_abstain
            else 0.0
        )
        threshold_sweep.append(
            {
                "abstain_threshold": thr,
                "exact_accuracy": round(acc_all, 4),
                "selective_accuracy": round(selective_acc, 4),
                "abstain_count": abstain_n,
            }
        )

    summary = {
        "ece": round(ece, 4),
        "bins": bin_stats,
        "threshold_sweep": threshold_sweep,
        "chosen_abstain_threshold": 0.62,
    }
    (out_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Reliability plot
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot([0.35, 1.0], [0.35, 1.0], "--", color="#64748B", label="Perfect calibration")
    if bin_stats:
        xs = [b["mean_confidence"] for b in bin_stats]
        ys = [b["empirical_accuracy"] for b in bin_stats]
        ax.plot(xs, ys, "o-", color="#2563EB", linewidth=2.2, markersize=8, label=f"Agent (ECE={ece:.3f})")
    ax.set_xlim(0.35, 1.02)
    ax.set_ylim(0.35, 1.05)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability Diagram (Confidence vs Actual Correctness)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_curve.png", dpi=140)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_calibration(), indent=2))
