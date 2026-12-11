"""Evaluation harness: precision, recall, F1, false-alarm rate, and confusion matrix."""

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

CLASSES = ["likely_fake", "misleading_context", "uncertain", "real"]
HARMFUL = {"likely_fake", "misleading_context"}


def run_evaluation(
    feed_path: Path | None = None,
    labels_path: Path | None = None,
    reports_dir: Path | None = None,
    abstain_threshold: float = 0.62,
) -> dict[str, Any]:
    """Run full-pipeline evaluation on a labelled feed and save metrics + confusion chart."""
    feed_p = feed_path or (PROJECT_ROOT / "feed" / "feed.json")
    labels_p = labels_path or (PROJECT_ROOT / "feed" / "labels.json")
    out_dir = reports_dir or (PROJECT_ROOT / "eval" / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = json.loads(labels_p.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        storage = AgentStorage(Path(tmp) / "eval.db")
        pipe = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage, abstain_threshold=abstain_threshold)
        records = pipe.run_feed(feed_path=feed_p, prefer_llm=False)

    cm = {t: {p: 0 for p in CLASSES} for t in CLASSES}
    tp = fp = fn = tn = 0
    hn_total = hn_fp = 0
    abstain_count = 0
    exact_hits = 0

    for rec in records:
        pid = rec["item_id"]
        truth = labels[pid]["verdict"]
        cat = labels[pid]["category"]
        pred = rec["verdict"]
        cm[truth][pred] += 1
        if pred == truth:
            exact_hits += 1
        if pred == "uncertain":
            abstain_count += 1

        # Harmful detection metrics (excluding true uncertain items from binary harmful/real rates)
        if truth in HARMFUL:
            if pred in HARMFUL:
                tp += 1
            elif pred != "uncertain":
                fn += 1
            else:
                fn += 1
        elif truth == "real":
            if pred in HARMFUL:
                fp += 1
            else:
                tn += 1
            if "hard_negative" in cat:
                hn_total += 1
                if pred in HARMFUL:
                    hn_fp += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0.0
    hard_neg_far = hn_fp / hn_total if hn_total else 0.0

    summary: dict[str, Any] = {
        "total_items": len(records),
        "exact_accuracy": round(exact_hits / max(1, len(records)), 4),
        "harmful_precision": round(precision, 4),
        "harmful_recall": round(recall, 4),
        "harmful_f1": round(f1, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "hard_negative_total": hn_total,
        "hard_negative_false_alarms": hn_fp,
        "hard_negative_far": round(hard_neg_far, 4),
        "abstain_count": abstain_count,
        "abstain_rate": round(abstain_count / max(1, len(records)), 4),
        "confusion_matrix": cm,
    }

    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save confusion matrix heatmap
    mat = np.array([[cm[t][p] for p in CLASSES] for t in CLASSES])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted verdict")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion Matrix (Exact Acc: {summary['exact_accuracy']:.1%}, F1: {summary['harmful_f1']:.3f})")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
