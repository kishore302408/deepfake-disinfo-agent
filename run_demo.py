"""One-command launcher for the Proactive Deepfake & Disinformation Agent."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Proactive Deepfake and Disinformation Agent launcher"
    )
    parser.add_argument(
        "--mode",
        choices=["dashboard", "pipeline", "eval"],
        default="dashboard",
        help="Run Streamlit reviewer dashboard (default), CLI pipeline, or full evaluation suite.",
    )
    parser.add_argument("--port", type=int, default=8501, help="Streamlit server port.")
    parser.add_argument(
        "--demo-cache",
        action="store_true",
        help="Use offline demo_cache.json in pipeline mode.",
    )
    args = parser.parse_args()

    if args.mode == "pipeline":
        sys.path.insert(0, str(PROJECT_ROOT))
        from agent.pipeline import AgentPipeline

        pipe = AgentPipeline(base_dir=PROJECT_ROOT)
        recs = pipe.run_feed(use_demo_cache=args.demo_cache)
        print(f"Processed {len(recs)} items. Top 5 highest-priority review queue items:")
        for r in recs[:5]:
            print(f"  - {r['item_id']}: {r['verdict']} (conf={r['confidence']:.2f}, prio={r['priority']:.2f})")
        return 0

    if args.mode == "eval":
        sys.path.insert(0, str(PROJECT_ROOT))
        from eval.calibrate import run_calibration
        from eval.evaluate import run_evaluation
        from eval.unseen_test import run_unseen_evaluation

        print("== Evaluation ==")
        print(json.dumps(run_evaluation(), indent=2))
        print("== Calibration ==")
        print(json.dumps(run_calibration(), indent=2))
        print("== Unseen Generator & Fresh Feed ==")
        print(json.dumps(run_unseen_evaluation(), indent=2))
        return 0

    app_path = PROJECT_ROOT / "dashboard" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
    ]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
