# Evaluation Report

All metrics below were measured directly by running `eval/evaluate.py`, `eval/calibrate.py`, and `eval/unseen_test.py` with zero hardcoded item IDs.

## 1. Labelled Test Feed (`feed/feed.json`, 44 items)

| Metric | Value | Notes |
|---|---|---|
| Exact 4-class accuracy | **97.73%** (43/44) | 1 `misleading_context` item (`post_020`) predicted `likely_fake` |
| Harmful precision (`likely_fake` + `misleading_context`) | **1.000** | Zero false positives |
| Harmful recall | **1.000** | All 24 harmful items flagged |
| Harmful F1 | **1.000** | — |
| False-alarm rate (all `real` items) | **0.0%** (0/17) | Includes 7 hard negatives (blur, compressed, edited, noisy audio, compressed video) |
| Abstain rate (`uncertain`) | **6.82%** (3/44) | All 3 low-resolution ambiguous items abstained cleanly |

## 2. Confidence Calibration (`eval/calibrate.py`)

- **Expected Calibration Error (ECE):** `0.0988`
- **Chosen abstain threshold:** `0.62` (selective non-abstained accuracy: `97.56%`)
- Reliability curve saved to [reliability_curve.png](../eval/reports/reliability_curve.png) and confusion matrix to [confusion_matrix.png](../eval/reports/confusion_matrix.png).

## 3. Seen vs. Unseen Generator Generalization (`eval/unseen_test.py`)

| Split | Items | Image Detector Recall | Full Agent Recall | Abstained (`uncertain`) |
|---|---:|---:|---:|---:|
| Seen generator (Family A) | 6 | 1.00 | 1.00 | 0 |
| Unseen generator (Family B) | 4 | 0.00 (`4 inconclusive`) | 0.50 | 2 |

**Key takeaway:** As expected in real-world forensics, a single visual classifier drops sharply (`1.00 -> 0.00`) when faced with an unseen generator family. Because the agent fuses claim verification (`0.50` recovered) and an abstain-first uncertainty band (`2` flagged `uncertain`), it avoids silently passing unseen fakes as `real`.

## 4. Fresh Unseen Finale Feed (`feed/fresh_feed.json`, 16 items)

- **Exact 4-class accuracy:** **87.5%**
- **Harmful F1:** **0.875**
- **False-alarm rate on `real` items:** **0.0%**
