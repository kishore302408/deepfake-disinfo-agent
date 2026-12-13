"""Reasoning engine: conflict resolution, confidence calibration, abstain band, and priority scoring."""

from __future__ import annotations

import re
from typing import Any

from agent.schemas import FinalVerdict, VerdictType
from tools.base import get_field

HARM_TOPIC_KEYWORDS: list[tuple[str, float, tuple[str, ...]]] = [
    (
        "violence",
        1.00,
        (
            "collapse",
            "collapsed",
            "explosion",
            "curfew",
            "riot",
            "riots",
            "arson",
            "dam",
            "flood",
            "flooding",
            "derailment",
            "volcano",
            "cyanide",
            "अस्पताल",
            "बाढ़",
            "बांध",
            "அணை",
            "வெள்ள",
        ),
    ),
    (
        "elections",
        0.95,
        (
            "election",
            "polling",
            "ballot",
            "voter",
            "voting",
            "booth",
            "चुनाव",
            "मतदान",
            "வोट",
            "வாக்காளர்",
        ),
    ),
    (
        "health",
        0.90,
        (
            "virus",
            "cure",
            "oxygen",
            "hospital",
            "dengue",
            "pneumonia",
            "diabetes",
            "vaccine",
            "antibiotic",
            "वायरस",
            "इलाज",
            "காய்ச்சல்",
        ),
    ),
    (
        "money_scams",
        0.85,
        (
            "kyc",
            "upi",
            "otp",
            "bank",
            "crypto",
            "rupee",
            "rupees",
            "qr",
            "fine",
            "grant",
            "fee",
            "frozen",
            "बैंक",
            "एटीएम",
            "வங்கி",
            "ஓடிபி",
            "ரூபாய்",
            "மின்சார",
        ),
    ),
]


def infer_harm_topic(text: str) -> tuple[str, float]:
    """Classify topic harm weight in [0.55, 1.00] from caption/transcript."""
    low = text.lower()
    for topic, weight, kws in HARM_TOPIC_KEYWORDS:
        if any(kw in low for kw in kws):
            return topic, weight
    return "general", 0.55


def compute_priority(
    verdict: VerdictType,
    confidence: float,
    harm_weight: float,
    spread_score: float,
    account_age_days: int,
) -> float:
    """Compute review queue priority: confidence x harm x spread (adjusted by verdict risk)."""
    spread_factor = 0.55 + 0.45 * max(0.0, min(1.0, spread_score))
    if account_age_days <= 7:
        spread_factor = min(1.0, spread_factor + 0.08)

    raw = confidence * harm_weight * spread_factor
    if verdict == "real":
        # Confirmed real content needs minimal urgent reviewer attention
        return round(min(0.30, 0.22 * raw), 4)
    if verdict == "uncertain":
        # Uncertain items on high-harm topics still warrant human review, below high-confidence fakes
        return round(min(0.82, max(0.32, 0.85 * raw)), 4)
    return round(min(1.0, max(0.25, raw * 1.12)), 4)


def synthesize_verdict(
    item: dict[str, Any],
    tool_outputs: list[dict[str, Any]],
    abstain_threshold: float = 0.62,
    transcript: str = "",
) -> FinalVerdict:
    """Resolve conflicts across tool outputs into a calibrated FinalVerdict."""
    by_tool = {out["tool"]: out for out in tool_outputs}
    media_type = get_field(item, "type", "text")
    item_id = get_field(item, "id", "unknown")
    caption = get_field(item, "caption", "")
    acct_age = int(get_field(item, "account_age_days", 365))

    meta = by_tool.get("metadata_provenance")
    dup = by_tool.get("near_duplicate")
    img = by_tool.get("image_classifier")
    vid = by_tool.get("video_deepfake")
    aud = by_tool.get("voice_spoof")
    clm = by_tool.get("speech_claim_check")
    xm = by_tool.get("cross_modal")
    spr = by_tool.get("spread_coordination")

    primary = {"image": img, "video": vid, "audio": aud}.get(media_type)
    primary_res = primary["result"] if primary else "inconclusive"
    primary_score = float(primary["score"]) if primary else 0.45

    dup_matched = dup is not None and dup["result"] == "recycled_match"
    xm_mismatch = xm is not None and xm["result"] == "mismatch"
    clm_contra = clm is not None and clm["result"] == "contradicted"
    clm_supp = clm is not None and clm["result"] == "supported"
    spr_coord = spr is not None and spr["result"] == "coordinated"
    meta_ai = meta is not None and meta["result"] == "ai_generated"
    meta_real = meta is not None and meta["result"] == "real"

    # Build human-readable evidence list ordered by signal salience
    evidence: list[str] = []
    for out in sorted(tool_outputs, key=lambda o: abs(float(o["score"]) - 0.45), reverse=True):
        if out["result"] in {"no_match", "organic"} and float(out["score"]) < 0.25:
            continue
        evidence.append(f"[{out['tool']}] {out['evidence']}")
    if not evidence:
        evidence = [f"[{o['tool']}] {o['evidence']}" for o in tool_outputs[:3]]

    verdict: VerdictType
    confidence: float
    summary_parts: list[str] = []

    # 1. Misleading context (recycled genuine photo OR cross-modal caption/transcript mismatch)
    if xm_mismatch or (dup_matched and primary_res != "ai_generated"):
        verdict = "misleading_context"
        signals = [float(x["score"]) for x in (dup, xm, clm) if x is not None and x["score"] >= 0.65]
        confidence = min(0.96, max(0.76, sum(signals) / max(1, len(signals)) + 0.05))
        if dup_matched:
            summary_parts.append(
                "The image matches an older archival photograph rather than a new event."
            )
        if xm_mismatch:
            summary_parts.append(
                "The post caption contradicts the underlying media provenance or spoken transcript."
            )
        if clm_contra:
            summary_parts.append("The associated claim is contradicted by fact-check records.")

    # 1b. Misleading context: authentic (or ambiguous) media carrying a debunked claim.
    #     Genuine media re-used with a false claim is misleading context, not fake media.
    elif clm_contra and primary is not None and primary_res in {"real", "inconclusive"} and not meta_ai and not spr_coord:
        verdict = "misleading_context"
        confidence = max(0.68, min(0.90, float(clm["score"]) * 0.92))
        summary_parts.append(
            "The media itself shows no synthetic artefacts, but the associated claim is "
            "contradicted by fact-check records."
        )
        summary_parts.append(
            "Authentic media re-used with a false claim is misleading context rather than fabricated media."
        )

    # 2. Likely fake (synthetic media OR contradicted false claim / coordinated disinfo)
    elif (
        primary_res == "ai_generated"
        or meta_ai
        or clm_contra
        or (spr_coord and not clm_supp)
    ):
        verdict = "likely_fake"
        fake_signals: list[float] = []
        if primary_res == "ai_generated":
            fake_signals.append(primary_score)
            summary_parts.append(f"Forensic media analysis detected synthetic {media_type} artefacts.")
        if meta_ai:
            fake_signals.append(float(meta["score"]))
            summary_parts.append("File metadata indicates AI generation or timeline tampering.")
        if clm_contra:
            fake_signals.append(float(clm["score"]))
            summary_parts.append("Claim verification matched a known false claim in the fact-check corpus.")
        if spr_coord:
            fake_signals.append(float(spr["score"]))
            summary_parts.append("Coordinated multi-account spread across new accounts was detected.")
        if primary_res == "real" and clm_contra:
            # Media looks authentic/ambiguous, but claim itself is debunked
            confidence = max(0.68, min(0.90, float(clm["score"]) * 0.92))
        else:
            avg_sig = sum(fake_signals) / max(1, len(fake_signals))
            bonus = 0.06 if len(fake_signals) >= 2 else 0.0
            confidence = min(0.97, max(0.66, avg_sig + bonus))

    # 3. Uncertain (abstain band: inconclusive primary detector, no strong debunk/verification)
    elif primary is not None and primary_res == "inconclusive" and not clm_supp:
        verdict = "uncertain"
        confidence = round(0.45 + 0.10 * (1.0 - abs(primary_score - 0.5) * 2.0), 4)
        summary_parts.append(
            "Forensic signals are inconclusive (e.g., low resolution or missing metadata), "
            "and no matching fact-check resolved the claim."
        )
        summary_parts.append("Flagged as 'uncertain' for human inspection rather than guessing.")

    # 4. Real (media looks authentic, no contradiction, and either verified or consistent)
    else:
        verdict = "real"
        real_strengths: list[float] = []
        if primary is not None and primary_res == "real":
            real_strengths.append(1.0 - primary_score)
        if meta_real:
            real_strengths.append(1.0 - float(meta["score"]))
        if clm_supp:
            real_strengths.append(1.0 - float(clm["score"]))
        if xm is not None and xm["result"] == "consistent":
            real_strengths.append(1.0 - float(xm["score"]))
        if not real_strengths:
            real_strengths.append(0.70)
        confidence = min(0.95, max(0.64, sum(real_strengths) / len(real_strengths)))

        if confidence < abstain_threshold:
            verdict = "uncertain"
            summary_parts.append(
                "Calibrated confidence falls below the certainty threshold; abstaining for human review."
            )
        else:
            summary_parts.append("No synthetic manipulation, archival recycling, or coordinated burst was detected.")
            if clm_supp:
                summary_parts.append("The post aligns with a verified advisory in the fact-check archive.")

    topic, harm_weight = infer_harm_topic(f"{caption} {transcript}")
    spread_score = float(spr["score"]) if spr else 0.15
    priority = compute_priority(verdict, confidence, harm_weight, spread_score, acct_age)

    explanation = " ".join(summary_parts) + f" [Topic risk: {topic}, priority: {priority:.2f}]."

    trace = [
        {
            "step": idx + 1,
            "tool": out["tool"],
            "result": out["result"],
            "score": out["score"],
            "evidence": out["evidence"],
        }
        for idx, out in enumerate(tool_outputs)
    ]

    return FinalVerdict(
        item_id=item_id,
        verdict=verdict,
        confidence=round(confidence, 4),
        evidence=evidence[:5],
        explanation=explanation,
        priority=priority,
        tool_trace=trace,
    )
