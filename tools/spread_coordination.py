"""Tool 8: Spread and coordination detector across accounts, time windows, and platforms."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tools.base import get_field, make_tool_output


def _parse_ts(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def detect_campaigns(
    items: list[dict[str, Any]],
    window_minutes: int = 120,
    sim_threshold: float = 0.56,
) -> list[dict[str, Any]]:
    """Group near-identical posts from distinct accounts within a time window."""
    if len(items) < 2:
        return []

    captions = [get_field(it, "caption", "") for it in items]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    mat = vec.fit_transform(captions)
    sim_mat = cosine_similarity(mat)
    times = [_parse_ts(get_field(it, "timestamp", "")) for it in items]

    visited: set[int] = set()
    campaigns: list[dict[str, Any]] = []

    for i in range(len(items)):
        if i in visited or not captions[i].strip():
            continue
        cluster = [i]
        for j in range(len(items)):
            if i == j or j in visited:
                continue
            if sim_mat[i, j] < sim_threshold:
                continue
            if times[i] and times[j]:
                delta_min = abs((times[j] - times[i]).total_seconds()) / 60.0
                if delta_min > window_minutes:
                    continue
            cluster.append(j)

        distinct_accounts = {get_field(items[k], "account", "") for k in cluster}
        if len(distinct_accounts) >= 3:
            visited.update(cluster)
            members = [items[k] for k in cluster]
            members_sorted = sorted(members, key=lambda m: get_field(m, "timestamp", ""))
            ages = [int(get_field(m, "account_age_days", 365)) for m in members_sorted]
            avg_age = float(np.mean(ages))
            young_frac = sum(1 for a in ages if a <= 14) / len(ages)
            platforms = []
            for m in members_sorted:
                p = get_field(m, "platform", "social")
                if p not in platforms:
                    platforms.append(p)
            t_start = _parse_ts(get_field(members_sorted[0], "timestamp", ""))
            t_end = _parse_ts(get_field(members_sorted[-1], "timestamp", ""))
            span_min = (
                round((t_end - t_start).total_seconds() / 60.0, 1)
                if t_start and t_end
                else 0.0
            )
            campaigns.append(
                {
                    "campaign_id": f"camp_{len(campaigns) + 1:02d}",
                    "item_ids": [get_field(m, "id", "") for m in members_sorted],
                    "accounts": [get_field(m, "account", "") for m in members_sorted],
                    "platforms": platforms,
                    "span_minutes": span_min,
                    "avg_account_age_days": round(avg_age, 1),
                    "young_account_ratio": round(young_frac, 2),
                    "sample_caption": get_field(members_sorted[0], "caption", ""),
                    "timeline": [
                        {
                            "item_id": get_field(m, "id", ""),
                            "timestamp": get_field(m, "timestamp", ""),
                            "platform": get_field(m, "platform", ""),
                            "account": get_field(m, "account", ""),
                            "account_age_days": int(get_field(m, "account_age_days", 0)),
                        }
                        for m in members_sorted
                    ],
                }
            )
    return campaigns


def run(
    item: Any,
    feed_context: list[dict[str, Any]] | None = None,
    campaigns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check whether an item belongs to a coordinated spread burst."""
    item_id = get_field(item, "id", "")
    acct_age = int(get_field(item, "account_age_days", 365))
    if campaigns is None and feed_context:
        campaigns = detect_campaigns(feed_context)

    for camp in campaigns or []:
        if item_id in camp["item_ids"]:
            n_items = len(camp["item_ids"])
            young_bonus = 0.22 * camp["young_account_ratio"]
            size_bonus = min(0.25, 0.05 * n_items)
            score = float(min(0.97, 0.52 + young_bonus + size_bonus))
            plat_str = " -> ".join(camp["platforms"])
            return make_tool_output(
                tool="spread_coordination",
                result="coordinated",
                score=score,
                evidence=(
                    f"Coordinated burst ({camp['campaign_id']}): {n_items} accounts "
                    f"(avg age {camp['avg_account_age_days']}d) posted near-identical content "
                    f"within {camp['span_minutes']} min across [{plat_str}]."
                ),
            )

    # Single new account without a multi-account cluster is only mildly suspicious
    if acct_age <= 7:
        return make_tool_output(
            tool="spread_coordination",
            result="organic",
            score=0.28,
            evidence=f"Account is new ({acct_age} days old), but no coordinated multi-account cluster detected.",
        )

    return make_tool_output(
        tool="spread_coordination",
        result="organic",
        score=0.10,
        evidence=f"No coordinated burst detected (account age {acct_age} days).",
    )
