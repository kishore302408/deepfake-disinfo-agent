"""Agentic LLM tool-calling orchestrator with deterministic rule-based fallback."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from agent.reasoning import compute_priority, infer_harm_topic, synthesize_verdict
from agent.schemas import FinalVerdict
from agent.storage import AgentStorage
from agent.triage import TOOL_DESCRIPTIONS, run_tool_safe, select_tools_for_item
from tools.base import get_field
from tools.speech_claim_check import get_transcript

logger = logging.getLogger(__name__)


def detect_llm_provider() -> str | None:
    """Return configured LLM provider name if an API key is present."""
    if os.environ.get("ENABLE_LLM_AGENT", "1") == "0":
        return None
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def _openai_tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
        for name, desc in TOOL_DESCRIPTIONS.items()
    ]


def _run_openai_loop(
    item: dict[str, Any],
    base_dir: Path | None,
    feed_context: list[dict[str, Any]] | None,
    campaigns: list[dict[str, Any]] | None,
    storage: AgentStorage | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    from openai import OpenAI

    client = OpenAI()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    system_prompt = (
        "You are an autonomous deepfake and disinformation forensic agent. "
        "Inspect the feed item, call relevant forensic tools via tool calls, "
        "and when ready output ONLY valid JSON with keys: "
        '{"verdict": "likely_fake|real|uncertain|misleading_context", '
        '"confidence": 0.0-1.0, "evidence": ["..."], "explanation": "..."}. '
        'Say "uncertain" when evidence is weak or conflicting.'
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Analyze this feed item:\n{json.dumps(item, ensure_ascii=False)}"},
    ]
    tool_outputs: list[dict[str, Any]] = []
    seen_tools: set[str] = set()

    for _ in range(7):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=_openai_tool_specs(),
            tool_choice="auto",
            temperature=0.1,
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            raw = (msg.content or "").strip()
            try:
                parsed = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
                return tool_outputs, parsed
            except Exception:
                return tool_outputs, None

        for tc in msg.tool_calls:
            tname = tc.function.name
            if tname in seen_tools:
                out = next(o for o in tool_outputs if o["tool"] == tname or tname in o["tool"])
            else:
                out = run_tool_safe(
                    tname,
                    item,
                    base_dir=base_dir,
                    feed_context=feed_context,
                    campaigns=campaigns,
                    storage=storage,
                )
                tool_outputs.append(out)
                seen_tools.add(tname)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(out, ensure_ascii=False),
                }
            )
    return tool_outputs, None


def analyze_item(
    item: dict[str, Any],
    base_dir: Path | None = None,
    feed_context: list[dict[str, Any]] | None = None,
    campaigns: list[dict[str, Any]] | None = None,
    storage: AgentStorage | None = None,
    abstain_threshold: float = 0.62,
    prefer_llm: bool = True,
) -> FinalVerdict:
    """Run agentic LLM tool calling if configured, falling back reliably to rule-based triage & synthesis."""
    provider = detect_llm_provider() if prefer_llm else None
    transcript = get_transcript(item, base_dir=base_dir)

    if provider == "openai":
        try:
            outputs, llm_json = _run_openai_loop(item, base_dir, feed_context, campaigns, storage)
            if outputs and llm_json and llm_json.get("verdict") in {"likely_fake", "real", "uncertain", "misleading_context"}:
                verdict_val = llm_json["verdict"]
                conf_val = float(llm_json.get("confidence", 0.7))
                spr_out = next((o for o in outputs if o["tool"] == "spread_coordination"), None)
                spread_score = float(spr_out["score"]) if spr_out else 0.15
                _, harm_weight = infer_harm_topic(f"{get_field(item, 'caption', '')} {transcript}")
                priority = compute_priority(
                    verdict_val,
                    conf_val,
                    harm_weight,
                    spread_score,
                    int(get_field(item, "account_age_days", 365)),
                )
                trace = [
                    {
                        "step": i + 1,
                        "tool": o["tool"],
                        "result": o["result"],
                        "score": o["score"],
                        "evidence": o["evidence"],
                        "orchestrator": "llm:openai",
                    }
                    for i, o in enumerate(outputs)
                ]
                return FinalVerdict(
                    item_id=get_field(item, "id", "unknown"),
                    verdict=verdict_val,
                    confidence=conf_val,
                    evidence=[str(e) for e in llm_json.get("evidence", [])][:5],
                    explanation=str(llm_json.get("explanation", "LLM forensic assessment complete.")),
                    priority=priority,
                    tool_trace=trace,
                )
        except Exception as exc:
            logger.warning("LLM tool-calling loop failed (%s); falling back to deterministic agent.", exc)

    # Deterministic agentic triage + rule-based reasoning fallback (always works offline)
    planned_tools = select_tools_for_item(item)
    outputs = [
        run_tool_safe(
            tname,
            item,
            base_dir=base_dir,
            feed_context=feed_context,
            campaigns=campaigns,
            storage=storage,
        )
        for tname in planned_tools
    ]
    verdict = synthesize_verdict(
        item,
        outputs,
        abstain_threshold=abstain_threshold,
        transcript=transcript,
    )
    for step in verdict.tool_trace:
        step["orchestrator"] = "rule_agent"
    return verdict
