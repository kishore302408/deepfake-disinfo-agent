"""Streamlit Reviewer Dashboard for the Proactive Deepfake & Disinformation Agent."""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_agent import detect_llm_provider  # noqa: E402
from agent.pipeline import AgentPipeline  # noqa: E402
from agent.schemas import ReviewerFeedback  # noqa: E402
from agent.storage import AgentStorage  # noqa: E402
from agent.watcher import FeedSimulator  # noqa: E402
from tools.base import resolve_media_path  # noqa: E402
from tools.speech_claim_check import get_transcript  # noqa: E402
from tools.spread_coordination import detect_campaigns  # noqa: E402
from tools.video_deepfake import extract_video_frames  # noqa: E402

st.set_page_config(
    page_title="Deepfake & Disinformation Triage Agent",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

VERDICT_BADGES = {
    "likely_fake": ":red[:material/gpp_bad: Likely fake]",
    "misleading_context": ":orange[:material/warning: Misleading context]",
    "uncertain": ":blue[:material/help: Uncertain (abstain)]",
    "real": ":green[:material/verified_user: Real]",
}

VERDICT_LABELS = {
    "likely_fake": "Likely fake",
    "misleading_context": "Misleading context",
    "uncertain": "Uncertain",
    "real": "Real",
}


@st.cache_resource
def get_storage() -> AgentStorage:
    return AgentStorage(PROJECT_ROOT / "agent" / "agent_state.db")


@st.cache_data(ttl=60)
def load_feed_items(feed_rel_path: str) -> list[dict[str, Any]]:
    sim = FeedSimulator(PROJECT_ROOT / feed_rel_path)
    return sim.items


@st.cache_data(ttl=300)
def build_avi_gif_bytes(video_path_str: str) -> bytes | None:
    frames = extract_video_frames(Path(video_path_str), max_frames=24)
    if not frames:
        return None
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=140,
        loop=0,
    )
    return buf.getvalue()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "feed_choice": "feed/feed.json",
        "stream_cursor": 0,
        "auto_stream": False,
        "demo_mode": False,
        "selected_item_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def step_feed(pipeline: AgentPipeline, feed_items: list[dict[str, Any]], count: int) -> int:
    cursor = int(st.session_state["stream_cursor"])
    if cursor >= len(feed_items):
        st.session_state["auto_stream"] = False
        return 0
    end = min(len(feed_items), cursor + count)
    prefer_llm = bool(st.session_state.get("use_llm_toggle", False))
    if st.session_state["demo_mode"] and st.session_state["feed_choice"] == "feed/feed.json":
        pipeline.run_feed(limit=end, use_demo_cache=True, prefer_llm=False)
    else:
        for idx in range(cursor, end):
            context = feed_items[: idx + 1]
            pipeline.process_single_item(feed_items[idx], feed_context=context, prefer_llm=prefer_llm)
    st.session_state["stream_cursor"] = end
    if end >= len(feed_items):
        st.session_state["auto_stream"] = False
    return end - cursor


def build_evidence_report_md(record: dict[str, Any], transcript: str) -> str:
    item = record["item"]
    lines = [
        f"# Forensic Evidence Report: {record['item_id']}",
        "",
        f"- **Verdict:** {record['verdict']}",
        f"- **Confidence:** {record['confidence']:.2f}",
        f"- **Review Priority:** {record['priority']:.2f}",
        f"- **Platform:** {item.get('platform', '')} | **Type:** {item.get('type', '')}",
        f"- **Account:** `{item.get('account', '')}` (age: {item.get('account_age_days', 0)} days)",
        f"- **Timestamp:** {item.get('timestamp', '')}",
        "",
        "## Post Content",
        f"> {item.get('caption', '')}",
    ]
    if transcript:
        lines.extend(["", "## Spoken Transcript", f"> {transcript}"])
    lines.extend(["", "## Plain-Language Explanation", record["explanation"], "", "## Key Evidence"])
    for ev in record.get("evidence", []):
        lines.append(f"- {ev}")
    lines.extend(["", "## Tool Trace"])
    for step in record.get("tool_trace", []):
        lines.append(
            f"{step.get('step', '-')}. **{step.get('tool')}** -> `{step.get('result')}` "
            f"(score={step.get('score', 0):.2f}): {step.get('evidence', '')}"
        )
    return "\n".join(lines)


init_session_state()
storage = get_storage()
pipeline = AgentPipeline(base_dir=PROJECT_ROOT, storage=storage)

# Ensure initial state is populated if empty on first launch so reviewer sees working demo immediately
if not storage.list_verdicts():
    pipeline.run_feed(feed_path=PROJECT_ROOT / "feed" / "feed.json", use_demo_cache=True, prefer_llm=False)
    st.session_state["stream_cursor"] = len(load_feed_items("feed/feed.json"))

# --- Sidebar: Feed Simulator & Filters ---
with st.sidebar:
    st.title(":material/shield: Agent controls")

    feed_label_map = {
        "Labelled test feed (44 items)": "feed/feed.json",
        "Fresh unseen feed (16 items)": "feed/fresh_feed.json",
    }
    selected_feed_label = st.selectbox(
        "Simulated feed source",
        options=list(feed_label_map.keys()),
        index=0 if st.session_state["feed_choice"] == "feed/feed.json" else 1,
    )
    chosen_feed = feed_label_map[selected_feed_label]
    if chosen_feed != st.session_state["feed_choice"]:
        st.session_state["feed_choice"] = chosen_feed
        storage.clear_all()
        st.session_state["stream_cursor"] = 0
        st.session_state["auto_stream"] = False
        st.session_state["selected_item_id"] = None

    feed_items = load_feed_items(st.session_state["feed_choice"])

    st.session_state["demo_mode"] = st.toggle(
        "Offline demo mode (cached fallback)",
        value=st.session_state["demo_mode"],
        help="Uses precomputed offline results on feed.json for instant zero-network resilience.",
    )

    llm_provider = detect_llm_provider()
    st.toggle(
        f"LLM tool-calling ({llm_provider or 'no API key'})",
        value=bool(llm_provider),
        disabled=llm_provider is None,
        key="use_llm_toggle",
        help="Automatically uses OpenAI/Gemini/Anthropic tool-calling when an API key is configured; falls back to rule agent otherwise.",
    )

    st.divider()
    st.subheader("Feed watcher simulator")
    cursor = min(int(st.session_state["stream_cursor"]), len(feed_items))
    st.caption(f"Streamed {cursor} / {len(feed_items)} items")
    st.progress(cursor / max(1, len(feed_items)))

    c1, c2 = st.columns(2)
    with c1:
        if st.button(":material/skip_next: Step +1", width="stretch"):
            step_feed(pipeline, feed_items, 1)
            st.rerun()
    with c2:
        if st.button(":material/fast_forward: Step +5", width="stretch"):
            step_feed(pipeline, feed_items, 5)
            st.rerun()

    c3, c4 = st.columns(2)
    with c3:
        if st.button(":material/play_arrow: Run all", width="stretch", type="primary"):
            step_feed(pipeline, feed_items, len(feed_items))
            st.rerun()
    with c4:
        if st.button(":material/restart_alt: Reset", width="stretch"):
            storage.clear_all()
            st.session_state["stream_cursor"] = 0
            st.session_state["auto_stream"] = False
            st.session_state["selected_item_id"] = None
            st.rerun()

    st.session_state["auto_stream"] = st.toggle(
        "Auto-stream (1 item / 2s)",
        value=st.session_state["auto_stream"],
        disabled=cursor >= len(feed_items),
    )

    st.divider()
    st.subheader("Queue filters")
    filter_verdicts = st.pills(
        "Verdict",
        options=["likely_fake", "misleading_context", "uncertain", "real"],
        default=["likely_fake", "misleading_context", "uncertain", "real"],
        selection_mode="multi",
        format_func=lambda v: VERDICT_LABELS[v],
    )
    filter_platforms = st.pills(
        "Platform",
        options=["social", "messaging", "video"],
        default=["social", "messaging", "video"],
        selection_mode="multi",
    )
    filter_types = st.pills(
        "Media type",
        options=["image", "audio", "video", "text"],
        default=["image", "audio", "video", "text"],
        selection_mode="multi",
    )
    min_confidence = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)


@st.fragment(run_every=2 if st.session_state["auto_stream"] else None)
def auto_stream_tick() -> None:
    if st.session_state["auto_stream"]:
        added = step_feed(pipeline, feed_items, 1)
        if added:
            st.rerun()


auto_stream_tick()

# --- Header & KPI Row ---
st.title("Proactive deepfake & disinformation triage agent")
st.caption("Autonomous multi-modal forensics, coordinated spread detection, and human-in-the-loop review queue.")

all_records = storage.list_verdicts(order_by_priority=True)
feedback_rows = storage.list_feedback()
processed_items = [r["item"] for r in all_records]
campaigns = detect_campaigns(processed_items)

flagged_count = sum(1 for r in all_records if r["verdict"] in {"likely_fake", "misleading_context"})
uncertain_count = sum(1 for r in all_records if r["verdict"] == "uncertain")
override_count = sum(1 for f in feedback_rows if f["action"] == "override")

with st.container(horizontal=True):
    st.metric("Processed items", f"{len(all_records)}", f"of {len(feed_items)} in feed", border=True)
    st.metric("Flagged alerts", f"{flagged_count}", "Fake / misleading", border=True)
    st.metric("Abstained (uncertain)", f"{uncertain_count}", "Needs human check", border=True)
    st.metric("Coordinated campaigns", f"{len(campaigns)}", "Multi-account bursts", border=True)
    st.metric("Reviewer decisions", f"{len(feedback_rows)}", f"{override_count} overrides", border=True)

# --- Main Navigation ---
if "workspace_view" not in st.session_state:
    st.session_state["workspace_view"] = "Priority queue & inspector"

active_view = st.segmented_control(
    "Workspace view",
    options=[
        "Priority queue & inspector",
        "Upload & analyze",
        "Spread timeline",
        "Evaluation & calibration",
        "Reviewer feedback log",
    ],
    key="workspace_view",
    label_visibility="collapsed",
)

# Apply filters cheaply outside cached reads
filtered_records = [
    r
    for r in all_records
    if r["verdict"] in (filter_verdicts or [])
    and r["item"].get("platform") in (filter_platforms or [])
    and r["item"].get("type") in (filter_types or [])
    and r["confidence"] >= min_confidence
]

if active_view == "Priority queue & inspector":
    if not filtered_records:
        st.info("No items match the current queue filters. Step the feed simulator or adjust filters.")
    else:
        q_col, d_col = st.columns([1.05, 1.35], gap="large")

        with q_col:
            with st.container(border=True):
                st.subheader(":material/format_list_numbered: Ranked review queue")
                queue_df = pd.DataFrame(
                    [
                        {
                            "ID": r["item_id"],
                            "Priority": round(r["priority"], 2),
                            "Verdict": VERDICT_LABELS[r["verdict"]],
                            "Conf": round(r["confidence"], 2),
                            "Type": r["item"].get("type", ""),
                            "Platform": r["item"].get("platform", ""),
                            "Caption": (r["item"].get("caption", "")[:58] + "...")
                            if len(r["item"].get("caption", "")) > 58
                            else r["item"].get("caption", ""),
                        }
                        for r in filtered_records
                    ]
                )
                st.dataframe(
                    queue_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Priority": st.column_config.ProgressColumn(
                            "Priority", min_value=0.0, max_value=1.0, format="%.2f"
                        ),
                        "Conf": st.column_config.NumberColumn("Conf", format="%.2f"),
                    },
                )

                item_ids = [r["item_id"] for r in filtered_records]
                default_idx = (
                    item_ids.index(st.session_state["selected_item_id"])
                    if st.session_state["selected_item_id"] in item_ids
                    else 0
                )
                chosen_id = st.selectbox(
                    "Inspect item",
                    options=item_ids,
                    index=default_idx,
                    format_func=lambda pid: (
                        f"{pid} — {VERDICT_LABELS[next(x['verdict'] for x in filtered_records if x['item_id'] == pid)]} "
                        f"(priority {next(x['priority'] for x in filtered_records if x['item_id'] == pid):.2f})"
                    ),
                )
                st.session_state["selected_item_id"] = chosen_id

        record = next(r for r in filtered_records if r["item_id"] == st.session_state["selected_item_id"])
        item = record["item"]
        media_type = item.get("type", "text")
        media_path = resolve_media_path(item.get("path", ""), base_dir=PROJECT_ROOT)
        transcript = get_transcript(item, base_dir=PROJECT_ROOT)

        with d_col:
            with st.container(border=True):
                st.subheader(f"Verdict card: `{record['item_id']}`")
                st.markdown(
                    f"**{VERDICT_BADGES[record['verdict']]}** &nbsp;|&nbsp; "
                    f"Confidence: **{record['confidence']:.0%}** &nbsp;|&nbsp; "
                    f"Priority: **{record['priority']:.2f}**"
                )
                st.caption(
                    f"Account `{item.get('account')}` (age {item.get('account_age_days')}d) "
                    f"on **{item.get('platform')}** · {item.get('timestamp')}"
                )
                st.markdown(f"> {item.get('caption', '')}")

                # Media rendering
                if media_type == "image" and media_path is not None:
                    st.image(str(media_path), caption=f"Submitted image ({media_path.name})", width="stretch")
                elif media_type == "audio" and media_path is not None:
                    st.audio(str(media_path))
                    if transcript:
                        st.info(f"**Transcript (ASR):** {transcript}", icon=":material/subtitles:")
                elif media_type == "video" and media_path is not None:
                    if media_path.suffix.lower() in {".mp4", ".webm", ".ogg"}:
                        st.video(str(media_path))
                    else:
                        gif_bytes = build_avi_gif_bytes(str(media_path))
                        if gif_bytes:
                            st.image(gif_bytes, caption=f"Animated clip preview ({media_path.name})", width="stretch")
                        frames = extract_video_frames(media_path, max_frames=24)
                        if frames:
                            f_idx = st.slider(
                                "Frame scrubber (inspect deepfake splice frames)",
                                0,
                                len(frames) - 1,
                                min(12, len(frames) - 1),
                                key=f"frame_scrub_{record['item_id']}",
                            )
                            st.image(frames[f_idx], caption=f"Frame {f_idx} of {len(frames) - 1}", width=340)
                    if transcript:
                        st.info(f"**Video transcript (ASR):** {transcript}", icon=":material/subtitles:")

                st.markdown("#### Plain-language explanation")
                st.write(record["explanation"])

                st.markdown("#### Key evidence")
                for ev in record.get("evidence", []):
                    st.markdown(f"- {ev}")

                with st.expander(":material/troubleshoot: Show your work (tool trace)", expanded=False):
                    trace_df = pd.DataFrame(record.get("tool_trace", []))
                    if not trace_df.empty:
                        st.dataframe(
                            trace_df[["step", "tool", "result", "score", "evidence"]],
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "score": st.column_config.ProgressColumn(
                                    "Signal", min_value=0.0, max_value=1.0, format="%.2f"
                                )
                            },
                        )

                st.divider()
                st.markdown("#### Reviewer action (human-in-the-loop)")
                b1, b2 = st.columns([1, 2])
                with b1:
                    if st.button(":material/check_circle: Accept verdict", width="stretch", key=f"acc_{record['item_id']}"):
                        storage.log_feedback(
                            ReviewerFeedback(
                                item_id=record["item_id"],
                                agent_verdict=record["verdict"],
                                reviewer_verdict=record["verdict"],
                                action="accept",
                                notes="Accepted by human reviewer.",
                                timestamp=datetime.now(timezone.utc).isoformat(),
                            )
                        )
                        st.success("Accepted and logged.")
                with b2:
                    report_md = build_evidence_report_md(record, transcript)
                    st.download_button(
                        ":material/download: Download evidence report",
                        data=report_md,
                        file_name=f"{record['item_id']}_evidence_report.md",
                        mime="text/markdown",
                        width="stretch",
                    )

                with st.form(key=f"override_form_{record['item_id']}"):
                    oc1, oc2 = st.columns([1, 2])
                    with oc1:
                        new_v = st.selectbox(
                            "Override verdict to",
                            options=["likely_fake", "misleading_context", "uncertain", "real"],
                            index=["likely_fake", "misleading_context", "uncertain", "real"].index(record["verdict"]),
                            format_func=lambda v: VERDICT_LABELS[v],
                        )
                    with oc2:
                        notes = st.text_input("Reviewer rationale", placeholder="Why are you overriding this verdict?")
                    if st.form_submit_button(":material/edit_note: Log override"):
                        storage.log_feedback(
                            ReviewerFeedback(
                                item_id=record["item_id"],
                                agent_verdict=record["verdict"],
                                reviewer_verdict=new_v,
                                action="override",
                                notes=notes or "Manual reviewer override.",
                                timestamp=datetime.now(timezone.utc).isoformat(),
                            )
                        )
                        st.warning(f"Override logged: {record['verdict']} -> {new_v}")

elif active_view == "Upload & analyze":
    st.subheader(":material/cloud_upload: Upload custom image, video, audio, or text post")
    st.caption(
        "Submit your own file to run all relevant forensic tools, inspect its verdict card, and add it to the ranked queue."
    )

    with st.container(border=True):
        with st.form("custom_upload_form", clear_on_submit=False):
            uploaded_file = st.file_uploader(
                "Upload media file (optional for text-only posts)",
                type=["jpg", "jpeg", "png", "webp", "wav", "avi", "gif", "mp4", "mov", "webm"],
                help="Images (.jpg/.png/.webp), audio (.wav), and video (.avi/.gif/.webp; .mp4/.mov/.webm if OpenCV is installed) are analyzed automatically.",
            )
            caption_input = st.text_area(
                "Post caption or claim text",
                placeholder="Enter the social caption or claim accompanying this post...",
            )
            c_u1, c_u2, c_u3 = st.columns(3)
            with c_u1:
                platform_input = st.selectbox("Platform", options=["social", "messaging", "video"])
            with c_u2:
                account_input = st.text_input("Account handle", value="custom_uploader")
            with c_u3:
                age_input = st.number_input("Account age (days)", min_value=0, max_value=5000, value=14)

            submitted = st.form_submit_button(":material/biotech: Analyze with agent", type="primary")

        if submitted:
            if uploaded_file is None and not caption_input.strip():
                st.warning("Please upload a media file or enter a caption/claim to analyze.")
            else:
                uploads_dir = PROJECT_ROOT / "feed" / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                custom_id = f"custom_{stamp}"
                rel_path = ""
                media_type = "text"

                if uploaded_file is not None:
                    safe_name = f"{custom_id}_{Path(uploaded_file.name).name}"
                    dest = uploads_dir / safe_name
                    dest.write_bytes(uploaded_file.getvalue())
                    rel_path = f"feed/uploads/{safe_name}"
                    ext = dest.suffix.lower()
                    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
                        media_type = "image"
                    elif ext == ".wav":
                        media_type = "audio"
                    elif ext in {".avi", ".gif", ".mp4", ".mov", ".webm"}:
                        media_type = "video"

                custom_item = {
                    "id": custom_id,
                    "type": media_type,
                    "path": rel_path,
                    "caption": caption_input.strip() or f"Uploaded {media_type} media ({Path(rel_path).name if rel_path else 'post'})",
                    "account": account_input.strip() or "custom_uploader",
                    "account_age_days": int(age_input),
                    "platform": platform_input,
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                prefer_llm = bool(st.session_state.get("use_llm_toggle", False))
                with st.spinner("Running forensic tools and reasoning agent..."):
                    verdict = pipeline.process_single_item(
                        custom_item,
                        feed_context=processed_items + [custom_item],
                        prefer_llm=prefer_llm,
                    )
                st.session_state["selected_item_id"] = custom_id
                st.success(
                    f"Analyzed `{custom_id}` -> **{VERDICT_LABELS[verdict.verdict]}** "
                    f"(confidence {verdict.confidence:.0%}, priority {verdict.priority:.2f})."
                )
                st.write(verdict.explanation)
                with st.expander(":material/troubleshoot: Show your work (tool trace)", expanded=True):
                    st.dataframe(
                        pd.DataFrame(verdict.tool_trace)[["step", "tool", "result", "score", "evidence"]],
                        hide_index=True,
                        width="stretch",
                    )

elif active_view == "Spread timeline":
    st.subheader(":material/hub: Cross-platform spread & coordinated campaigns")
    if not campaigns:
        st.info("No coordinated multi-account campaign detected in the currently processed items yet.")
    else:
        for camp in campaigns:
            with st.container(border=True):
                st.markdown(
                    f"**Campaign `{camp['campaign_id']}`** · {len(camp['item_ids'])} posts across "
                    f"**{' → '.join(camp['platforms'])}** in **{camp['span_minutes']} min** "
                    f"(avg account age: **{camp['avg_account_age_days']} days**)"
                )
                st.caption(f"Sample narrative: \"{camp['sample_caption']}\"")
                tl_df = pd.DataFrame(camp["timeline"])
                tl_df["ts"] = pd.to_datetime(tl_df["timestamp"])
                chart = (
                    alt.Chart(tl_df)
                    .mark_circle(size=180)
                    .encode(
                        x=alt.X("ts:T", title="Posting time"),
                        y=alt.Y("platform:N", title="Platform", sort=["social", "messaging", "video"]),
                        color=alt.Color("platform:N", legend=None),
                        tooltip=["item_id", "account", "account_age_days", "platform", "timestamp"],
                    )
                    .properties(height=180)
                )
                st.altair_chart(chart, width="stretch")
                st.dataframe(
                    tl_df[["item_id", "timestamp", "platform", "account", "account_age_days"]],
                    hide_index=True,
                    width="stretch",
                )

elif active_view == "Evaluation & calibration":
    st.subheader(":material/analytics: Evaluation harness, calibration & unseen fakes")
    reports_dir = PROJECT_ROOT / "eval" / "reports"
    eval_json = reports_dir / "eval_summary.json"
    cal_json = reports_dir / "calibration_summary.json"
    unseen_json = reports_dir / "unseen_summary.json"

    if st.button(":material/refresh: Run evaluation & calibration suite", type="primary"):
        with st.spinner("Running evaluation, calibration, and unseen-generator tests..."):
            from eval.calibrate import run_calibration
            from eval.evaluate import run_evaluation
            from eval.unseen_test import run_unseen_evaluation

            run_evaluation()
            run_calibration()
            run_unseen_evaluation()
        st.success("Evaluation reports regenerated.")

    if eval_json.exists():
        ev_data = json.loads(eval_json.read_text(encoding="utf-8"))
        with st.container(horizontal=True):
            st.metric("Exact 4-class accuracy", f"{ev_data['exact_accuracy']:.1%}", border=True)
            st.metric("Harmful detection F1", f"{ev_data['harmful_f1']:.3f}", border=True)
            st.metric("False-alarm rate (real)", f"{ev_data['false_alarm_rate']:.1%}", border=True)
            st.metric("Abstain rate", f"{ev_data['abstain_rate']:.1%}", border=True)

        cm_df = pd.DataFrame(ev_data["confusion_matrix"])
        st.markdown("**Confusion matrix (rows = ground truth, columns = predicted)**")
        st.dataframe(cm_df, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        if unseen_json.exists():
            unseen_data = json.loads(unseen_json.read_text(encoding="utf-8"))
            st.markdown("**Seen vs unseen generator generalization**")
            st.dataframe(pd.DataFrame(unseen_data["comparison_rows"]), hide_index=True, width="stretch")
    with col_b:
        cal_chart = reports_dir / "reliability_curve.png"
        if cal_chart.exists():
            st.markdown("**Confidence calibration reliability curve**")
            st.image(str(cal_chart), width="stretch")

elif active_view == "Reviewer feedback log":
    st.subheader(":material/fact_check: Human reviewer feedback log")
    if not feedback_rows:
        st.info("No reviewer decisions logged yet. Inspect an item and click Accept or Log override.")
    else:
        st.dataframe(pd.DataFrame(feedback_rows), hide_index=True, width="stretch")
