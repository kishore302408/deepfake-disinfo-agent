"""Tool 6: Speech-to-text transcription and multilingual fact-check claim retrieval."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tools.base import PROJECT_ROOT, get_field, make_tool_output, resolve_media_path

_WHISPER_PIPE: Any = None
_WHISPER_TRIED = False


def _optional_whisper_transcribe(path: Path) -> str | None:
    global _WHISPER_PIPE, _WHISPER_TRIED
    if os.environ.get("ENABLE_HF_MODELS", "0") != "1":
        return None
    if not _WHISPER_TRIED:
        _WHISPER_TRIED = True
        try:
            from transformers import pipeline

            model_id = os.environ.get("HF_ASR_MODEL", "openai/whisper-tiny")
            _WHISPER_PIPE = pipeline("automatic-speech-recognition", model=model_id)
        except Exception:
            _WHISPER_PIPE = None
    if _WHISPER_PIPE is None:
        return None
    try:
        out = _WHISPER_PIPE(str(path))
        return str(out.get("text", "")).strip() or None
    except Exception:
        return None


@lru_cache(maxsize=4)
def _load_transcripts(transcripts_path_str: str) -> dict[str, str]:
    p = Path(transcripts_path_str)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _load_fact_check_index(
    fc_path_str: str,
) -> tuple[list[dict[str, Any]], TfidfVectorizer, Any, TfidfVectorizer, Any]:
    p = Path(fc_path_str)
    if not p.exists():
        entries: list[dict[str, Any]] = []
    else:
        entries = json.loads(p.read_text(encoding="utf-8"))
    texts = [e.get("claim", "") for e in entries] or [""]
    # Hybrid char_wb + word TF-IDF handles English, Hindi Devanagari, and Tamil cleanly offline
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
    char_mat = char_vec.fit_transform(texts)
    word_vec = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), lowercase=True, stop_words="english")
    word_mat = word_vec.fit_transform(texts)
    return entries, char_vec, char_mat, word_vec, word_mat


def get_transcript(item: Any, base_dir: Path | None = None) -> str:
    """Return spoken transcript for audio/video items (Whisper if enabled, else cached ASR)."""
    media_type = get_field(item, "type", "text")
    if media_type not in {"audio", "video"}:
        return ""
    item_id = get_field(item, "id", "")
    raw_path = get_field(item, "path", "")

    resolved = resolve_media_path(raw_path, base_dir=base_dir)
    if resolved is not None and resolved.suffix.lower() in {".wav", ".mp3", ".flac"}:
        whisper_txt = _optional_whisper_transcribe(resolved)
        if whisper_txt:
            return whisper_txt

    t_path = (base_dir or PROJECT_ROOT) / "feed" / "transcripts.json"
    if not t_path.exists():
        t_path = PROJECT_ROOT / "feed" / "transcripts.json"
    cache = _load_transcripts(str(t_path.resolve()))
    return cache.get(item_id) or cache.get(raw_path) or ""


def retrieve_claim(query_text: str, base_dir: Path | None = None) -> dict[str, Any]:
    """Retrieve closest fact-check entry for a caption/transcript claim."""
    fc_path = (base_dir or PROJECT_ROOT) / "feed" / "fact_checks.json"
    if not fc_path.exists():
        fc_path = PROJECT_ROOT / "feed" / "fact_checks.json"
    entries, char_vec, char_mat, word_vec, word_mat = _load_fact_check_index(str(fc_path.resolve()))
    if not entries or not query_text.strip():
        return {"matched": False, "similarity": 0.0, "entry": None}

    c_sims = cosine_similarity(char_vec.transform([query_text]), char_mat).ravel()
    w_sims = cosine_similarity(word_vec.transform([query_text]), word_mat).ravel()
    sims = 0.55 * c_sims + 0.45 * w_sims
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    return {
        "matched": best_sim >= 0.38,
        "similarity": round(best_sim, 4),
        "entry": entries[best_idx],
    }


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Transcribe audio/video if present and check claim against multilingual fact-check corpus."""
    caption = get_field(item, "caption", "").strip()
    transcript = get_transcript(item, base_dir=base_dir)
    # Check both transcript and caption independently and pick stronger claim match
    candidates = [t for t in (transcript, caption) if t]
    best = {"matched": False, "similarity": 0.0, "entry": None}
    used_source = "caption"
    for idx, text in enumerate(candidates):
        res = retrieve_claim(text, base_dir=base_dir)
        if res["similarity"] > best["similarity"]:
            best = res
            used_source = "transcript" if (transcript and idx == 0) else "caption"

    sim = best["similarity"]
    entry = best["entry"]
    trans_note = f" Transcript: '{transcript[:90]}'." if transcript else ""

    if best["matched"] and entry is not None:
        status = entry.get("status", "false")
        if status == "false":
            score = float(min(0.96, 0.68 + 0.35 * sim))
            return make_tool_output(
                tool="speech_claim_check",
                result="contradicted",
                score=score,
                evidence=(
                    f"Contradicts fact-check {entry['id']} ({entry['source']}, {entry['date']}; "
                    f"sim={sim:.2f} via {used_source}): {entry['explanation']}{trans_note}"
                ),
            )
        score = float(max(0.08, 0.25 - 0.18 * sim))
        return make_tool_output(
            tool="speech_claim_check",
            result="supported",
            score=score,
            evidence=(
                f"Matches verified advisory {entry['id']} ({entry['source']}; "
                f"sim={sim:.2f} via {used_source}): {entry['explanation']}{trans_note}"
            ),
        )

    return make_tool_output(
        tool="speech_claim_check",
        result="no_match",
        score=0.45,
        evidence=f"No close match in fact-check corpus (best similarity {sim:.2f}).{trans_note}",
    )
