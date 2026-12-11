"""Tool 5: Voice-spoof detector using waveform, pitch-jitter, and spectral forensics."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Any

import numpy as np

from tools.base import get_field, make_tool_output, resolve_media_path

_HF_AUDIO_PIPE: Any = None
_HF_AUDIO_TRIED = False


def _optional_hf_audio_score(path: Path) -> float | None:
    global _HF_AUDIO_PIPE, _HF_AUDIO_TRIED
    if os.environ.get("ENABLE_HF_MODELS", "0") != "1":
        return None
    if not _HF_AUDIO_TRIED:
        _HF_AUDIO_TRIED = True
        try:
            from transformers import pipeline

            model_id = os.environ.get("HF_AUDIO_SPOOF_MODEL", "motheecreator/Deepfake-audio-detection")
            _HF_AUDIO_PIPE = pipeline("audio-classification", model=model_id)
        except Exception:
            _HF_AUDIO_PIPE = None
    if _HF_AUDIO_PIPE is None:
        return None
    try:
        preds = _HF_AUDIO_PIPE(str(path))
        for p in preds:
            lbl = str(p.get("label", "")).lower()
            if any(k in lbl for k in ("fake", "spoof", "synthetic", "ai")):
                return float(p["score"])
            if "real" in lbl or "bonafide" in lbl:
                return 1.0 - float(p["score"])
    except Exception:
        return None
    return None


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, sr


def analyze_audio_signals(samples: np.ndarray, sr: int) -> dict[str, float]:
    """Extract pitch jitter, digital silence gaps, and high-frequency vocoder ratio."""
    if len(samples) < sr // 4:
        return {"zero_gap_ratio": 0.0, "hf_ratio": 0.0, "pitch_cv": 0.1, "duration_sec": 0.0}

    frame_len = max(160, int(0.030 * sr))
    hop = max(80, int(0.015 * sr))
    frames = [
        samples[i : i + frame_len]
        for i in range(0, len(samples) - frame_len + 1, hop)
    ]

    # 1. Exact digital zero-sample silence ratio (TTS concatenation artefact)
    zero_frames = sum(1 for f in frames if float(np.max(np.abs(f))) < 1e-4)
    zero_gap_ratio = zero_frames / max(1, len(frames))

    # 2. High-frequency (>5.2 kHz) vocoder energy ratio
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    total_energy = float(spectrum.sum()) + 1e-9
    hf_energy = float(spectrum[freqs >= 5200.0].sum())
    hf_ratio = hf_energy / total_energy

    # 3. Voiced F0 pitch jitter via autocorrelation (80 Hz - 320 Hz)
    min_lag = max(1, int(sr / 320.0))
    max_lag = max(min_lag + 2, int(sr / 80.0))
    f0_estimates: list[float] = []
    for f in frames:
        rms = float(np.sqrt(np.mean(f ** 2)))
        if rms < 0.03:
            continue
        f_zm = f - np.mean(f)
        ac = np.correlate(f_zm, f_zm, mode="full")[len(f_zm) - 1 :]
        if len(ac) <= max_lag or ac[0] <= 1e-9:
            continue
        seg = ac[min_lag:max_lag]
        best_rel = int(np.argmax(seg))
        if seg[best_rel] > 0.35 * ac[0]:
            f0_estimates.append(sr / float(min_lag + best_rel))

    if len(f0_estimates) >= 4:
        f0_arr = np.asarray(f0_estimates, dtype=np.float32)
        pitch_cv = float(np.std(f0_arr) / (np.mean(f0_arr) + 1e-6))
    else:
        pitch_cv = 0.05

    return {
        "zero_gap_ratio": float(zero_gap_ratio),
        "hf_ratio": float(hf_ratio),
        "pitch_cv": float(pitch_cv),
        "duration_sec": float(len(samples) / sr),
    }


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Detect synthetic or cloned speech in an audio item."""
    media_type = get_field(item, "type", "text")
    raw_path = get_field(item, "path", "")
    if media_type != "audio" or not raw_path:
        return make_tool_output(
            tool="voice_spoof",
            result="inconclusive",
            score=0.45,
            evidence=f"Voice-spoof detector skipped for '{media_type}' item.",
        )

    path = resolve_media_path(raw_path, base_dir=base_dir)
    if path is None or path.suffix.lower() != ".wav":
        return make_tool_output(
            tool="voice_spoof",
            result="inconclusive",
            score=0.50,
            evidence=f"Readable WAV audio not found at '{raw_path}'.",
        )

    samples, sr = _read_wav_mono(path)
    sig = analyze_audio_signals(samples, sr)
    hf_score = _optional_hf_audio_score(path)

    score = 0.14
    reasons: list[str] = []

    if sig["zero_gap_ratio"] >= 0.04:
        score += 0.32
        reasons.append(f"Abrupt digital zero-energy silence gaps ({sig['zero_gap_ratio']:.1%} of frames)")

    if sig["hf_ratio"] >= 0.05:
        score += 0.34
        reasons.append(f"High-frequency (>5.2 kHz) vocoder harmonic spike ({sig['hf_ratio']:.1%} energy)")

    if sig["pitch_cv"] <= 0.025:
        score += 0.28
        reasons.append(f"Unnaturally rigid pitch contour (F0 CV={sig['pitch_cv']:.3f})")
    elif sig["pitch_cv"] >= 0.045:
        reasons.append(f"Natural prosodic pitch variation (F0 CV={sig['pitch_cv']:.3f})")

    if hf_score is not None:
        score = 0.5 * score + 0.5 * hf_score
        reasons.append(f"HF audio spoof model score {hf_score:.2f}")

    score = float(max(0.06, min(0.95, score)))
    if score >= 0.62:
        result = "ai_generated"
    elif score <= 0.38:
        result = "real"
    else:
        result = "inconclusive"

    return make_tool_output(
        tool="voice_spoof",
        result=result,
        score=score,
        evidence="; ".join(reasons) + f" ({sig['duration_sec']:.1f}s @ {sr}Hz).",
    )
