"""Tool 3: AI-image detector ensemble (ELA + FFT spectral forensics + smoothness/splice + optional HF model)."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.base import get_field, make_tool_output, resolve_media_path

_HF_PIPELINE: Any = None
_HF_LOAD_ATTEMPTED = False


def _optional_hf_score(img: Image.Image) -> float | None:
    """Optionally run a HuggingFace image classifier if ENABLE_HF_MODELS=1."""
    global _HF_PIPELINE, _HF_LOAD_ATTEMPTED
    if os.environ.get("ENABLE_HF_MODELS", "0") != "1":
        return None
    if not _HF_LOAD_ATTEMPTED:
        _HF_LOAD_ATTEMPTED = True
        try:
            from transformers import pipeline

            model_id = os.environ.get("HF_IMAGE_DETECTOR_MODEL", "umm-maybe/AI-image-detector")
            _HF_PIPELINE = pipeline("image-classification", model=model_id)
        except Exception:
            _HF_PIPELINE = None
    if _HF_PIPELINE is None:
        return None
    try:
        preds = _HF_PIPELINE(img)
        for p in preds:
            lbl = str(p.get("label", "")).lower()
            if any(k in lbl for k in ("artificial", "fake", "ai", "generated")):
                return float(p["score"])
            if "real" in lbl or "human" in lbl:
                return 1.0 - float(p["score"])
    except Exception:
        return None
    return None


def analyze_image_signals(img: Image.Image) -> dict[str, float]:
    """Compute interpretable physical & frequency forensic signals on an RGB image."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 1. Error Level Analysis (ELA) spatial splice anomaly
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    recomp = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    ela_map = np.abs(arr - recomp).mean(axis=2)
    ela_mean = float(ela_map.mean())
    # Compare center ROI vs border ELA (splices leave mismatched compression error)
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    center_ela = float(ela_map[y0:y1, x0:x1].mean())
    border_mask = np.ones_like(ela_map, dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border_ela = float(ela_map[border_mask].mean()) if border_mask.any() else ela_mean
    ela_ratio = abs(center_ela - border_ela) / (border_ela + 1.2)

    # 2. 2D FFT high-frequency checkerboard & radial ring peaks
    centered = gray - gray.mean()
    fft = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    fh, fw = fft.shape
    cy, cx = fh // 2, fw // 2
    yy, xx = np.mgrid[0:fh, 0:fw]
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mid_band = fft[(rad > min(fh, fw) * 0.18) & (rad < min(fh, fw) * 0.45)]
    median_mid = float(np.median(mid_band)) + 1e-5
    # Checkerboard corners at (0,0), (fh-1, fw-1) after fftshift correspond to Nyquist (pi, pi)
    corner_energy = float(
        np.mean(
            [
                fft[:4, :4].max(),
                fft[:4, -4:].max(),
                fft[-4:, :4].max(),
                fft[-4:, -4:].max(),
            ]
        )
    )
    checker_ratio = corner_energy / median_mid

    # 3. JPEG 8x8 block boundary artifact (distinguishes compressed real photos!)
    if w >= 32 and h >= 32:
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        b_x = dx[:, 7::8].mean() if dx.shape[1] > 8 else 0.0
        nb_x = np.delete(dx, slice(7, None, 8), axis=1).mean() + 1e-5
        b_y = dy[7::8, :].mean() if dy.shape[0] > 8 else 0.0
        nb_y = np.delete(dy, slice(7, None, 8), axis=0).mean() + 1e-5
        jpeg_blockiness = float(0.5 * (b_x / nb_x + b_y / nb_y))
    else:
        jpeg_blockiness = 1.0

    # 4. Laplacian micro-noise & cross-channel residual correlation (detects Generator B smoothing + correlated noise)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_mad = float(np.median(np.abs(lap - np.median(lap))))

    # High-pass residual correlation across R and G channels
    r_hp = arr[1:-1, 1:-1, 0] - 0.25 * (arr[:-2, 1:-1, 0] + arr[2:, 1:-1, 0] + arr[1:-1, :-2, 0] + arr[1:-1, 2:, 0])
    g_hp = arr[1:-1, 1:-1, 1] - 0.25 * (arr[:-2, 1:-1, 1] + arr[2:, 1:-1, 1] + arr[1:-1, :-2, 1] + arr[1:-1, 2:, 1])
    r_flat = r_hp.ravel()
    g_flat = g_hp.ravel()
    denom = (np.std(r_flat) * np.std(g_flat)) + 1e-5
    rg_corr = float(np.mean((r_flat - r_flat.mean()) * (g_flat - g_flat.mean())) / denom)

    # Radial mid-band peakiness (spots unseen radial rings without checkerboard)
    rad_profile_bins = [
        float(fft[(rad >= r0) & (rad < r0 + 4)].mean())
        for r0 in range(int(min(fh, fw) * 0.08), int(min(fh, fw) * 0.40), 4)
        if np.any((rad >= r0) & (rad < r0 + 4))
    ]
    radial_spike = (
        float(max(rad_profile_bins) / (np.median(rad_profile_bins) + 1e-5))
        if len(rad_profile_bins) >= 4
        else 1.0
    )

    return {
        "width": float(w),
        "height": float(h),
        "ela_mean": ela_mean,
        "ela_ratio": ela_ratio,
        "checker_ratio": checker_ratio,
        "jpeg_blockiness": jpeg_blockiness,
        "lap_mad": lap_mad,
        "rg_corr": rg_corr,
        "radial_spike": radial_spike,
    }


def score_from_signals(sig: dict[str, float]) -> tuple[float, list[str]]:
    """Combine forensic image signals into a calibrated probability-like score and reasons."""
    reasons: list[str] = []
    # Low-resolution thumbnails should abstain
    if min(sig["width"], sig["height"]) < 200:
        return 0.50, ["Low resolution (<200px) reduces forensic reliability"]

    score = 0.14

    # Checkerboard Nyquist peak (GAN / transposed-conv signature)
    if sig["checker_ratio"] > 22.0:
        score += 0.42
        reasons.append(f"High-frequency checkerboard FFT peak ({sig['checker_ratio']:.1f}x median)")
    elif sig["checker_ratio"] > 12.0:
        score += 0.22
        reasons.append(f"Elevated Nyquist frequency periodicity ({sig['checker_ratio']:.1f}x)")

    # Localized ELA splice anomaly
    if sig["ela_ratio"] > 0.35:
        score += 0.28
        reasons.append(f"Localized ELA compression mismatch ({sig['ela_ratio']:.2f})")

    # Unseen-generator / diffusion cues: radial spectral ring on unblurred image
    if 7.0 <= sig["radial_spike"] <= 14.0 and sig["lap_mad"] >= 1.8 and sig["jpeg_blockiness"] < 2.2:
        score += 0.34
        reasons.append(f"Radial frequency anomaly ({sig['radial_spike']:.2f}x) in mid-band spectrum")

    # Cross-channel noise correlation is a strong synthetic signature when it
    # co-occurs with a mid-band radial anomaly: natural sensor noise is
    # channel-independent, while diffusion/GAN generators imprint correlated
    # residuals across RGB channels.  The blockiness guard is intentionally
    # relaxed here because unseen generators often export near-lossless PNGs
    # or lightly recompressed JPEGs that slip the stricter heuristic below.
    if sig["rg_corr"] > 0.80 and 7.0 <= sig["radial_spike"] <= 16.0 and sig["lap_mad"] >= 2.0:
        score += 0.22
        reasons.append(
            f"Correlated RGB noise residual ({sig['rg_corr']:.2f}) "
            f"with radial spectral anomaly ({sig['radial_spike']:.2f}x)"
        )

    if sig["rg_corr"] > 0.78 and sig["jpeg_blockiness"] < 1.28:
        score += 0.24
        reasons.append(f"Correlated RGB noise residual ({sig['rg_corr']:.2f}) without sensor independence")

    # Hard-negative protection: heavy JPEG compression (blockiness > 2.2) or natural optical blur
    if sig["jpeg_blockiness"] > 2.2 and sig["checker_ratio"] < 15.0 and sig["ela_ratio"] < 0.25:
        score -= 0.14
        reasons.append("Strong 8x8 DCT blockiness consistent with heavy JPEG social recompression")

    if sig["lap_mad"] < 1.4 and sig["rg_corr"] < 0.65 and sig["checker_ratio"] < 12.0:
        # Blurry real photo has low Laplacian MAD AND low cross-channel synthetic correlation
        score = min(score, 0.32)
        reasons.append("Uniform optical blur without synthetic spectral artefacts")

    if not reasons:
        reasons.append("Natural sensor noise distribution and consistent ELA residuals")

    return float(max(0.05, min(0.96, score))), reasons


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Run the ensemble AI-image detector on an image item."""
    media_type = get_field(item, "type", "text")
    raw_path = get_field(item, "path", "")
    if media_type != "image" or not raw_path:
        return make_tool_output(
            tool="image_classifier",
            result="inconclusive",
            score=0.45,
            evidence=f"AI-image classifier only inspects image items (received '{media_type}').",
        )

    path = resolve_media_path(raw_path, base_dir=base_dir)
    if path is None:
        return make_tool_output(
            tool="image_classifier",
            result="inconclusive",
            score=0.50,
            evidence=f"Image file missing at '{raw_path}'.",
        )

    with Image.open(path) as img:
        sig = analyze_image_signals(img)
        heuristic_score, reasons = score_from_signals(sig)
        hf_score = _optional_hf_score(img.convert("RGB"))

    if hf_score is not None:
        final_score = 0.55 * hf_score + 0.45 * heuristic_score
        reasons.append(f"HF classifier ensemble score {hf_score:.2f}")
    else:
        final_score = heuristic_score

    if final_score >= 0.62:
        result = "ai_generated"
    elif final_score <= 0.38:
        result = "real"
    else:
        result = "inconclusive"

    return make_tool_output(
        tool="image_classifier",
        result=result,
        score=final_score,
        evidence="; ".join(reasons) + ".",
    )
