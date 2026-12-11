"""Tool 4: Video deepfake detection (frame sampling, face-ROI scoring, temporal consistency)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.base import get_field, make_tool_output, resolve_media_path

try:
    import cv2 as _cv2  # type: ignore
except Exception:
    _cv2 = None


def extract_video_frames(path: Path, max_frames: int = 24) -> list[Image.Image]:
    """Decode frames from AVI (MJPEG), GIF/WebP, or MP4 (via OpenCV if available)."""
    suffix = path.suffix.lower()
    if _cv2 is not None and suffix in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
        cap = _cv2.VideoCapture(str(path))
        frames: list[Image.Image] = []
        total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, total // max_frames) if total > max_frames else 1
        idx = 0
        while cap.isOpened() and len(frames) < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            idx += 1
        cap.release()
        if frames:
            return frames

    if suffix == ".avi":
        # Pure-Python JPEG frame extractor for RIFF MJPEG AVI streams
        data = path.read_bytes()
        frames = []
        for match in re.finditer(b"\xff\xd8.*?\xff\xd9", data, flags=re.DOTALL):
            try:
                img = Image.open(io.BytesIO(match.group(0))).convert("RGB")
                frames.append(img)
            except Exception:
                continue
        if len(frames) > max_frames:
            indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            frames = [frames[i] for i in indices]
        return frames

    if suffix in {".gif", ".webp"}:
        frames = []
        with Image.open(path) as img:
            n = getattr(img, "n_frames", 1)
            step = max(1, n // max_frames)
            for i in range(0, n, step):
                img.seek(i)
                frames.append(img.convert("RGB").copy())
        return frames[:max_frames]

    return []


def _locate_face_box(arr: np.ndarray) -> tuple[int, int, int, int]:
    """Detect skin-tone/face candidate bounding box with center-upper fallback."""
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    skin = (r > 135) & (g > 90) & (b > 70) & (r > g) & (g > b) & ((r - g) > 12)
    ys, xs = np.where(skin)
    if len(xs) >= 150:
        x0, x1 = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
        y0, y1 = int(np.percentile(ys, 5)), int(np.percentile(ys, 95))
        pad_x, pad_y = max(8, (x1 - x0) // 6), max(8, (y1 - y0) // 6)
        return (
            max(0, x0 - pad_x),
            max(0, y0 - pad_y),
            min(w, x1 + pad_x),
            min(h, y1 + pad_y),
        )
    return (w // 4, h // 6, (3 * w) // 4, (2 * h) // 3)


def _frame_face_anomaly(arr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Measure checkerboard high-frequency energy and splice edge halo inside the face ROI."""
    x0, y0, x1, y1 = box
    roi = arr[y0:y1, x0:x1]
    if roi.size == 0 or min(roi.shape[0], roi.shape[1]) < 16:
        return 0.0
    gray = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
    fft = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean())))
    fh, fw = fft.shape
    corner = float(np.mean([fft[:3, :3].max(), fft[:3, -3:].max(), fft[-3:, :3].max(), fft[-3:, -3:].max()]))
    med = float(np.median(fft)) + 1e-5
    checker = corner / med

    # Compare inner face vs outer frame background noise
    outer = arr[: max(16, y0), :, :]
    if outer.size > 0:
        og = 0.299 * outer[:, :, 0] + 0.587 * outer[:, :, 1] + 0.114 * outer[:, :, 2]
        roi_hf = float(np.abs(np.diff(gray, axis=1)).mean())
        out_hf = float(np.abs(np.diff(og, axis=1)).mean()) + 1e-5
        hf_ratio = roi_hf / out_hf
    else:
        hf_ratio = 1.0

    score = 0.0
    if checker > 24.0:
        score += 0.55
    elif checker > 15.0:
        score += 0.25
    if hf_ratio > 2.2:
        score += 0.40
    elif hf_ratio > 1.6:
        score += 0.20
    return float(min(1.0, score))


def _contiguous_ranges(indices: list[int]) -> str:
    if not indices:
        return ""
    ranges: list[str] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = idx
    ranges.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ", ".join(ranges)


def run(item: Any, base_dir: Path | None = None) -> dict[str, Any]:
    """Sample frames from a video clip, score face regions, and aggregate over time."""
    media_type = get_field(item, "type", "text")
    raw_path = get_field(item, "path", "")
    if media_type != "video" or not raw_path:
        return make_tool_output(
            tool="video_deepfake",
            result="inconclusive",
            score=0.45,
            evidence=f"Video deepfake detector skipped for '{media_type}' item.",
        )

    path = resolve_media_path(raw_path, base_dir=base_dir)
    if path is None:
        return make_tool_output(
            tool="video_deepfake",
            result="inconclusive",
            score=0.50,
            evidence=f"Video file not found at '{raw_path}'.",
        )

    frames = extract_video_frames(path, max_frames=24)
    if len(frames) < 3:
        return make_tool_output(
            tool="video_deepfake",
            result="inconclusive",
            score=0.50,
            evidence=f"Could not decode sufficient frames from '{path.name}' ({len(frames)} decoded).",
        )

    per_frame_scores: list[float] = []
    face_means: list[np.ndarray] = []
    for img in frames:
        arr = np.asarray(img, dtype=np.float32)
        box = _locate_face_box(arr)
        per_frame_scores.append(_frame_face_anomaly(arr, box))
        x0, y0, x1, y1 = box
        face_means.append(arr[y0:y1, x0:x1].mean(axis=(0, 1)))

    # Temporal color/luminance flicker inside face box
    flickers = [float(np.linalg.norm(face_means[i] - face_means[i - 1])) for i in range(1, len(face_means))]
    high_flicker_frames = [i for i, fl in enumerate(flickers, start=1) if fl > 14.0]
    suspicious_frames = [
        i for i, sc in enumerate(per_frame_scores) if sc >= 0.50 or i in high_flicker_frames
    ]

    if suspicious_frames:
        frac = len(suspicious_frames) / len(frames)
        peak = max(per_frame_scores)
        agg_score = float(min(0.95, 0.55 * peak + 0.45 * min(1.0, frac * 1.8)))
        frame_str = _contiguous_ranges(suspicious_frames)
        if agg_score >= 0.60:
            return make_tool_output(
                tool="video_deepfake",
                result="ai_generated",
                score=agg_score,
                evidence=(
                    f"Sampled {len(frames)} frames; face-region synthetic artefacts and temporal "
                    f"flicker detected in frames {frame_str}."
                ),
            )

    mean_score = float(np.mean(per_frame_scores)) if per_frame_scores else 0.15
    clean_score = float(max(0.10, min(0.36, 0.16 + 0.3 * mean_score)))
    return make_tool_output(
        tool="video_deepfake",
        result="real",
        score=clean_score,
        evidence=f"Sampled {len(frames)} frames; face-region texture and temporal continuity remain consistent.",
    )
