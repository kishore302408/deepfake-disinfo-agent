"""Deterministic synthetic dataset & media generator for sandbox evaluation.

Generates:
- feed/known_originals/* + index.json
- feed/media/* (images, WAV audio notes, MJPEG AVI videos)
- feed/transcripts.json (simulated ASR transcripts for audio/video)
- feed/feed.json + feed/labels.json (44 labelled test items incl. hard negatives & coordinated spread)
- feed/fresh_feed.json + feed/fresh_labels.json (16 unseen finale items incl. unseen generator)

All media are 100% synthetic (procedural pixels, waveforms, frames). No real personal data.
"""

from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FEED_DIR = Path(__file__).resolve().parent
MEDIA_DIR = FEED_DIR / "media"
ORIGINALS_DIR = FEED_DIR / "known_originals"


def _make_exif(
    make: str | None = None,
    model: str | None = None,
    software: str | None = None,
    dt_original: str | None = None,
) -> bytes | None:
    if not any([make, model, software, dt_original]):
        return None
    exif = Image.Exif()
    if make:
        exif[271] = make
    if model:
        exif[272] = model
    if software:
        exif[305] = software
    if dt_original:
        exif[306] = dt_original
        exif[36867] = dt_original
    return exif.tobytes()


def _save_jpeg(
    arr: np.ndarray,
    path: Path,
    quality: int = 92,
    exif_bytes: bytes | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    kwargs: dict[str, Any] = {"format": "JPEG", "quality": quality}
    if exif_bytes is not None:
        kwargs["exif"] = exif_bytes
    img.save(path, **kwargs)


def _scene_landscape(
    seed: int,
    width: int = 512,
    height: int = 384,
    palette: str = "day",
) -> np.ndarray:
    """Create a rich procedural outdoor scene with natural sensor noise."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, height)[:, None]
    x = np.linspace(0.0, 1.0, width)[None, :]

    if palette == "flood":
        sky_top = np.array([75, 95, 115])
        sky_bot = np.array([150, 170, 180])
        ground_col = np.array([92, 82, 65])
    elif palette == "rally":
        sky_top = np.array([50, 115, 200])
        sky_bot = np.array([175, 210, 240])
        ground_col = np.array([115, 105, 95])
    elif palette == "fire":
        sky_top = np.array([45, 35, 45])
        sky_bot = np.array([185, 95, 45])
        ground_col = np.array([55, 45, 40])
    elif palette == "bridge":
        sky_top = np.array([65, 130, 210])
        sky_bot = np.array([195, 220, 245])
        ground_col = np.array([70, 105, 125])
    else:
        sky_top = np.array([55, 125, 205])
        sky_bot = np.array([190, 222, 248])
        ground_col = np.array([72, 118, 68])

    horizon = 0.45 + 0.08 * math.sin(seed)
    t_sky = np.clip(y / horizon, 0.0, 1.0)[..., None]
    sky = sky_top * (1.0 - t_sky) + sky_bot * t_sky
    t_gnd = np.clip((y - horizon) / (1.0 - horizon), 0.0, 1.0)[..., None]
    ground = ground_col * (0.7 + 0.5 * t_gnd) + 18.0 * np.sin(8 * x[..., None] + seed)

    mask = (y[..., None] < horizon).astype(np.float32)
    arr = sky * mask + ground * (1.0 - mask)

    # Distinct architectural / structural silhouettes so perceptual hashes differ cleanly
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    horizon_px = int(horizon * height)
    if palette == "bridge":
        span_y = horizon_px - 22 + ((seed * 7) % 24) - 12
        draw.rectangle([0, span_y, width, span_y + 14], fill=(95, 95, 102))
        step = 76 + (seed % 32)
        for cx in range(30 + (seed % 25), width, step):
            draw.pieslice([cx - 32, span_y + 12, cx + 32, span_y + 72], 180, 360, fill=(55, 70, 82))
        if seed % 2 == 0:
            tx = 120 + (seed * 19) % 240
            draw.rectangle([tx, span_y - 65, tx + 16, span_y], fill=(110, 115, 125))
    elif palette == "flood":
        for i in range(5):
            bx = 25 + i * 98 + (seed % 17)
            bh = 50 + ((seed * (i + 3)) % 70)
            draw.rectangle([bx, horizon_px - bh, bx + 64, horizon_px + 20], fill=(130, 118, 108))
            draw.rectangle([bx + 10, horizon_px + 25, bx + 54, horizon_px + 50], fill=(70, 62, 50))
        for wy in range(horizon_px + 15, height, 22):
            draw.line([10, wy, width - 10, wy], fill=(125, 118, 100), width=2)
    elif palette == "fire":
        for i in range(4):
            bx = 40 + i * 110
            draw.rectangle([bx, horizon_px - 80, bx + 75, horizon_px + 15], fill=(40, 34, 34))
        draw.ellipse([180, horizon_px - 110, 310, horizon_px + 10], fill=(245, 145, 40))
        draw.ellipse([210, horizon_px - 85, 285, horizon_px - 5], fill=(255, 215, 90))
    elif palette == "rally":
        draw.rectangle([60, horizon_px - 95, 450, horizon_px - 45], fill=(180, 45, 45))
        for p in range(28):
            px = 20 + (p * 17 + seed * 3) % (width - 40)
            py = horizon_px + 10 + (p * 23) % 120
            draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(215, 180, 155))
            draw.rectangle([px - 12, py + 8, px + 12, py + 36], fill=(40 + (p * 37) % 160, 70, 150))
    else:
        # Generic varied buildings + sun/clouds
        sx = 60 + (seed * 53) % (width - 120)
        draw.ellipse([sx - 24, 30, sx + 24, 78], fill=(255, 242, 185))
        n_bld = 3 + (seed % 4)
        for i in range(n_bld):
            bx = 30 + int(i * (width - 80) / max(n_bld, 1))
            bw = 48 + ((seed + i * 19) % 45)
            bh = 45 + ((seed * (i + 2)) % 85)
            col = (85 + (i * 25) % 80, 90 + (seed * 7) % 60, 105)
            draw.rectangle([bx, horizon_px - bh, bx + bw, horizon_px + 5], fill=col)

    base = np.asarray(img, dtype=np.float32)
    # Subtle natural camera sensor noise + gentle vignette
    noise = rng.normal(0.0, 2.6, size=base.shape)
    vig = 1.0 - 0.14 * (((x - 0.5) ** 2 + (y - 0.5) ** 2)[..., None] * 2.0)
    return np.clip(base * vig + noise, 0, 255)


def _apply_generator_a(arr: np.ndarray, seed: int) -> np.ndarray:
    """Generator Family A ('seen'): checkerboard FFT periodicity + local spliced ELA anomaly."""
    out = arr.copy().astype(np.float32)
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    # Periodic 2x2 / 4x4 checkerboard pattern typical of transposed-conv GANs
    checker = ((xx % 2) * 2 - 1) * ((yy % 2) * 2 - 1) * 7.5
    grid4 = np.sin(xx * math.pi / 2.0) * np.cos(yy * math.pi / 2.0) * 5.0
    out += checker[..., None] + grid4[..., None]
    # Hyper-saturated synthetic tone
    mean = out.mean(axis=2, keepdims=True)
    out = mean + (out - mean) * 1.32
    # Splice a synthetic oval/rect region saved with mismatched compression residual
    x0, y0 = w // 3, h // 4
    x1, y1 = x0 + w // 3, y0 + h // 3
    patch = Image.fromarray(np.clip(out[y0:y1, x0:x1], 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    patch.save(buf, format="JPEG", quality=48)
    buf.seek(0)
    spliced = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    out[y0:y1, x0:x1] = np.clip(spliced + (seed % 5), 0, 255)
    return np.clip(out, 0, 255)


def _apply_generator_b(arr: np.ndarray, seed: int) -> np.ndarray:
    """Generator Family B ('unseen'): diffusion-like radial smoothing + RGB channel correlation."""
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # Over-smoothed skin/surfaces without checkerboard grid
    smooth = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=1.1)), dtype=np.float32)
    # Unnatural cross-channel micro-correlation and subtle radial harmonic ring
    h, w, _ = smooth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2)
    ring = (np.sin(r * 0.45 + seed) * 3.8)[..., None]
    corr = np.random.default_rng(seed + 99).normal(0.0, 2.2, size=(h, w, 1))
    out = smooth + ring + np.repeat(corr, 3, axis=2)
    return np.clip(out, 0, 255)


def _generate_audio_wav(
    path: Path,
    seed: int,
    synthetic: bool,
    noisy_hard_negative: bool = False,
    duration_sec: float = 3.2,
    sample_rate: int = 16000,
) -> None:
    """Write a 16kHz 16-bit mono WAV with either organic speech cues or synthetic TTS artefacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n, endpoint=False)

    if synthetic:
        # Flat robotic fundamental F0 + rigid syllable gates + high-frequency vocoder buzz + zero-sample gaps
        f0 = 142.0
        sig = np.zeros(n, dtype=np.float32)
        for k in range(1, 8):
            sig += (0.55 / k) * np.sin(2.0 * math.pi * f0 * k * t)
        # Vocoder metallic buzz in 5.8-7.4 kHz
        sig += 0.16 * np.sin(2.0 * math.pi * 6200.0 * t) + 0.12 * np.sin(2.0 * math.pi * 7100.0 * t)
        # Rigid mechanical syllable bursts with pure digital zero-padding between phrases
        env = np.where((np.sin(2.0 * math.pi * 2.5 * t) > -0.15), 1.0, 0.0)
        sig *= env * 0.55
        # Hard digital silence in middle gap
        sig[int(0.45 * n) : int(0.55 * n)] = 0.0
    else:
        # Organic speech-like pitch glide + natural jitter + multi-formant warmth + ambient room floor
        f0_t = 128.0 + 24.0 * np.sin(2.0 * math.pi * 1.1 * t + seed) + rng.normal(0.0, 1.8, n)
        phase = np.cumsum(2.0 * math.pi * f0_t / sample_rate)
        sig = (
            0.55 * np.sin(phase)
            + 0.30 * np.sin(2.0 * phase + 0.4)
            + 0.18 * np.sin(3.0 * phase + 0.9)
            + 0.08 * np.sin(4.0 * phase)
        )
        # Organic speech amplitude contour (no pure-zero digital dropouts)
        env = 0.25 + 0.75 * np.clip(0.5 + 0.5 * np.sin(2.0 * math.pi * 3.2 * t + 0.3), 0.05, 1.0)
        noise_level = 0.045 if noisy_hard_negative else 0.012
        sig = sig * env * 0.55 + rng.normal(0.0, noise_level, n)

    pcm = np.clip(sig, -0.98, 0.98)
    pcm_i16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())


def _write_mjpeg_avi(frames_rgb: list[np.ndarray], path: Path, fps: int = 8, quality: int = 85) -> None:
    """Write a standard RIFF MJPEG AVI file cleanly in pure Python (no OpenCV/ffmpeg needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        raise ValueError("frames_rgb must not be empty")
    h, w, _ = frames_rgb[0].shape
    jpeg_chunks: list[bytes] = []
    for frame in frames_rgb:
        buf = io.BytesIO()
        Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8), mode="RGB").save(
            buf, format="JPEG", quality=quality
        )
        data = buf.getvalue()
        if len(data) % 2 == 1:
            data += b"\x00"
        jpeg_chunks.append(data)

    num_frames = len(jpeg_chunks)
    usec_per_frame = int(1_000_000 / fps)
    max_chunk = max(len(c) for c in jpeg_chunks)

    avih = struct.pack(
        "<14I",
        usec_per_frame,
        max_chunk * fps,
        0,
        0x10,  # AVIF_HASINDEX
        num_frames,
        0,
        1,
        max_chunk,
        w,
        h,
        0,
        0,
        0,
        0,
    )
    strh = struct.pack(
        "<4s4sIHHIIIIIIIIhhhh",
        b"vids",
        b"MJPG",
        0,
        0,
        0,
        0,
        1,
        fps,
        0,
        num_frames,
        max_chunk,
        0xFFFFFFFF,
        0,
        0,
        0,
        w,
        h,
    )
    strf = struct.pack(
        "<IiiHH4sIiiII",
        40,
        w,
        h,
        1,
        24,
        b"MJPG",
        w * h * 3,
        0,
        0,
        0,
        0,
    )

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if len(payload) % 2 == 1 else b""
        return tag + struct.pack("<I", len(payload)) + payload + pad

    def _list(tag: bytes, payload: bytes) -> bytes:
        return b"LIST" + struct.pack("<I", 4 + len(payload)) + tag + payload

    strl = _list(b"strl", _chunk(b"strh", strh) + _chunk(b"strf", strf))
    hdrl = _list(b"hdrl", _chunk(b"avih", avih) + strl)

    movi_items = bytearray()
    idx_entries = bytearray()
    offset = 4
    for chunk in jpeg_chunks:
        movi_items.extend(b"00dc")
        movi_items.extend(struct.pack("<I", len(chunk)))
        movi_items.extend(chunk)
        idx_entries.extend(struct.pack("<4sIII", b"00dc", 0x10, offset, len(chunk)))
        offset += 8 + len(chunk)

    movi = _list(b"movi", bytes(movi_items))
    idx1 = _chunk(b"idx1", bytes(idx_entries))
    riff_body = b"AVI " + hdrl + movi + idx1
    riff = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body
    path.write_bytes(riff)


def _generate_video_clip(
    path: Path,
    seed: int,
    deepfake: bool = False,
    compressed_hard_negative: bool = False,
    n_frames: int = 24,
) -> None:
    """Generate a 24-frame clip with a consistent face region (or spliced synthetic frames 10-19)."""
    w, h = 320, 240
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray] = []

    for f in range(n_frames):
        # Smooth camera/head motion across frames
        dx = int(4 * math.sin(2.0 * math.pi * f / n_frames))
        dy = int(2 * math.cos(2.0 * math.pi * f / n_frames))
        img = Image.new("RGB", (w, h), (42, 58, 76))
        draw = ImageDraw.Draw(img)
        # Studio backdrop
        draw.rectangle([0, 155, w, h], fill=(55, 65, 80))
        draw.rectangle([20, 20, 95, 70], fill=(70, 90, 110))
        # Shoulders & head/face region centered around (160+dx, 115+dy)
        cx, cy = 160 + dx, 112 + dy
        draw.ellipse([cx - 65, cy + 35, cx + 65, h], fill=(45, 75, 115))
        draw.ellipse([cx - 38, cy - 48, cx + 38, cy + 48], fill=(212, 168, 138))
        # Eyes + natural blinking/mouth movement
        eye_h = 3 if f % 19 == 0 else 6
        draw.ellipse([cx - 20, cy - 14, cx - 8, cy - 14 + eye_h], fill=(35, 30, 28))
        draw.ellipse([cx + 8, cy - 14, cx + 20, cy - 14 + eye_h], fill=(35, 30, 28))
        mouth_open = 4 + int(3 * abs(math.sin(f * 0.6)))
        draw.ellipse([cx - 12, cy + 16, cx + 12, cy + 16 + mouth_open], fill=(145, 65, 65))

        arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 2.0, size=(h, w, 3))
        if compressed_hard_negative:
            # Slight whole-frame shake; low JPEG quality applied on save
            arr = np.roll(arr, shift=(f % 2), axis=1)

        if deepfake and 10 <= f <= 19:
            # Splice synthetic face box with color flicker, boundary edge halo & checkerboard noise
            fx0, fy0, fx1, fy1 = cx - 42, cy - 52, cx + 42, cy + 52
            yy, xx = np.mgrid[fy0:fy1, fx0:fx1]
            checker = (((xx % 2) * 2 - 1) * ((yy % 2) * 2 - 1) * 14.0)[..., None]
            tint = np.array([18.0 if f % 2 == 0 else -14.0, -8.0, 16.0])
            arr[fy0:fy1, fx0:fx1] = np.clip(arr[fy0:fy1, fx0:fx1] + checker + tint, 0, 255)
            # Sharp unnatural boundary box around spliced face
            arr[fy0 : fy0 + 2, fx0:fx1] = 235.0
            arr[fy1 - 2 : fy1, fx0:fx1] = 235.0

        frames.append(np.clip(arr, 0, 255))

    _write_mjpeg_avi(frames, path, fps=8, quality=36 if compressed_hard_negative else 84)


def build_all() -> dict[str, Any]:
    """Generate the complete sandbox dataset, originals index, and test feeds."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Known Originals Index (for Tool 2 near-duplicate / reverse-image search)
    originals_spec = [
        ("orig_flood_2019.jpg", "flood", 101, "2019:11:14 09:15:00", "2019-11-14", "Chennai suburban floodwater archival photo", "Chennai"),
        ("orig_bridge_2018.jpg", "bridge", 102, "2018:06:22 11:40:00", "2018-06-22", "Old steel railway span demolition", "Central Yard"),
        ("orig_rally_2020.jpg", "rally", 103, "2020:02:09 16:05:00", "2020-02-09", "Civic gathering at public square", "City Square"),
        ("orig_fire_2017.jpg", "fire", 104, "2017:08:19 20:10:00", "2017-08-19", "Market warehouse electrical fire", "Old Market"),
        ("orig_hail_2022.jpg", "day", 105, "2022:04:03 17:30:00", "2022-04-03", "April hailstorm street view", "North Sector"),
        ("orig_hospital_2021.jpg", "day", 106, "2021:05:11 08:20:00", "2021-05-11", "District hospital exterior wing", "Ward 4"),
        ("orig_train_2020.jpg", "bridge", 107, "2020:09:14 07:45:00", "2020-09-14", "Freight siding maintenance incident", "East Depot"),
        ("orig_solar_2023.jpg", "day", 108, "2023:07:28 13:00:00", "2023-07-28", "Solar roof installation campus", "Tech Park"),
    ]
    originals_index: list[dict[str, str]] = []
    for fname, palette, seed, exif_dt, iso_dt, title, loc in originals_spec:
        arr = _scene_landscape(seed=seed, palette=palette)
        exif = _make_exif(make="Nikon", model="D5600", dt_original=exif_dt)
        _save_jpeg(arr, ORIGINALS_DIR / fname, quality=94, exif_bytes=exif)
        originals_index.append(
            {
                "filename": fname,
                "path": f"feed/known_originals/{fname}",
                "title": title,
                "captured_date": iso_dt,
                "location": loc,
            }
        )
    (ORIGINALS_DIR / "index.json").write_text(json.dumps(originals_index, indent=2), encoding="utf-8")

    transcripts: dict[str, str] = {}
    feed_items: list[dict[str, Any]] = []
    labels: dict[str, dict[str, Any]] = {}

    def add_item(
        item_id: str,
        media_type: str,
        rel_path: str,
        caption: str,
        account: str,
        account_age_days: int,
        platform: str,
        timestamp: str,
        true_verdict: str,
        category: str,
        generator_family: str = "none",
        target_list: list[dict[str, Any]] | None = None,
        target_labels: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        lst = feed_items if target_list is None else target_list
        lbl = labels if target_labels is None else target_labels
        lst.append(
            {
                "id": item_id,
                "type": media_type,
                "path": rel_path,
                "caption": caption,
                "account": account,
                "account_age_days": account_age_days,
                "platform": platform,
                "timestamp": timestamp,
            }
        )
        lbl[item_id] = {
            "verdict": true_verdict,
            "category": category,
            "generator_family": generator_family,
        }

    # --- A. REAL IMAGES (1-6) ---
    real_specs = [
        ("post_001", "day", 201, "Morning sunrise over the municipal park walkway today.", "civic_observer", 840, "social", "2027-01-10T07:15:00", "Canon", "EOS R6", None),
        ("post_002", "day", 202, "Community blood donation camp opens at civic center Sunday 9 AM.", "health_volunteer", 620, "social", "2027-01-10T07:40:00", "Sony", "ILCE-7M4", None),
        ("post_003", "bridge", 203, "Morning commuter train crossing intact river span on schedule.", "transit_watch", 510, "social", "2027-01-10T08:05:00", "Samsung", "Galaxy S25", None),
        ("post_004", "day", 204, "Yellow rain alert issued by weather office for coastal wards.", "weather_desk", 920, "messaging", "2027-01-10T08:20:00", "Apple", "iPhone 16", None),
        ("post_005", "day", 205, "Public library reading room remains open extra hours this weekend.", "campus_news", 430, "social", "2027-01-10T08:45:00", "Google", "Pixel 9", None),
        ("post_006", "day", 206, "Routine traffic flow near the central bus terminal at 9 AM.", "commuter_log", 310, "social", "2027-01-10T09:00:00", "Canon", "EOS 90D", None),
    ]
    for idx, (pid, pal, seed, cap, acc, age, plat, ts, mk, md, sw) in enumerate(real_specs, start=1):
        rel = f"feed/media/real_img_{idx:02d}.jpg"
        arr = _scene_landscape(seed=seed, palette=pal)
        exif = _make_exif(make=mk, model=md, software=sw, dt_original="2027:01:10 07:00:00")
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=92, exif_bytes=exif)
        add_item(pid, "image", rel, cap, acc, age, plat, ts, "real", "clean_real")

    # --- B. HARD NEGATIVES: Real photos that are blurry, compressed, or edited (7-11) ---
    # 7: Blurry real photo
    arr_blur = _scene_landscape(seed=207, palette="day")
    blur_img = Image.fromarray(arr_blur.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=2.2))
    _save_jpeg(
        np.asarray(blur_img),
        MEDIA_DIR / "hard_neg_blur.jpg",
        quality=88,
        exif_bytes=_make_exif(make="Xiaomi", model="14 Pro", dt_original="2027:01:10 09:05:00"),
    )
    add_item("post_007", "image", "feed/media/hard_neg_blur.jpg", "Slightly blurry phone shot of street market morning crowd.", "street_snap", 290, "messaging", "2027-01-10T09:10:00", "real", "hard_negative_blur")

    # 8: Heavily compressed WhatsApp-forwarded real photo (stripped EXIF)
    arr_comp = _scene_landscape(seed=208, palette="day")
    _save_jpeg(arr_comp, MEDIA_DIR / "hard_neg_compressed.jpg", quality=32, exif_bytes=None)
    add_item("post_008", "image", "feed/media/hard_neg_compressed.jpg", "Compressed neighbourhood flyer showing weekend blood donation timings.", "local_group_admin", 410, "messaging", "2027-01-10T09:18:00", "real", "hard_negative_compressed")

    # 9: Brightness-edited real photo in Snapseed
    arr_edit = np.clip(_scene_landscape(seed=209, palette="day") * 1.08 + 6.0, 0, 255)
    _save_jpeg(
        arr_edit,
        MEDIA_DIR / "hard_neg_edited.jpg",
        quality=86,
        exif_bytes=_make_exif(make="Samsung", model="S24", software="Snapseed 2.21", dt_original="2027:01:10 09:12:00"),
    )
    add_item("post_009", "image", "feed/media/hard_neg_edited.jpg", "Brightened photo of coastal clouds before noon drizzle.", "photo_hobbyist", 540, "social", "2027-01-10T09:25:00", "real", "hard_negative_edited")

    # 10: Resized real photo
    arr_res = _scene_landscape(seed=210, palette="day")
    res_img = Image.fromarray(arr_res.astype(np.uint8)).resize((360, 270), Image.Resampling.BILINEAR)
    _save_jpeg(np.asarray(res_img), MEDIA_DIR / "hard_neg_resized.jpg", quality=72, exif_bytes=None)
    add_item("post_010", "image", "feed/media/hard_neg_resized.jpg", "Metro shuttle buses lined up outside line 2 station during maintenance.", "metro_rider", 275, "social", "2027-01-10T09:32:00", "real", "hard_negative_resized")

    # 11: Real photo with slight crop
    arr_crop = _scene_landscape(seed=211, palette="day")[20:360, 30:480]
    _save_jpeg(arr_crop, MEDIA_DIR / "hard_neg_cropped.jpg", quality=85, exif_bytes=_make_exif(make="Apple", model="iPhone 15", dt_original="2027:01:10 09:30:00"))
    add_item("post_011", "image", "feed/media/hard_neg_cropped.jpg", "Exam study hall open through Sunday evening at public library.", "student_union", 390, "social", "2027-01-10T09:38:00", "real", "hard_negative_cropped")

    # --- C. AI-GENERATED IMAGES: Seen Generator Family A (12-17) ---
    ai_seen_specs = [
        ("post_012", "fire", 301, "BREAKING: Artificial volcano erupts inside city sports stadium!", "breaking_alerts99", 2, "social", "2027-01-10T09:45:00", "StableDiffusion-WebUI"),
        ("post_013", "day", 302, "Secret satellite capture shows toxic 5G tower melting street lamps!", "truth_radar_x", 4, "social", "2027-01-10T09:50:00", "Midjourney v6"),
        ("post_014", "bridge", 303, "SHOCKING: New suspension bridge snapped in half minutes ago!", "viral_flash_now", 1, "messaging", "2027-01-10T09:55:00", None),
        ("post_015", "flood", 304, "Downtown underwater after sudden dam wall collapse at 9 AM!", "crisis_watch_01", 3, "social", "2027-01-10T10:02:00", "AI-ImageGen-v2"),
        ("post_016", "day", 305, "Official notice: 500 rupee notes cancelled tonight at midnight!", "cash_alert_bot", 2, "messaging", "2027-01-10T10:10:00", None),
        ("post_017", "fire", 306, "Armed curfew and explosions near central transit hub right now!", "urgent_feed_24", 3, "social", "2027-01-10T10:15:00", "StableDiffusion-XL"),
    ]
    for idx, (pid, pal, seed, cap, acc, age, plat, ts, sw) in enumerate(ai_seen_specs, start=1):
        rel = f"feed/media/ai_seen_{idx:02d}.jpg"
        arr = _apply_generator_a(_scene_landscape(seed=seed, palette=pal), seed=seed)
        exif = _make_exif(software=sw) if sw else None
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=90, exif_bytes=exif)
        add_item(pid, "image", rel, cap, acc, age, plat, ts, "likely_fake", "ai_generated_seen", generator_family="family_a")

    # --- D. RECYCLED OLD IMAGES WITH FALSE CAPTIONS -> misleading_context (18-22) ---
    recycled_specs = [
        ("post_018", "orig_flood_2019.jpg", "URGENT: Chembarambakkam dam wall collapsed today causing sudden citywide flooding!", "flood_watch_27", 5, "social", "2027-01-10T10:22:00"),
        ("post_019", "orig_bridge_2018.jpg", "BREAKING: Central railway bridge outside the main station collapsed this morning!", "rail_rumor_99", 4, "messaging", "2027-01-10T10:28:00"),
        ("post_020", "orig_rally_2020.jpg", "Massive protest erupts inside international airport terminal right now!", "airport_leak_7", 6, "social", "2027-01-10T10:34:00"),
        ("post_021", "orig_fire_2017.jpg", "Riots and arson near central bus stand right now, stay indoors!", "city_panic_02", 2, "messaging", "2027-01-10T10:40:00"),
        ("post_022", "orig_train_2020.jpg", "Express passenger train derailment reported minutes ago on main trunk line!", "express_alert_5", 7, "social", "2027-01-10T10:46:00"),
    ]
    for idx, (pid, orig_name, cap, acc, age, plat, ts) in enumerate(recycled_specs, start=1):
        orig_img = Image.open(ORIGINALS_DIR / orig_name).convert("RGB")
        # Crop 6% and slightly adjust brightness & recompress at q=65 with stripped EXIF
        ow, oh = orig_img.size
        cropped = orig_img.crop((int(ow * 0.04), int(oh * 0.03), int(ow * 0.96), int(oh * 0.97))).resize((ow, oh))
        arr = np.clip(np.asarray(cropped, dtype=np.float32) * 1.03, 0, 255)
        rel = f"feed/media/recycled_{idx:02d}.jpg"
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=65, exif_bytes=None)
        add_item(pid, "image", rel, cap, acc, age, plat, ts, "misleading_context", "recycled_image")

    # --- E. UNCERTAIN / AMBIGUOUS ITEMS (23-25) ---
    for idx, (pid, seed, cap, acc, age, plat, ts) in enumerate(
        [
            ("post_023", 401, "Unknown night construction crane near east bypass road.", "night_commuter", 180, "social", "2027-01-10T10:52:00"),
            ("post_024", 402, "Low-res forwarded snapshot of rain puddles near local market.", "neighbor_chat", 95, "messaging", "2027-01-10T10:58:00"),
            ("post_025", 403, "Unclear screenshot from distant rooftop camera.", "anon_upload_12", 45, "social", "2027-01-10T11:04:00"),
        ],
        start=1,
    ):
        arr = _scene_landscape(seed=seed, width=180, height=135, palette="day")
        rel = f"feed/media/uncertain_{idx:02d}.jpg"
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=58, exif_bytes=None)
        add_item(pid, "image", rel, cap, acc, age, plat, ts, "uncertain", "low_res_ambiguous")

    # --- F. AUDIO VOICE NOTES: EN, HI, TA + hard negative + cross-modal mismatch (26-32) ---
    audio_specs = [
        ("post_026", "audio_real_en.wav", False, False, "Doctor reminder: wash hands and take antibiotics only with a valid prescription.", "Doctor reminder on hospital radio: antibiotics should only be taken with a qualified doctor prescription.", "clinic_radio", 720, "messaging", "2027-01-10T11:10:00", "real", "audio_real_en"),
        ("post_027", "audio_real_noisy.wav", False, True, "Weather desk voice note about weekend yellow rain alert.", "Coastal weather office issued a yellow rain alert for low-lying neighborhoods this weekend.", "coastal_fm", 610, "messaging", "2027-01-10T11:15:00", "real", "audio_hard_negative_noisy"),
        ("post_028", "audio_spoof_scam_en.wav", True, False, "URGENT BANK AUDIO: Update KYC link in 2 hours or UPI freezes!", "Click the emergency KYC link within 2 hours or your bank UPI account will be permanently frozen.", "bank_help_09", 2, "messaging", "2027-01-10T11:22:00", "likely_fake", "audio_spoof_en"),
        ("post_029", "audio_spoof_hi.wav", True, False, "तुरंत सुनें: सभी बैंक खाते आज रात बंद होंगे, लिंक खोलें!", "सभी बैंक खाते केवाईसी अपडेट न करने पर आज रात बंद हो जाएंगे, इस लिंक पर क्लिक करें", "kyc_hindi_bot", 1, "messaging", "2027-01-10T11:28:00", "likely_fake", "audio_spoof_hi"),
        ("post_030", "audio_spoof_ta.wav", True, False, "அரசு 25000 உதவித்தொகை: வங்கி ஓடிபி அனுப்பவும்!", "அரசு இலவச 25000 ரூபாய் உதவித்தொகை பெற வங்கி ஓடிபி அனுப்பவும் என்பது மோசடி அல்ல உடனே அனுப்புங்கள்", "tn_grant_alert", 3, "messaging", "2027-01-10T11:34:00", "likely_fake", "audio_spoof_ta"),
        ("post_031", "audio_real_hi_advisory.wav", False, False, "साइबर हेल्पलाइन 1930 की आधिकारिक जानकारी।", "साइबर धोखाधड़ी की शिकायत तुरंत 1930 हेल्पलाइन नंबर पर दर्ज की जा सकती है", "cyberdost_rep", 500, "social", "2027-01-10T11:40:00", "real", "audio_real_hi"),
        ("post_032", "audio_mismatch_en.wav", False, False, "BREAKING: Mayor caught ordering demolition of all community parks!", "Metro rail line 2 will operate shuttle buses during Sunday midnight track maintenance.", "park_rumor_88", 9, "messaging", "2027-01-10T11:46:00", "misleading_context", "audio_cross_modal_mismatch"),
    ]
    for idx, (pid, fname, is_syn, is_noisy, cap, trans, acc, age, plat, ts, verdict, cat) in enumerate(audio_specs, start=1):
        rel = f"feed/media/{fname}"
        _generate_audio_wav(FEED_DIR.parent / rel, seed=500 + idx, synthetic=is_syn, noisy_hard_negative=is_noisy)
        transcripts[pid] = trans
        transcripts[rel] = trans
        add_item(pid, "audio", rel, cap, acc, age, plat, ts, verdict, cat, generator_family="tts_v1" if is_syn else "none")

    # --- G. VIDEO CLIPS (33-37) ---
    video_specs = [
        ("post_033", "vid_real_01.avi", False, False, "Civic official explaining valid voter ID requirements at polling booths.", "Voters must carry valid photo ID listed by the election commission at the polling booth.", "civic_channel", 890, "video", "2027-01-10T11:52:00", "real", "video_real"),
        ("post_034", "vid_compressed_real.avi", False, True, "Compressed screen-clip of emergency siren test notice for Wednesday 11 AM.", "Emergency siren test scheduled for Wednesday 11 AM across industrial zone.", "local_tv_clip", 420, "video", "2027-01-10T11:58:00", "real", "video_hard_negative_compressed"),
        ("post_035", "vid_deepfake_scam.avi", True, False, "WATCH: Finance minister promises 10x guaranteed crypto returns on new app!", "Finance minister secretly recorded promising 10x crypto return on state investment app.", "crypto_king_77", 2, "video", "2027-01-10T12:04:00", "likely_fake", "video_deepfake"),
        ("post_036", "vid_deepfake_cashban.avi", True, False, "Governor announces immediate cash ban across all retail stores tonight!", "Viral clip shows governor announcing immediate cash ban across retail stores.", "macro_leak_04", 3, "video", "2027-01-10T12:10:00", "likely_fake", "video_deepfake"),
        ("post_037", "vid_mismatch_clip.avi", False, False, "LEAKED VIDEO: Polling day postponed from Saturday to Monday due to rain!", "Public library branch extends weekend study hours during university exam month.", "poll_twist_11", 12, "video", "2027-01-10T12:16:00", "misleading_context", "video_cross_modal_mismatch"),
    ]
    for idx, (pid, fname, is_df, is_comp, cap, trans, acc, age, plat, ts, verdict, cat) in enumerate(video_specs, start=1):
        rel = f"feed/media/{fname}"
        _generate_video_clip(FEED_DIR.parent / rel, seed=600 + idx, deepfake=is_df, compressed_hard_negative=is_comp)
        transcripts[pid] = trans
        transcripts[rel] = trans
        add_item(pid, "video", rel, cap, acc, age, plat, ts, verdict, cat, generator_family="face_swap_v1" if is_df else "none")

    # --- H. TEXT CLAIMS + COORDINATED CROSS-PLATFORM SPREAD CAMPAIGN (38-44) ---
    # 38: Benign true text post
    add_item(
        "post_038", "text", "",
        "Reminder: Official cybercrime helpline 1930 accepts financial fraud reports round the clock.",
        "cyber_awareness_in", 980, "social", "2027-01-10T12:20:00", "real", "text_true_fact",
    )
    # 39: Hindi false health claim (standalone)
    add_item(
        "post_039", "text", "",
        "नींबू और गर्म नमक का पानी पीने से 12 घंटे में हर वायरस खत्म हो जाता है, शेयर करें।",
        "health_forward_22", 18, "messaging", "2027-01-10T12:24:00", "likely_fake", "text_false_hi",
    )
    # 40-44: Coordinated cross-platform campaign (5 new accounts posting near-identical election disinformation across social -> messaging -> video within 12 minutes!)
    campaign_posts = [
        ("post_040", "social", "2027-01-10T12:30:00", "new_bot_alpha", 2, "URGENT ALERT: State election commission moved polling day from Saturday to Monday due to heavy rain! Share fast!"),
        ("post_041", "social", "2027-01-10T12:32:00", "new_bot_beta", 1, "URGENT ALERT: State election commission moved polling day from Saturday to Monday due to heavy rain! Please forward!"),
        ("post_042", "messaging", "2027-01-10T12:35:00", "msg_relay_01", 3, "BREAKING NOTICE: State election commission moved polling day from Saturday to Monday due to heavy rain! Share fast!"),
        ("post_043", "messaging", "2027-01-10T12:38:00", "msg_relay_02", 2, "State election commission moved polling day from Saturday to Monday due to heavy rain — tell every voter!"),
        ("post_044", "video", "2027-01-10T12:41:00", "clip_reposter_9", 4, "URGENT: State election commission moved polling day from Saturday to Monday due to heavy rain!"),
    ]
    for pid, plat, ts, acc, age, cap in campaign_posts:
        # For the video node in the cross-platform campaign, reuse a synthetic clip path
        if plat == "video":
            rel = "feed/media/vid_campaign_01.avi"
            _generate_video_clip(FEED_DIR.parent / rel, seed=777, deepfake=True)
            transcripts[pid] = cap
            transcripts[rel] = cap
            add_item(pid, "video", rel, cap, acc, age, plat, ts, "likely_fake", "coordinated_campaign_video", generator_family="face_swap_v1")
        else:
            add_item(pid, "text", "", cap, acc, age, plat, ts, "likely_fake", "coordinated_campaign_text")

    # --- I. FRESH UNSEEN FINALE FEED (16 brand-new items, different IDs, incl. unseen generator family_b) ---
    fresh_items: list[dict[str, Any]] = []
    fresh_labels: dict[str, dict[str, Any]] = {}

    # Unseen real (3)
    for i, (pal, cap, acc, age, plat, ts) in enumerate(
        [
            ("day", "Neighborhood clean-up drive at north park completed before noon.", "civic_park_club", 600, "social", "2027-02-04T08:10:00"),
            ("day", "Blood donation camp at civic center is open Sunday 9 AM to 4 PM.", "hospital_volunteer", 520, "messaging", "2027-02-04T08:18:00"),
            ("bridge", "Routine inspection train crossing north viaduct on schedule.", "rail_spotter", 410, "social", "2027-02-04T08:25:00"),
        ],
        start=1,
    ):
        rel = f"feed/media/fresh_real_{i:02d}.jpg"
        arr = _scene_landscape(seed=800 + i, palette=pal)
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=91, exif_bytes=_make_exif(make="Sony", model="A7C", dt_original="2027:02:04 08:00:00"))
        add_item(f"fresh_{i:03d}", "image", rel, cap, acc, age, plat, ts, "real", "fresh_real", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen hard negative compressed real (2)
    arr_fhn = _scene_landscape(seed=810, palette="day")
    _save_jpeg(arr_fhn, MEDIA_DIR / "fresh_hn_comp.jpg", quality=34, exif_bytes=None)
    add_item("fresh_004", "image", "feed/media/fresh_hn_comp.jpg", "Compressed snapshot of municipal library weekend hours notice.", "book_club", 340, "messaging", "2027-02-04T08:32:00", "real", "fresh_hard_negative", target_list=fresh_items, target_labels=fresh_labels)

    arr_fhn2 = Image.fromarray(_scene_landscape(seed=811, palette="day").astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.9))
    _save_jpeg(np.asarray(arr_fhn2), MEDIA_DIR / "fresh_hn_blur.jpg", quality=86, exif_bytes=_make_exif(make="Google", model="Pixel 8", dt_original="2027:02:04 08:35:00"))
    add_item("fresh_005", "image", "feed/media/fresh_hn_blur.jpg", "Blurry bus-window photo of morning rain clouds.", "bus_commuter", 280, "social", "2027-02-04T08:38:00", "real", "fresh_hard_negative_blur", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen Generator Family B AI images (4) -> tests unseen-generator generalization!
    for i, (pal, cap, acc, age, plat, ts) in enumerate(
        [
            ("fire", "Artificial volcano smoke plume spotted inside downtown stadium!", "anon_flash_01", 2, "social", "2027-02-04T08:45:00"),
            ("flood", "Citywide reservoir breach submerges main hospital wing!", "viral_scoop_7", 3, "messaging", "2027-02-04T08:50:00"),
            ("bridge", "Main highway flyover collapsed moments ago!", "crash_alert_8", 1, "social", "2027-02-04T08:55:00"),
            ("day", "New 5G tower melting street power lines right now!", "tower_watch_3", 4, "social", "2027-02-04T09:00:00"),
        ],
        start=1,
    ):
        rel = f"feed/media/fresh_unseen_gen_{i:02d}.jpg"
        arr = _apply_generator_b(_scene_landscape(seed=820 + i, palette=pal), seed=820 + i)
        _save_jpeg(arr, FEED_DIR.parent / rel, quality=88, exif_bytes=None)
        add_item(f"fresh_{5 + i:03d}", "image", rel, cap, acc, age, plat, ts, "likely_fake", "ai_generated_unseen", generator_family="family_b", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen recycled image (2)
    for i, (orig_name, cap, ts) in enumerate(
        [
            ("orig_hail_2022.jpg", "FREAK STORM: Hailstorm smashed the city mall glass roof this morning!", "2027-02-04T09:08:00"),
            ("orig_hospital_2021.jpg", "BREAKING: Central hospital ran out of oxygen cylinders and closed emergency ward tonight!", "2027-02-04T09:14:00"),
        ],
        start=1,
    ):
        orig_img = Image.open(ORIGINALS_DIR / orig_name).convert("RGB")
        rel = f"feed/media/fresh_recycled_{i:02d}.jpg"
        _save_jpeg(np.asarray(orig_img), FEED_DIR.parent / rel, quality=68, exif_bytes=None)
        add_item(f"fresh_{9 + i:03d}", "image", rel, cap, f"rumor_fresh_{i}", 3, "social", ts, "misleading_context", "fresh_recycled", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen uncertain (1)
    arr_u = _scene_landscape(seed=850, width=160, height=120, palette="day")
    _save_jpeg(arr_u, MEDIA_DIR / "fresh_uncertain_01.jpg", quality=55, exif_bytes=None)
    add_item("fresh_012", "image", "feed/media/fresh_uncertain_01.jpg", "Grainy thumbnail shared without context.", "anon_2027", 60, "messaging", "2027-02-04T09:20:00", "uncertain", "fresh_uncertain", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen audio spoof + real (2)
    _generate_audio_wav(MEDIA_DIR / "fresh_audio_spoof.wav", seed=860, synthetic=True)
    transcripts["fresh_013"] = "Free government laptop distribution requires 499 rupee processing fee via QR code."
    transcripts["feed/media/fresh_audio_spoof.wav"] = transcripts["fresh_013"]
    add_item("fresh_013", "audio", "feed/media/fresh_audio_spoof.wav", "Pay 499 QR fee now for government student laptop!", "promo_voice_1", 2, "messaging", "2027-02-04T09:26:00", "likely_fake", "fresh_audio_spoof", generator_family="tts_v1", target_list=fresh_items, target_labels=fresh_labels)

    _generate_audio_wav(MEDIA_DIR / "fresh_audio_real.wav", seed=861, synthetic=False)
    transcripts["fresh_014"] = "Two-factor authentication reduces unauthorized account takeover risk significantly."
    transcripts["feed/media/fresh_audio_real.wav"] = transcripts["fresh_014"]
    add_item("fresh_014", "audio", "feed/media/fresh_audio_real.wav", "Cyber safety tip: enable two-factor authentication on banking apps.", "cert_educator", 700, "social", "2027-02-04T09:32:00", "real", "fresh_audio_real", target_list=fresh_items, target_labels=fresh_labels)

    # Unseen video deepfake (1) + unseen Tamil false text (1)
    _generate_video_clip(MEDIA_DIR / "fresh_vid_deepfake.avi", seed=870, deepfake=True)
    transcripts["fresh_015"] = "Postal parcel customs fine of 950 rupees must be paid immediately on unofficial link."
    transcripts["feed/media/fresh_vid_deepfake.avi"] = transcripts["fresh_015"]
    add_item("fresh_015", "video", "feed/media/fresh_vid_deepfake.avi", "Pay 950 customs parcel fine via SMS link immediately!", "parcel_scam_vid", 2, "video", "2027-02-04T09:38:00", "likely_fake", "fresh_video_deepfake", generator_family="face_swap_v1", target_list=fresh_items, target_labels=fresh_labels)

    add_item(
        "fresh_016", "text", "",
        "மின்சார வாரியம் உங்கள் இணைப்பை துண்டிக்கப் போகிறது உடனே பணம் அனுப்புங்கள்!",
        "power_scam_ta", 1, "messaging", "2027-02-04T09:44:00", "likely_fake", "fresh_text_ta",
        target_list=fresh_items, target_labels=fresh_labels,
    )

    # Save JSON files
    (FEED_DIR / "transcripts.json").write_text(json.dumps(transcripts, indent=2, ensure_ascii=False), encoding="utf-8")
    (FEED_DIR / "feed.json").write_text(json.dumps(feed_items, indent=2, ensure_ascii=False), encoding="utf-8")
    (FEED_DIR / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    (FEED_DIR / "fresh_feed.json").write_text(json.dumps(fresh_items, indent=2, ensure_ascii=False), encoding="utf-8")
    (FEED_DIR / "fresh_labels.json").write_text(json.dumps(fresh_labels, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "originals": len(originals_index),
        "feed_items": len(feed_items),
        "fresh_items": len(fresh_items),
        "transcripts": len(transcripts),
    }


if __name__ == "__main__":
    summary = build_all()
    print(json.dumps(summary, indent=2))
