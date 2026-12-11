"""Unit tests for each of the 8 forensic tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import (  # noqa: E402
    ai_image_detector,
    cross_modal,
    metadata_provenance,
    near_duplicate,
    speech_claim_check,
    spread_coordination,
    video_deepfake,
    voice_spoof,
)


def _feed() -> list[dict]:
    return json.loads((PROJECT_ROOT / "feed" / "feed.json").read_text(encoding="utf-8"))


def test_metadata_provenance_detects_real_and_ai_tags() -> None:
    feed = _feed()
    real_item = next(x for x in feed if x["id"] == "post_001")
    ai_item = next(x for x in feed if x["id"] == "post_012")
    assert metadata_provenance.run(real_item)["result"] == "real"
    assert metadata_provenance.run(ai_item)["result"] == "ai_generated"


def test_near_duplicate_finds_recycled_2019_flood() -> None:
    feed = _feed()
    recycled = next(x for x in feed if x["id"] == "post_018")
    out = near_duplicate.run(recycled)
    assert out["result"] == "recycled_match"
    assert "orig_flood_2019.jpg" in out["evidence"]


def test_ai_image_detector_separates_ai_from_hard_negatives() -> None:
    feed = _feed()
    ai_item = next(x for x in feed if x["id"] == "post_012")
    blur_hn = next(x for x in feed if x["id"] == "post_007")
    comp_hn = next(x for x in feed if x["id"] == "post_008")
    lowres = next(x for x in feed if x["id"] == "post_023")

    assert ai_image_detector.run(ai_item)["result"] == "ai_generated"
    assert ai_image_detector.run(blur_hn)["result"] == "real"
    assert ai_image_detector.run(comp_hn)["result"] == "real"
    assert ai_image_detector.run(lowres)["result"] == "inconclusive"


def test_video_deepfake_reports_anomalous_frames() -> None:
    feed = _feed()
    real_vid = next(x for x in feed if x["id"] == "post_033")
    comp_vid = next(x for x in feed if x["id"] == "post_034")
    df_vid = next(x for x in feed if x["id"] == "post_035")

    assert video_deepfake.run(real_vid)["result"] == "real"
    assert video_deepfake.run(comp_vid)["result"] == "real"
    df_out = video_deepfake.run(df_vid)
    assert df_out["result"] == "ai_generated"
    assert "frames" in df_out["evidence"].lower()


def test_voice_spoof_separates_organic_and_synthetic() -> None:
    feed = _feed()
    real_aud = next(x for x in feed if x["id"] == "post_026")
    noisy_aud = next(x for x in feed if x["id"] == "post_027")
    spoof_aud = next(x for x in feed if x["id"] == "post_028")

    assert voice_spoof.run(real_aud)["result"] == "real"
    assert voice_spoof.run(noisy_aud)["result"] == "real"
    assert voice_spoof.run(spoof_aud)["result"] == "ai_generated"


def test_speech_claim_check_supports_en_hi_ta() -> None:
    feed = _feed()
    hi_false = next(x for x in feed if x["id"] == "post_029")
    ta_false = next(x for x in feed if x["id"] == "post_030")
    en_true = next(x for x in feed if x["id"] == "post_038")

    assert speech_claim_check.run(hi_false)["result"] == "contradicted"
    assert speech_claim_check.run(ta_false)["result"] == "contradicted"
    assert speech_claim_check.run(en_true)["result"] == "supported"


def test_cross_modal_flags_audio_and_recycled_mismatches() -> None:
    feed = _feed()
    recycled_img = next(x for x in feed if x["id"] == "post_018")
    mismatch_aud = next(x for x in feed if x["id"] == "post_032")
    consistent_aud = next(x for x in feed if x["id"] == "post_026")

    assert cross_modal.run(recycled_img)["result"] == "mismatch"
    assert cross_modal.run(mismatch_aud)["result"] == "mismatch"
    assert cross_modal.run(consistent_aud)["result"] == "consistent"


def test_spread_coordination_detects_cross_platform_campaign() -> None:
    feed = _feed()
    campaigns = spread_coordination.detect_campaigns(feed)
    assert len(campaigns) == 1
    camp = campaigns[0]
    assert set(camp["platforms"]) == {"social", "messaging", "video"}
    out = spread_coordination.run(next(x for x in feed if x["id"] == "post_040"), campaigns=campaigns)
    assert out["result"] == "coordinated"
    assert out["score"] > 0.75
