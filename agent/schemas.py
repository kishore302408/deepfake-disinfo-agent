"""Shared interface contracts matching Section 2.2 of the project plan."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MediaType = Literal["image", "video", "audio", "text"]
PlatformType = Literal["social", "messaging", "video"]
VerdictType = Literal["likely_fake", "real", "uncertain", "misleading_context"]


class FeedItem(BaseModel):
    """One entry in feed.json."""

    id: str = Field(..., min_length=1)
    type: MediaType
    path: str = ""
    caption: str = ""
    account: str = Field(..., min_length=1)
    account_age_days: int = Field(default=0, ge=0)
    platform: PlatformType = "social"
    timestamp: str = Field(..., min_length=1)


class ToolOutput(BaseModel):
    """Standard 4-field output returned by every forensic tool."""

    tool: str = Field(..., min_length=1)
    result: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0)
    evidence: str = Field(..., min_length=1)

    @field_validator("score")
    @classmethod
    def round_score(cls, value: float) -> float:
        """Clamp and round tool scores consistently."""
        return round(max(0.0, min(1.0, float(value))), 4)


class FinalVerdict(BaseModel):
    """Final agent verdict produced for each feed item and shown in the dashboard."""

    item_id: str = Field(..., min_length=1)
    verdict: VerdictType
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1)
    priority: float = Field(..., ge=0.0, le=1.0)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("confidence", "priority")
    @classmethod
    def round_unit_float(cls, value: float) -> float:
        """Clamp and round confidence and priority scores."""
        return round(max(0.0, min(1.0, float(value))), 4)


class ReviewerFeedback(BaseModel):
    """Human-in-the-loop accept/override decision logged by reviewers."""

    item_id: str
    agent_verdict: VerdictType
    reviewer_verdict: VerdictType
    action: Literal["accept", "override"]
    notes: str = ""
    timestamp: str
