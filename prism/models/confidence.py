from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ConfidenceRecommendation = Literal["PROCEED", "RE_RETRIEVE", "ASK_USER"]


class ConfidenceResult(BaseModel):
    confidence_score: float = Field(ge=0.0, le=1.0)
    is_sufficient: bool = False
    reason: str = ""
    recommendation: ConfidenceRecommendation = "PROCEED"
