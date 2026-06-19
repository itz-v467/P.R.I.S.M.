from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class HealingEventRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str
    session_id: str
    session_num: int
    heal_count: int
    healed_sources: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
