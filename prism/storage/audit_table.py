from __future__ import annotations

import re
import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    operation: str
    memory_id: str | None = None
    source_id: str | None = None
    agent_id: str | None = None
    session_id: str | None = None
    triggered_by: str = "system"
    previous_trust: float | None = None
    new_trust: float | None = None
    reason: str | None = None
