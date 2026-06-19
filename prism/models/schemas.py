from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from prism.models.confidence import ConfidenceResult
from prism.models.enums import FailureType, MemoryType, MemScoreTier, VerdictType


def tier_from_total(total: float) -> MemScoreTier:
    if total >= 0.80:
        return MemScoreTier.PREMIUM
    if total >= 0.50:
        return MemScoreTier.ACTIVE
    if total >= 0.25:
        return MemScoreTier.FADING
    if total >= 0.10:
        return MemScoreTier.WEAK
    return MemScoreTier.DEAD


class MemScore(BaseModel):
    relevance: float = 0.0
    confidence: float = 0.0
    usefulness: float = 0.0
    temporal: float = 1.0
    contradiction: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> float:
        raw = (
            0.30 * self.relevance
            + 0.25 * self.confidence
            + 0.25 * self.usefulness
            + 0.20 * self.temporal
            - 0.30 * self.contradiction
        )
        return round(max(0.0, min(1.0, raw)), 4)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tier(self) -> str:
        return tier_from_total(self.total).value


class MemoryEvent(BaseModel):
    id: str
    session_id: str
    task: str = ""
    content: str
    memory_type: MemoryType
    mem_score: MemScore
    source_trust: float = 0.75
    source_ids: list[str] = Field(default_factory=list)
    contradiction_flag: bool = False
    reasoning_chain: list[str] = Field(default_factory=list)
    derived_from: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: datetime | None = None
    archived: bool = False
    never_delete: bool = False
    similarity_score: float = 0.0
    final_weight: float = 0.0
    embedding: list[float] | None = None
    retrieval_count: int = 0
    last_retrieved: datetime | None = None
    cites: list[str] = Field(default_factory=list)
    inherited_trust_penalty: float = 0.0
    propagation_depth: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def effective_trust(self) -> float:
        return round(max(0.10, self.source_trust - self.inherited_trust_penalty), 4)


class ReflectionAudit(BaseModel):
    verdict: VerdictType
    failure_type: FailureType | None = None
    affected_memory_ids: list[str] = Field(default_factory=list)
    affected_source_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    rewrite_required: bool = False
    trust_penalty: float = 0.0
    explanation: str = ""


class TrustDecision(BaseModel):
    apply_penalty: bool = True
    penalty: float = 0.0


class PlannerOutput(BaseModel):
    sub_tasks: list[str]
    memory_types_needed: list[str]
    retrieval_strategy: Literal["hybrid", "semantic_only", "failure_aware"] = "hybrid"
    estimated_complexity: Literal["low", "medium", "high"] = "medium"
    requires_web_fallback: bool = False


class ReasoningOutput(BaseModel):
    reasoning_chain: list[str] = Field(default_factory=list)
    cited_memory_ids: list[str] = Field(default_factory=list)
    final_answer: str = ""
    confidence: float = 0.0
    low_confidence_flags: list[str] = Field(default_factory=list)


class MemoryUpdate(BaseModel):
    memory_id: str
    operation: Literal["upsert", "archive", "penalise", "merge"]
    details: dict[str, Any] = Field(default_factory=dict)


class ClassificationResult(BaseModel):
    type: MemoryType
    confidence: float


class HealContext(BaseModel):
    penalised_sources: list[str] = Field(default_factory=list)
    failure_type: FailureType | None = None
    previous_confidence: float = 0.0


class PRISMState(BaseModel):
    task: str
    session_id: str
    agent_id: str = "default_agent"
    sub_tasks: list[str] = Field(default_factory=list)
    retrieval_strategy: str = "hybrid"
    memory_types_needed: list[str] = Field(default_factory=list)
    requires_web_fallback: bool = False
    retrieved_memories: list[MemoryEvent] = Field(default_factory=list)
    classified_type: MemoryType | None = None
    reasoning_chain: list[str] = Field(default_factory=list)
    reasoning_output: str = ""
    cited_memory_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    reflection_audit: ReflectionAudit | None = None
    heal_count: int = 0
    healed_sources: list[str] = Field(default_factory=list)
    heal_context: HealContext | None = None
    confidence_result: ConfidenceResult | None = None
    confidence_reretrieve_count: int = 0
    final_output: str | None = None
    memory_updates: list[MemoryUpdate] = Field(default_factory=list)
    pending_human_review: bool = False
    low_confidence_flags: list[str] = Field(default_factory=list)
    memories_created: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    model_config = {"arbitrary_types_allowed": True}


class AgentRunRequest(BaseModel):
    task: str
    session_id: str
    stream: bool = False
    options: dict[str, Any] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    session_id: str
    final_output: str
    confidence: float
    memories_retrieved: int
    memories_created: int
    heal_cycles: int
    reflection_verdict: str
    latency_ms: int
    cost_usd: float


class StoreMemoryRequest(BaseModel):
    content: str
    memory_type: MemoryType
    session_id: str
    source: str = "manual"
    initial_confidence: float = 0.75


class CurationReport(BaseModel):
    merged: int = 0
    archived: int = 0
    compressed: int = 0
    promoted_to_fast_index: int = 0
    pending_human_approval: int = 0
    memory_count_before: int = 0
    memory_count_after: int = 0
    avg_score_before: float = 0.0
    avg_score_after: float = 0.0
    operations: dict[str, Any] = Field(default_factory=dict)
