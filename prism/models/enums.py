from enum import Enum


class MemoryType(str, Enum):
    EPISODIC = "EPISODIC"
    SEMANTIC = "SEMANTIC"
    PROCEDURAL = "PROCEDURAL"
    FAILURE = "FAILURE"
    TEMPORAL = "TEMPORAL"


class VerdictType(str, Enum):
    CLEAN = "CLEAN"
    FAILURE = "FAILURE"


class FailureType(str, Enum):
    HALLUCINATION = "HALLUCINATION"
    RETRIEVAL_MISS = "RETRIEVAL_MISS"
    REASONING_ERROR = "REASONING_ERROR"
    CONTRADICTION = "CONTRADICTION"


class MemScoreTier(str, Enum):
    PREMIUM = "PREMIUM"
    ACTIVE = "ACTIVE"
    FADING = "FADING"
    WEAK = "WEAK"
    DEAD = "DEAD"


DECAY_RATES: dict[MemoryType, float] = {
    MemoryType.EPISODIC: 0.97,
    MemoryType.SEMANTIC: 0.995,
    MemoryType.PROCEDURAL: 0.998,
    MemoryType.FAILURE: 1.0,
    MemoryType.TEMPORAL: 0.99,
}

FAILURE_PENALTIES: dict[FailureType, float] = {
    FailureType.HALLUCINATION: 0.35,
    FailureType.RETRIEVAL_MISS: 0.20,
    FailureType.REASONING_ERROR: 0.10,
    FailureType.CONTRADICTION: 0.15,
}
