from __future__ import annotations

from prism.core.config import get_settings
from prism.models.schemas import PRISMState


def route_after_reflection(state: PRISMState) -> str:
    """Route graph after Reflection node per ARCHITECTURE.md."""
    audit = state.reflection_audit
    settings = get_settings()

    if not audit or audit.verdict.value == "CLEAN":
        return "curator"

    if audit.verdict.value == "FAILURE":
        if state.heal_count < settings.max_heal_cycles:
            return "heal"
        return "end"

    return "curator"


def route_after_curator(state: PRISMState) -> str:
    """Route after Curator — interrupt for human approval if needed."""
    if state.pending_human_review:
        return "human_approval"
    return "end"


def route_after_confidence(state: PRISMState) -> str:
    """Route after pre-generation confidence check."""
    from prism.core.config import get_settings

    settings = get_settings()
    result = state.confidence_result
    if not result:
        return "reasoning"

    if result.recommendation == "ASK_USER":
        return "finalize"

    if (
        result.recommendation == "RE_RETRIEVE"
        and state.confidence_reretrieve_count < 2
    ):
        return "memory"

    return "reasoning"
