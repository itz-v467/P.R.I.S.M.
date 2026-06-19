from __future__ import annotations

import re
import time
import uuid

from prism.agents.confidence_estimator import ConfidenceEstimator
from prism.agents.planner import PlannerAgent
from prism.agents.reasoning import ReasoningAgent
from prism.agents.reflection import ReflectionAgent
from prism.agents.trust_evaluator import TrustEvaluatorAgent
from prism.core.client import get_gateway
from prism.metrics.healing_tracker import get_healing_tracker
from prism.memory.classifier import MemoryClassifier
from prism.memory.curator import MemoryCuratorAgent
from prism.memory.store import get_memory_store
from prism.models.enums import FailureType, MemoryType, VerdictType
from prism.models.schemas import HealContext, MemoryEvent, MemoryUpdate, MemScore, PRISMState
from prism.retrieval.adaptive import AdaptiveRetrievalEngine
from prism.security.pii_masking import mask_pii
from prism.storage.vector_store import seed_sample_memories


async def _ensure_seeded() -> None:
    gateway = get_gateway()
    await seed_sample_memories(gateway)


def planner_node(state: PRISMState) -> dict:
    agent = PlannerAgent()
    output = agent.plan(state.task)
    return {
        "sub_tasks": output.sub_tasks,
        "retrieval_strategy": output.retrieval_strategy,
        "memory_types_needed": output.memory_types_needed,
        "requires_web_fallback": output.requires_web_fallback,
    }


async def memory_intelligence_node(state: PRISMState) -> dict:
    import asyncio
    from prism.models.schemas import PlannerOutput

    await _ensure_seeded()
    planner_output = PlannerOutput(
        sub_tasks=state.sub_tasks,
        memory_types_needed=state.memory_types_needed,
        retrieval_strategy=state.retrieval_strategy,  # type: ignore[arg-type]
        requires_web_fallback=state.requires_web_fallback,
    )
    engine = AdaptiveRetrievalEngine()
    memories = await engine.retrieve(
        task=state.task,
        planner_output=planner_output,
        heal_context=state.heal_context,
    )
    classifier = MemoryClassifier()
    classified = classifier.classify(state.task)
    return {
        "retrieved_memories": memories,
        "classified_type": classified.type,
    }


def confidence_check_node(state: PRISMState) -> dict:
    estimator = ConfidenceEstimator()
    result = estimator.estimate(state.task, state.retrieved_memories)
    updates: dict = {"confidence_result": result}
    if result.recommendation == "RE_RETRIEVE":
        updates["confidence_reretrieve_count"] = state.confidence_reretrieve_count + 1
    return updates


def reasoning_node(state: PRISMState) -> dict:
    agent = ReasoningAgent()
    output = agent.reason(state.task, state.retrieved_memories)
    gateway = get_gateway()
    return {
        "reasoning_chain": output.reasoning_chain,
        "reasoning_output": output.final_answer,
        "cited_memory_ids": output.cited_memory_ids,
        "confidence": output.confidence,
        "low_confidence_flags": output.low_confidence_flags,
        "cost_usd": gateway.total_cost_usd,
    }


def reflection_node(state: PRISMState) -> dict:
    agent = ReflectionAgent()
    from prism.models.schemas import ReasoningOutput

    reasoning = ReasoningOutput(
        reasoning_chain=state.reasoning_chain,
        cited_memory_ids=state.cited_memory_ids,
        final_answer=state.reasoning_output,
        confidence=state.confidence,
    )
    prev_conf = state.heal_context.previous_confidence if state.heal_context else 0.0
    audit = agent.audit(state.task, reasoning, state.retrieved_memories, prev_conf)
    return {"reflection_audit": audit}


def trust_evaluator_node(state: PRISMState) -> dict:
    from prism.models.schemas import ReasoningOutput

    if not state.reflection_audit or state.reflection_audit.verdict != VerdictType.FAILURE:
        return {}
    evaluator = TrustEvaluatorAgent()
    reasoning = ReasoningOutput(
        reasoning_chain=state.reasoning_chain,
        cited_memory_ids=state.cited_memory_ids,
        final_answer=state.reasoning_output,
        confidence=state.confidence,
    )
    decision = evaluator.arbitrate(state.reflection_audit, reasoning, state.retrieved_memories)
    audit = state.reflection_audit.model_copy(
        update={"trust_penalty": decision.penalty, "rewrite_required": decision.apply_penalty}
    )
    return {"reflection_audit": audit}


async def heal_node(state: PRISMState) -> dict:
    audit = state.reflection_audit
    if not audit or not audit.rewrite_required:
        return {}

    store = get_memory_store()
    updates: list[MemoryUpdate] = []

    failure_memory = MemoryEvent(
        id=f"mem_fail_{uuid.uuid4().hex[:8]}",
        session_id=state.session_id,
        task=state.task,
        content=f"{audit.failure_type}: {audit.explanation}",
        memory_type=MemoryType.FAILURE,
        mem_score=MemScore(confidence=0.12, usefulness=0.0, temporal=1.0),
        source_trust=0.12,
        source_ids=audit.affected_source_ids,
        never_delete=True,
        contradiction_flag=True,
        embedding=get_gateway().embed([audit.explanation])[0],
    )
    await store.upsert(failure_memory)
    updates.append(MemoryUpdate(memory_id=failure_memory.id, operation="upsert"))

    penalised = audit.affected_source_ids or []
    for source_id in penalised:
        await store.update_source_trust(
            source_id,
            audit.trust_penalty,
            agent_id=state.agent_id,
            session_id=state.session_id,
            triggered_by="trust_evaluator",
            reason=audit.explanation,
        )

    heal_context = HealContext(
        penalised_sources=penalised,
        failure_type=audit.failure_type or FailureType.HALLUCINATION,
        previous_confidence=state.confidence,
    )

    tracker = get_healing_tracker()
    await tracker.record(
        state.model_copy(update={"heal_count": state.heal_count + 1, "heal_context": heal_context}),
        agent_id=state.agent_id,
    )

    return {
        "heal_count": state.heal_count + 1,
        "healed_sources": list(dict.fromkeys(state.healed_sources + penalised)),
        "retrieved_memories": [],
        "heal_context": heal_context,
        "memory_updates": state.memory_updates + updates,
        "memories_created": state.memories_created + 1,
    }


async def curator_node(state: PRISMState) -> dict:
    curator = MemoryCuratorAgent()
    report = await curator.run_cycle(state.session_id)
    pending = report.pending_human_approval > 0

    store = get_memory_store()
    if state.reasoning_output and state.reflection_audit:
        content = mask_pii(state.reasoning_output)
        classified = MemoryClassifier().classify(content)
        new_mem = await store.store_manual(
            content=content,
            memory_type=classified.type,
            session_id=state.session_id,
            source="session_output",
            initial_confidence=state.confidence,
        )
        return {
            "final_output": state.reasoning_output,
            "pending_human_review": pending,
            "memories_created": state.memories_created + 1,
            "memory_updates": state.memory_updates
            + [MemoryUpdate(memory_id=new_mem.id, operation="upsert")],
        }

    return {
        "final_output": state.reasoning_output,
        "pending_human_review": pending,
    }


def end_node(state: PRISMState) -> dict:
    if state.confidence_result and state.confidence_result.recommendation == "ASK_USER":
        return {
            "final_output": (
                "Insufficient memory confidence to answer reliably. "
                "Please provide more context or clarify your question."
            ),
        }
    return {
        "final_output": state.reasoning_output or "Unable to produce confident output after max heal cycles.",
    }
