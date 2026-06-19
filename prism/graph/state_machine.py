from __future__ import annotations

import asyncio
import time
from typing import Any

from langgraph.graph import END, StateGraph

from prism.models.enums import VerdictType
from prism.graph.edges import route_after_confidence, route_after_curator, route_after_reflection
from prism.graph.nodes import (
    confidence_check_node,
    curator_node,
    end_node,
    heal_node,
    memory_intelligence_node,
    planner_node,
    reasoning_node,
    reflection_node,
    trust_evaluator_node,
)
from prism.graph.checkpointer import get_checkpointer
from prism.models.schemas import PRISMState


def _wrap_async(fn):
    def wrapper(state: PRISMState) -> dict:
        if asyncio.iscoroutinefunction(fn):
            return asyncio.get_event_loop().run_until_complete(fn(state))
        return fn(state)

    return wrapper


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor() as pool:
        return pool.submit(asyncio.run, coro).result()


def _async_node(fn):
    def wrapper(state: PRISMState) -> dict:
        return _run_async(fn(state))

    return wrapper


def build_prism_graph(*, use_checkpointer: bool = False):
    """Build and compile the PRISM LangGraph StateGraph."""
    graph = StateGraph(PRISMState)

    graph.add_node("planner", planner_node)
    graph.add_node("memory", _async_node(memory_intelligence_node))
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("reflection", reflection_node)
    graph.add_node("trust_evaluator", trust_evaluator_node)
    graph.add_node("heal", _async_node(heal_node))
    graph.add_node("confidence_check", confidence_check_node)
    graph.add_node("curator", _async_node(curator_node))
    graph.add_node("finalize", end_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "memory")
    graph.add_edge("memory", "confidence_check")
    graph.add_conditional_edges(
        "confidence_check",
        route_after_confidence,
        {
            "memory": "memory",
            "reasoning": "reasoning",
            "finalize": "finalize",
        },
    )
    graph.add_edge("reasoning", "reflection")

    graph.add_conditional_edges(
        "reflection",
        route_after_reflection,
        {
            "curator": "curator",
            "heal": "trust_evaluator",
            "end": "finalize",
        },
    )

    def after_trust(state: PRISMState) -> str:
        audit = state.reflection_audit
        if audit and audit.verdict == VerdictType.FAILURE and audit.rewrite_required:
            return "heal"
        return "curator"

    graph.add_conditional_edges(
        "trust_evaluator",
        after_trust,
        {"heal": "heal", "curator": "curator"},
    )

    graph.add_edge("heal", "memory")
    graph.add_conditional_edges(
        "curator",
        route_after_curator,
        {"end": END, "human_approval": END},
    )
    graph.add_edge("finalize", END)

    if use_checkpointer:
        return graph.compile(checkpointer=get_checkpointer())
    return graph.compile()


def invoke_graph(task: str, session_id: str, **kwargs: Any) -> PRISMState:
    """Synchronous convenience wrapper for graph.invoke."""
    start = time.time()
    graph = build_prism_graph(use_checkpointer=kwargs.pop("use_checkpointer", False))
    initial = PRISMState(task=task, session_id=session_id, **kwargs)
    config = {"configurable": {"thread_id": session_id}}
    try:
        result = graph.invoke(initial, config=config)
    except TypeError:
        result = graph.invoke(initial)
    if isinstance(result, dict):
        result["latency_ms"] = int((time.time() - start) * 1000)
        return PRISMState.model_validate(result)
    result.latency_ms = int((time.time() - start) * 1000)
    return result
