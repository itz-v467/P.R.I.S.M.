from __future__ import annotations

from prism.core.client import get_gateway
from prism.models.schemas import MemoryEvent, ReasoningOutput, ReflectionAudit

REFLECTION_SYSTEM = """You are PRISM's Reflection Agent. You are a skeptical auditor, not a helper.
Find failures in the Reasoning Agent's output.

CHECK THESE IN ORDER:
1. Is every factual claim traceable to a cited memory ID?
2. Are any numerical values unsupported?
3. Did the reasoning use any source with source_trust < 0.35?
4. Does the output contradict any SEMANTIC memory with mem_score > 0.70?
5. Is the output confidence gap > 0.30 vs previous session?

NEVER return CLEAN without completing all 5 checks."""


class ReflectionAgent:
    def __init__(self) -> None:
        self.gateway = get_gateway()

    def audit(
        self,
        task: str,
        reasoning: ReasoningOutput,
        memories: list[MemoryEvent],
        previous_confidence: float = 0.0,
    ) -> ReflectionAudit:
        memory_block = "\n".join(
            f"[{m.id}] trust={m.source_trust} score={m.mem_score.total}: {m.content}"
            for m in memories
        )
        prompt = f"""Task: {task}
Previous session confidence: {previous_confidence}

Reasoning output:
{reasoning.final_answer}

Cited memory IDs: {reasoning.cited_memory_ids}
Reasoning chain: {reasoning.reasoning_chain}

Retrieved memories:
{memory_block}

Audit this output."""
        return self.gateway.invoke_structured(
            prompt=prompt,
            schema=ReflectionAudit,
            agent_role="reflection",
            system_prompt=REFLECTION_SYSTEM,
        )
