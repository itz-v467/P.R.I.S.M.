from __future__ import annotations

from prism.core.client import get_gateway
from prism.models.schemas import ClassificationResult, MemoryEvent, ReasoningOutput

REASONING_SYSTEM = """You are PRISM's Reasoning Agent.
Generate answers using ONLY the provided memories.
Use ReAct format: Thought → Action → Observation → repeat → Final Answer.
Every factual claim must cite a memory ID.
If a memory has mem_score total < 0.40, flag it as low-confidence.
Never fabricate data not present in the retrieved memories."""


class ReasoningAgent:
    def __init__(self) -> None:
        self.gateway = get_gateway()

    def reason(self, task: str, memories: list[MemoryEvent]) -> ReasoningOutput:
        memory_block = "\n".join(
            f"[{m.id}] ({m.memory_type.value}, score={m.mem_score.total}): {m.content}"
            for m in memories
        )
        prompt = f"""Task: {task}

Retrieved memories:
{memory_block}

Synthesise an answer citing memory IDs."""
        return self.gateway.invoke_structured(
            prompt=prompt,
            schema=ReasoningOutput,
            agent_role="reasoning",
            system_prompt=REASONING_SYSTEM,
        )
