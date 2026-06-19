from __future__ import annotations

from prism.core.client import get_gateway
from prism.models.schemas import PlannerOutput

PLANNER_SYSTEM = """You are PRISM's Planner Agent.
Your job: decompose the task and specify what memory types are needed.
Never answer the task yourself.
Always specify at least one memory type.
For financial/medical/legal tasks: always include FAILURE in memory_types_needed."""


class PlannerAgent:
    def __init__(self) -> None:
        self.gateway = get_gateway()

    def plan(self, task: str) -> PlannerOutput:
        prompt = f"Decompose this task and select memory retrieval strategy:\n\nTask: {task}"
        return self.gateway.invoke_structured(
            prompt=prompt,
            schema=PlannerOutput,
            agent_role="planner",
            system_prompt=PLANNER_SYSTEM,
        )
