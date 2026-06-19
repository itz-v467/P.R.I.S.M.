from __future__ import annotations

from prism.core.client import get_gateway
from prism.models.schemas import ClassificationResult

CLASSIFIER_FEW_SHOT = """
Examples:
- "User corrected the DCF valuation" → FAILURE
- "EV market India: Ather, Ola Electric" → SEMANTIC
- "Always use hybrid retrieval before financial analysis" → PROCEDURAL
- "User asked for Tesla analysis on June 7" → EPISODIC
- "SEBI EV incentive data valid until Q4 2026" → TEMPORAL
"""


class MemoryClassifier:
    def __init__(self) -> None:
        self.gateway = get_gateway()

    def classify(self, content: str) -> ClassificationResult:
        prompt = f"""Classify this interaction into a memory type.
{CLASSIFIER_FEW_SHOT}

Input: {content}"""
        return self.gateway.invoke_structured(
            prompt=prompt,
            schema=ClassificationResult,
            agent_role="classifier",
            system_prompt="Classify memory type with confidence score.",
        )
