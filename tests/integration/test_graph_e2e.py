"""End-to-end smoke tests for PRISM graph."""

import os

import pytest

os.environ["PRISM_MOCK_LLM"] = "true"

from prism.graph.state_machine import invoke_graph
from prism.models.enums import VerdictType


@pytest.fixture(autouse=True)
def mock_llm():
    os.environ["PRISM_MOCK_LLM"] = "true"
    yield


def test_graph_invoke_completes():
    result = invoke_graph(
        task="Summarise the key players in the Indian EV market",
        session_id="test_001",
    )
    assert result.final_output is not None
    assert len(result.final_output) > 0
    assert result.confidence > 0
    assert result.reflection_audit is not None
    assert result.reflection_audit.verdict == VerdictType.CLEAN


def test_graph_retrieves_memories():
    result = invoke_graph(
        task="What is the Indian EV market size?",
        session_id="test_002",
    )
    assert len(result.retrieved_memories) > 0
