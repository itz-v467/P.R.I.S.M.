"""Unit tests for Ollama routing in LLMGateway."""

from unittest.mock import MagicMock, patch

from prism.core.config import Settings
from prism.core.gateway import LLMGateway, get_agent_provider_map
from prism.models.schemas import PlannerOutput


def _ollama_settings(**overrides) -> Settings:
    base = {
        "prism_use_ollama": True,
        "prism_mock_llm": False,
        "anthropic_api_key": "",
        "openai_api_key": "",
        "google_api_key": "",
    }
    base.update(overrides)
    return Settings(**base)


def test_provider_map_switches_to_ollama():
    provider_map = get_agent_provider_map(_ollama_settings())
    assert all(providers == ("ollama",) for providers in provider_map.values())


def test_provider_map_defaults_to_cloud():
    provider_map = get_agent_provider_map(Settings(prism_use_ollama=False))
    assert provider_map["planner"] == ("anthropic", "openai")


def test_ollama_available_without_api_keys():
    gateway = LLMGateway(_ollama_settings())
    assert gateway._provider_available("ollama") is True
    assert gateway._provider_available("anthropic") is False


@patch("prism.core.gateway.LLMGateway._ollama_client")
def test_invoke_structured_uses_ollama(mock_client_factory):
    mock_client = MagicMock()
    mock_client_factory.return_value = mock_client
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content=(
                        '{"sub_tasks": ["task a"], "memory_types_needed": ["SEMANTIC"], '
                        '"retrieval_strategy": "hybrid", "estimated_complexity": "low", '
                        '"requires_web_fallback": false}'
                    )
                )
            )
        ]
    )

    gateway = LLMGateway(_ollama_settings())
    result = gateway.invoke_structured(
        prompt="Plan a task",
        schema=PlannerOutput,
        agent_role="planner",
        system_prompt="You are a planner.",
    )

    assert isinstance(result, PlannerOutput)
    assert result.sub_tasks == ["task a"]
    mock_client.chat.completions.create.assert_called_once()
    assert mock_client.chat.completions.create.call_args.kwargs["model"] == "llama3.2"


@patch("prism.core.gateway.LLMGateway._ollama_client")
def test_embed_uses_ollama(mock_client_factory):
    mock_client = MagicMock()
    mock_client_factory.return_value = mock_client
    mock_client.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1, 0.2, 0.3])]
    )

    gateway = LLMGateway(_ollama_settings())
    vectors = gateway.embed(["hello world"])

    assert vectors == [[0.1, 0.2, 0.3]]
    mock_client.embeddings.create.assert_called_once_with(
        model="nomic-embed-text",
        input=["hello world"],
    )
