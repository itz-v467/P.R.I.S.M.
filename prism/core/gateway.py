from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import TypeVar

from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from prism.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

AGENT_PROVIDER_MAP = {
    "planner": ("anthropic", "openai"),
    "reasoning": ("anthropic", "openai"),
    "reflection": ("anthropic", "openai"),
    "classifier": ("openai", "google"),
    "curator": ("google", "anthropic"),
}

OLLAMA_PROVIDER_MAP = {
    "planner": ("ollama",),
    "reasoning": ("ollama",),
    "reflection": ("ollama",),
    "classifier": ("ollama",),
    "curator": ("ollama",),
}


def get_agent_provider_map(settings: Settings) -> dict[str, tuple[str, ...]]:
    if settings.prism_use_ollama:
        return OLLAMA_PROVIDER_MAP
    return AGENT_PROVIDER_MAP


class LLMGateway:
    """Multi-LLM router with structured output and mock mode."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._total_cost_usd = 0.0
        self._mock_call_counts: dict[str, int] = defaultdict(int)

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    def _provider_available(self, provider: str) -> bool:
        if self.settings.prism_mock_llm:
            return True
        if provider == "ollama":
            return self.settings.prism_use_ollama
        keys = {
            "anthropic": self.settings.anthropic_api_key,
            "openai": self.settings.openai_api_key,
            "google": self.settings.google_api_key,
        }
        return bool(keys.get(provider, ""))

    def _ollama_client(self):
        from openai import OpenAI

        base = self.settings.ollama_base_url.rstrip("/")
        return OpenAI(base_url=f"{base}/v1", api_key="ollama")

    def _mock_response(self, schema: type[T], agent_role: str, prompt: str) -> T:
        """Return canned structured responses for dev without API keys."""
        from prism.models.enums import FailureType, MemoryType, VerdictType
        from prism.models.schemas import ClassificationResult, PlannerOutput, ReasoningOutput, ReflectionAudit

        if schema is PlannerOutput:
            task_hint = prompt[:200].lower()
            sub_tasks = ["analyse context", "synthesise answer"]
            if "ev" in task_hint or "market" in task_hint:
                sub_tasks = [
                    "identify key Indian EV players",
                    "retrieve funding and market data",
                    "assess regulatory environment",
                ]
            return schema(
                sub_tasks=sub_tasks,
                memory_types_needed=["SEMANTIC", "PROCEDURAL"],
                retrieval_strategy="hybrid",
                estimated_complexity="medium",
                requires_web_fallback=False,
            )
        if schema is ReasoningOutput:
            self._mock_call_counts["reasoning"] += 1
            if self.settings.prism_mock_self_heal and self._mock_call_counts["reasoning"] == 1:
                return schema(
                    reasoning_chain=[
                        "Thought: Use highest-similarity memory for market size.",
                        "Action: Cite blog source.",
                        "Observation: Blog reports $2B figure.",
                    ],
                    cited_memory_ids=["mem_ev_blog_03"],
                    final_answer=(
                        "The Indian EV market size was $2B in 2024 based on industry blog data."
                    ),
                    confidence=0.71,
                    low_confidence_flags=["mem_ev_blog_03 (low source trust)"],
                )
            return schema(
                reasoning_chain=[
                    "Thought: Review retrieved memories for relevant facts.",
                    "Action: Synthesise from cited memories.",
                    "Observation: Key players identified from SEMANTIC memories.",
                ],
                cited_memory_ids=["mem_ev_001", "mem_ev_002"],
                final_answer=(
                    "The Indian EV market features key players including Ather Energy, "
                    "Ola Electric, and Ultraviolette. Market size reached approximately "
                    "$4.5B in 2024 per reliable industry reports."
                ),
                confidence=0.82,
                low_confidence_flags=[],
            )
        if schema is ReflectionAudit:
            self._mock_call_counts["reflection"] += 1
            if self.settings.prism_mock_self_heal and self._mock_call_counts["reflection"] == 1:
                return schema(
                    verdict=VerdictType.FAILURE,
                    failure_type=FailureType.HALLUCINATION,
                    affected_memory_ids=["mem_ev_blog_03"],
                    affected_source_ids=["EV_blog_2022.html"],
                    confidence=0.89,
                    rewrite_required=True,
                    trust_penalty=0.35,
                    explanation=(
                        "Market size $2B contradicts SEMANTIC memory mem_ev_002 ($4.5B, score=0.85)"
                    ),
                )
            return schema(
                verdict=VerdictType.CLEAN,
                confidence=0.88,
                rewrite_required=False,
                trust_penalty=0.0,
                explanation="All factual claims traceable to cited memories.",
            )
        if schema is ClassificationResult:
            return schema(type=MemoryType.SEMANTIC, confidence=0.91)
        return schema.model_validate({})

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def invoke_structured(
        self,
        prompt: str,
        schema: type[T],
        agent_role: str,
        system_prompt: str = "",
    ) -> T:
        if self.settings.prism_mock_llm:
            return self._mock_response(schema, agent_role, prompt)

        providers = get_agent_provider_map(self.settings).get(agent_role, ("anthropic", "openai"))
        last_error: Exception | None = None

        for provider in providers:
            if not self._provider_available(provider):
                continue
            try:
                return self._invoke_provider(provider, prompt, schema, system_prompt, agent_role)
            except Exception as exc:
                logger.warning("Provider %s failed for %s: %s", provider, agent_role, exc)
                last_error = exc

        if last_error:
            raise last_error
        return self._mock_response(schema, agent_role, prompt)

    def _invoke_provider(
        self,
        provider: str,
        prompt: str,
        schema: type[T],
        system_prompt: str,
        agent_role: str,
    ) -> T:
        if provider == "anthropic":
            return self._invoke_anthropic(prompt, schema, system_prompt, agent_role)
        if provider == "openai":
            return self._invoke_openai(prompt, schema, system_prompt, agent_role)
        if provider == "google":
            return self._invoke_google(prompt, schema, system_prompt, agent_role)
        if provider == "ollama":
            return self._invoke_ollama(prompt, schema, system_prompt, agent_role)
        raise ValueError(f"Unknown provider: {provider}")

    def _invoke_anthropic(self, prompt: str, schema: type[T], system_prompt: str, role: str) -> T:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        model_map = {
            "planner": self.settings.planner_model,
            "reasoning": self.settings.reasoning_model,
            "reflection": self.settings.reflection_model,
        }
        model = model_map.get(role, self.settings.planner_model)
        message = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system_prompt or "Respond with valid JSON matching the requested schema.",
            messages=[{"role": "user", "content": f"{prompt}\n\nRespond as JSON:\n{schema.model_json_schema()}"}],
        )
        text = message.content[0].text
        self._total_cost_usd += 0.002
        return schema.model_validate(json.loads(self._extract_json(text)))

    def _invoke_openai(self, prompt: str, schema: type[T], system_prompt: str, role: str) -> T:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        model = self.settings.classifier_model if role == "classifier" else "gpt-4o"
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt or "Respond with valid JSON."},
                {"role": "user", "content": f"{prompt}\n\nJSON schema:\n{schema.model_json_schema()}"},
            ],
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or "{}"
        self._total_cost_usd += 0.001
        return schema.model_validate(json.loads(text))

    def _invoke_google(self, prompt: str, schema: type[T], system_prompt: str, role: str) -> T:
        import google.generativeai as genai

        genai.configure(api_key=self.settings.google_api_key)
        model = genai.GenerativeModel(self.settings.curator_model)
        full_prompt = f"{system_prompt}\n\n{prompt}\n\nRespond as JSON:\n{schema.model_json_schema()}"
        response = model.generate_content(full_prompt)
        text = response.text or "{}"
        self._total_cost_usd += 0.001
        return schema.model_validate(json.loads(self._extract_json(text)))

    def _invoke_ollama(self, prompt: str, schema: type[T], system_prompt: str, role: str) -> T:
        client = self._ollama_client()
        response = client.chat.completions.create(
            model=self.settings.ollama_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt or "Respond with valid JSON matching the requested schema.",
                },
                {
                    "role": "user",
                    "content": f"{prompt}\n\nRespond as JSON:\n{schema.model_json_schema()}",
                },
            ],
        )
        text = response.choices[0].message.content or "{}"
        return schema.model_validate(json.loads(self._extract_json(text)))

    @staticmethod
    def _extract_json(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [ln for ln in lines if not ln.strip().startswith("```")]
            text = "\n".join(lines)
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return text

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings — mock uses simple hash-based vectors."""
        if self.settings.prism_mock_llm:
            return [self._mock_embedding(t) for t in texts]
        if self.settings.prism_use_ollama:
            client = self._ollama_client()
            response = client.embeddings.create(
                model=self.settings.ollama_embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        if not self.settings.openai_api_key:
            return [self._mock_embedding(t) for t in texts]
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.embeddings.create(model=self.settings.embedding_model, input=texts)
        self._total_cost_usd += 0.0001 * len(texts)
        return [item.embedding for item in response.data]

    @staticmethod
    def _mock_embedding(text: str, dim: int = 128) -> list[float]:
        import hashlib
        import struct

        h = hashlib.sha256(text.encode()).digest()
        vec = []
        for i in range(dim):
            chunk = h[i % len(h) : (i % len(h)) + 4]
            if len(chunk) < 4:
                chunk = chunk + h[: 4 - len(chunk)]
            val = struct.unpack("f", chunk[:4])[0]
            vec.append(val)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def reset_mock_state(self) -> None:
        self._mock_call_counts.clear()
        self._total_cost_usd = 0.0
