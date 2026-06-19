# PRISM
## Persistent Reasoning with Intelligent Self-healing Memory

> An autonomous cognitive memory system for long-horizon AI agents that classifies, scores, retrieves, reflects, and self-heals — without human intervention.

> **New to PRISM?** Read [GUIDE.md](GUIDE.md) first — plain-English explanation of how everything works, what each file does, and how to run it for free.

---

## What is PRISM?

PRISM is not a chatbot. It is not a RAG wrapper. It is a **cognitive memory operating system** for AI agents.

Traditional AI agents are stateless — every session starts at zero. PRISM gives agents a persistent, evolving, self-correcting memory layer that:

- **Classifies** every interaction into typed memory (Episodic, Semantic, Procedural, Failure, Temporal)
- **Scores** every memory dynamically using the MemScore formula
- **Retrieves** using trust-weighted adaptive search — not just cosine similarity
- **Reflects** on every output to detect hallucinations and retrieval failures
- **Heals** autonomously — rewrites retrieval weights when failures are detected

---

## The Core Problem PRISM Solves

```
Traditional RAG:
  Query → Embed → Similarity Search → Top-K Chunks → LLM → Answer → FORGOTTEN

PRISM:
  Query → Classify → Score → Trust-Weighted Retrieval → Reasoning → Reflection
       ↑                                                                    |
       └──────────── Self-Healing Loop (if failure detected) ──────────────┘
```

---

## Project Structure

```
prism/
├── README.md                  ← You are here
├── GUIDE.md                   ← Start here if you're new (beginner guide)
├── ARCHITECTURE.md            ← Full system design
├── BUSINESS_LOGIC.md          ← Layer-by-layer business logic
├── MEMSCORE.md                ← MemScore formula deep dive
├── AGENTS.md                  ← All 5 agents documented
├── SELF_HEALING.md            ← Self-healing loop explained
├── SETUP.md                   ← Installation & quickstart
├── API.md                     ← API reference
│
├── prism/                     ← Core Python package
│   ├── __init__.py
│   ├── core/
│   │   ├── gateway.py         ← Multi-LLM router (Claude/GPT-4o/Gemini)
│   │   ├── client.py          ← Async API client with retry + cost tracking
│   │   └── config.py          ← Environment config
│   │
│   ├── models/
│   │   ├── schemas.py         ← Pydantic models (MemoryEvent, MemScore, etc.)
│   │   └── enums.py           ← MemoryType, FailureType, VerdictType
│   │
│   ├── memory/
│   │   ├── classifier.py      ← Memory type classification agent
│   │   ├── scorer.py          ← MemScore calculation engine
│   │   ├── store.py           ← Unified memory store interface
│   │   └── curator.py         ← Memory compression + archival
│   │
│   ├── retrieval/
│   │   ├── adaptive.py        ← Trust-weighted adaptive retrieval engine
│   │   ├── hybrid.py          ← BM25 + dense hybrid search
│   │   └── reranker.py        ← MemScore-based re-ranking
│   │
│   ├── agents/
│   │   ├── planner.py         ← Task decomposition agent
│   │   ├── reasoning.py       ← CoT/ReAct synthesis agent
│   │   ├── reflection.py      ← Hallucination + failure detection agent
│   │   └── trust_evaluator.py ← Failure verdict arbitration agent
│   │
│   ├── graph/
│   │   ├── state_machine.py   ← LangGraph StateGraph (main orchestrator)
│   │   ├── nodes.py           ← All graph node functions
│   │   ├── edges.py           ← Conditional routing logic
│   │   └── checkpointer.py    ← PostgreSQL state persistence
│   │
│   ├── storage/
│   │   ├── vector_store.py    ← Pinecone/Qdrant interface
│   │   ├── graph_store.py     ← Neo4j memory graph
│   │   └── sql_store.py       ← PostgreSQL metadata + logs
│   │
│   ├── security/
│   │   ├── pii_masking.py     ← Presidio PII detection + masking
│   │   └── guardrails.py      ← Curator + Reflection guardrails
│   │
│   └── api/
│       ├── main.py            ← FastAPI application
│       ├── routes.py          ← API endpoints
│       └── streaming.py       ← SSE streaming responses
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── golden_set/
│
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── .env.example
```

---

## Quick Start

```bash
git clone https://github.com/your-org/prism
cd prism
cp .env.example .env        # Add your API keys
docker-compose up -d        # Start Pinecone, Neo4j, PostgreSQL, Redis
pip install -e .
python -m prism.api.main    # Start the API server
```

---

## The 5 Agents at a Glance

| Agent | Role | Triggered by |
|-------|------|-------------|
| **Planner** | Decomposes task, selects memory strategy | Every new user task |
| **Retrieval** | Trust-weighted adaptive search | After planning |
| **Reasoning** | CoT/ReAct synthesis over retrieved memories | After retrieval |
| **Reflection** | Audits output for hallucinations + failures | After every generation |
| **Curator** | Compresses, merges, archives, rewrites scores | Async every 24h |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM APIs | Claude (Anthropic), GPT-4o (OpenAI), Gemini (Google) |
| Agent Framework | LangGraph, LangChain |
| Vector Store | Pinecone / Qdrant |
| Graph Store | Neo4j |
| Relational Store | PostgreSQL |
| Cache | Redis |
| API | FastAPI |
| Observability | LangSmith, MLflow, Prometheus |
| Security | Presidio, Guardrails AI |
| Deployment | Docker, GitHub Actions |

---

## Research Contribution

PRISM's novelty lies in three combined mechanisms no production system currently implements together:

1. **Typed memory classification** — 5 memory types with different decay rates and retrieval priorities
2. **MemScore formula** — dynamic composite scoring that governs retrieval ranking and memory lifecycle
3. **Autonomous self-healing loop** — Reflection Agent detects failures and rewrites retrieval weights without human intervention

---

*PRISM — the right memory, retrieved at the right moment, corrected by its own experience.*
