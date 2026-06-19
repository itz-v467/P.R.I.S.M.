# PRISM — Master Beginner Guide

> **Who is this for?** Anyone new to PRISM who wants to understand what it does, how it works, what each file is for, and how to run it — without needing a PhD in AI systems.

---

## Table of Contents

1. [Start Here — What Is PRISM?](#1-start-here--what-is-prism)
2. [The Big Confusion — PRISM vs LLM APIs](#2-the-big-confusion--prism-vs-llm-apis)
3. [How One Request Works (Step by Step)](#3-how-one-request-works-step-by-step)
4. [Memory Types and MemScore (Simplified)](#4-memory-types-and-memscore-simplified)
5. [How to Build and Run](#5-how-to-build-and-run)
6. [Configuration Cheat Sheet](#6-configuration-cheatsheet)
7. [File and Folder Map](#7-file-and-folder-map)
8. [API Overview](#8-api-overview)
9. [FAQ](#9-faq)
10. [Where to Go Next](#10-where-to-go-next)

---

## 1. Start Here — What Is PRISM?

**PRISM** stands for **Persistent Reasoning with Intelligent Self-healing Memory**.

### Plain English

PRISM is **not a chatbot**. It is **not a simple RAG (retrieval) wrapper**.

PRISM is a **memory operating system for AI agents** — a layer that sits behind an AI and gives it:

- A **notebook** that persists across sessions
- A way to **rank** which memories matter most
- A way to **catch its own mistakes** and try again
- A way to **clean up** old memories over time

### Simple Analogy

| Normal AI (ChatGPT-style) | PRISM-powered AI |
|---------------------------|------------------|
| Forgets everything when the session ends | Remembers across sessions |
| Answers from whatever the model knows | Answers from **stored memories** it retrieves |
| No self-checking | Audits its own answer before returning it |
| Same mistake twice | Learns from **failure memories** and avoids bad sources |

Think of it like this:

- **Normal AI** = a smart person with amnesia every morning
- **PRISM** = that same person keeping a notebook, grading sources, and correcting wrong notes automatically

### What PRISM Does (5 Core Capabilities)

| Capability | What it means |
|------------|---------------|
| **Classify** | Labels each piece of knowledge by type (fact, procedure, failure, etc.) |
| **Score** | Ranks every memory with a dynamic **MemScore** (usefulness + trust + recency) |
| **Retrieve** | Searches memory using trust-weighted hybrid search — not just "similar text" |
| **Reflect** | Audits every answer for hallucinations, bad sources, and contradictions |
| **Heal** | When reflection finds a problem, re-searches memory and tries again |

### Traditional RAG vs PRISM

**Traditional RAG (Retrieval-Augmented Generation):**

```
Your question
    → Convert to numbers (embedding)
    → Find similar text chunks
    → Send chunks + question to LLM
    → Get answer
    → Forget everything
```

**PRISM:**

```
Your question
    → Plan (break into sub-tasks)
    → Classify + score + retrieve memories (trust-weighted)
    → Reason over memories only
    → Reflect (audit the answer)
    → Heal if needed (re-retrieve, penalise bad sources)
    → Store what was learned
    → Curator cleans up old memories (background)
```

The loop at the bottom is what makes PRISM different — it **self-corrects** without a human fixing every mistake.

---

## 2. The Big Confusion — PRISM vs LLM APIs

This is the question most beginners ask: *"If PRISM already plans, retrieves, reasons, reflects, and heals — why do I need LLM APIs?"*

### Short Answer

| Layer | Role |
|-------|------|
| **PRISM** | The **system** — orchestration, memory store, scoring, trust, healing loops |
| **LLM APIs** | The **engines** — external AI services that power individual "thinking" steps |

PRISM tells **when** and **what** to do. LLMs do the **language reasoning** inside some of those steps.

You do **not** need three LLM providers. That is a **design choice in this repo**, not a requirement.

### What Each LLM Provider Does in This Codebase

| Provider | Used for | File |
|----------|----------|------|
| **Anthropic (Claude)** | Planner, reasoning, reflection | `prism/core/gateway.py` |
| **OpenAI** | Embeddings, classifier | `prism/core/gateway.py` |
| **Google (Gemini)** | Curator (memory cleanup) | `prism/core/gateway.py` |

The mapping is defined in `AGENT_PROVIDER_MAP` inside `prism/core/gateway.py`:

```python
AGENT_PROVIDER_MAP = {
    "planner": ("anthropic", "openai"),
    "reasoning": ("anthropic", "openai"),
    "reflection": ("anthropic", "openai"),
    "classifier": ("openai", "google"),
    "curator": ("google", "anthropic"),
}
```

If one provider fails, PRISM tries the next. If all fail (or mock mode is on), it uses **canned mock responses**.

### PRISM vs LLMs — Visual

```mermaid
flowchart LR
    subgraph prism [PRISM orchestration]
        Plan[Plan]
        Retrieve[Retrieve]
        Reason[Reason]
        Reflect[Reflect]
        Heal[Heal]
    end
    subgraph llm [LLM APIs optional engines]
        Claude[Anthropic]
        OpenAI[OpenAI]
        Gemini[Google]
    end
    Plan --> Claude
    Reason --> Claude
    Reflect --> Claude
    Retrieve --> OpenAI
    Heal --> prism
```

The **Heal** step is pure PRISM logic (penalise sources, re-retrieve) — it does not call an LLM directly.

### What Do You Actually Need?

| Goal | What you need |
|------|---------------|
| **Learn / build / test for free** | `PRISM_MOCK_LLM=true` — no API keys, no cost |
| **Production with one provider** | One real API key (e.g. only OpenAI or only Gemini) — would need code changes to route all agents through it |
| **Production as shipped** | Three API keys (optional optimization: best model per job) |

### Mock Mode vs Real APIs

| | Mock mode (`PRISM_MOCK_LLM=true`) | Real APIs |
|--|-----------------------------------|-----------|
| Pipeline runs? | Yes — full graph executes | Yes |
| Memory store works? | Yes | Yes |
| Retrieval works? | Yes (hash-based fake embeddings) | Yes (real OpenAI embeddings) |
| Answers | Canned sample responses | Real LLM-generated |
| Cost | Free | Pay per API call |

**Mock mode runs the same PRISM architecture.** Only the "brain" steps use fake text instead of real LLM calls.

---

## 3. How One Request Works (Step by Step)

When you call `POST /agent/run`, here is the exact path through the code.

### Entry Point

1. **HTTP request** hits `prism/api/routes.py` → `agent_run()`
2. That calls `invoke_graph()` in `prism/graph/state_machine.py`
3. LangGraph runs nodes defined in `prism/graph/nodes.py`

### Full Pipeline Diagram

```mermaid
flowchart TD
    start([User task]) --> planner[Planner]
    planner --> memory[Retrieve memories]
    memory --> confidence[Confidence check]
    confidence -->|low confidence re-retrieve| memory
    confidence -->|proceed| reasoning[Reasoning]
    confidence -->|too low| finalize[End with message]
    reasoning --> reflection[Reflection]
    reflection -->|clean| curator[Curator]
    reflection -->|failure| trust[Trust evaluator]
    trust -->|rewrite required| heal[Heal and re-retrieve]
    heal --> memory
    trust -->|no rewrite| curator
    reflection -->|max heals reached| finalize
    curator --> done([Final answer])
    finalize --> done
```

### Step-by-Step Breakdown

| Step | Node name | What happens | Key file(s) | State fields written |
|------|-----------|--------------|-------------|----------------------|
| 1 | `planner` | Breaks your task into sub-tasks, picks memory types and retrieval strategy | `prism/agents/planner.py`, `prism/graph/nodes.py` | `sub_tasks`, `retrieval_strategy`, `memory_types_needed`, `requires_web_fallback` |
| 2 | `memory` | Searches memory store using hybrid + trust-weighted retrieval; classifies the task | `prism/retrieval/adaptive.py`, `prism/memory/classifier.py`, `prism/graph/nodes.py` | `retrieved_memories`, `classified_type` |
| 3 | `confidence_check` | Decides: proceed, re-retrieve, or ask user (insufficient confidence) | `prism/agents/confidence_estimator.py`, `prism/graph/nodes.py` | `confidence_result`, `confidence_reretrieve_count` |
| 4 | `reasoning` | Builds answer using **only** retrieved memories (CoT/ReAct style) | `prism/agents/reasoning.py`, `prism/graph/nodes.py` | `reasoning_chain`, `reasoning_output`, `cited_memory_ids`, `confidence`, `cost_usd` |
| 5 | `reflection` | Audits answer: hallucinations, unsupported numbers, low-trust sources, contradictions | `prism/agents/reflection.py`, `prism/graph/nodes.py` | `reflection_audit` |
| 6 | `trust_evaluator` | (Only on FAILURE) Arbitrates whether to apply trust penalties — reduces false positives | `prism/agents/trust_evaluator.py`, `prism/graph/nodes.py` | Updated `reflection_audit` |
| 7 | `heal` | (Only if rewrite required) Penalises bad sources, stores FAILURE memory, loops back to retrieval | `prism/graph/nodes.py`, `prism/graph/edges.py` | `heal_count`, `heal_context`, `healed_sources`, `memory_updates` |
| 8 | `curator` | Finalises output, optionally stores session memory, runs light curation | `prism/memory/curator.py`, `prism/graph/nodes.py` | `final_output`, `memories_created`, `pending_human_review` |
| 9 | `finalize` | Early exit when confidence too low or max heal cycles reached | `prism/graph/nodes.py` | `final_output` |

All of these read and write a shared object called **`PRISMState`** defined in `prism/models/schemas.py`. Agents never talk to each other directly — they only pass state through the graph.

### Routing Logic (Who Goes Where Next)

Routing is in `prism/graph/edges.py` and `prism/graph/state_machine.py`:

| After node | Condition | Next node |
|------------|-----------|-----------|
| `confidence_check` | `RE_RETRIEVE` and count &lt; 2 | `memory` (try again) |
| `confidence_check` | `ASK_USER` | `finalize` |
| `confidence_check` | `PROCEED` (or default) | `reasoning` |
| `reflection` | Verdict = CLEAN | `curator` |
| `reflection` | Verdict = FAILURE and `heal_count` &lt; max | `trust_evaluator` |
| `reflection` | Verdict = FAILURE and max heals reached | `finalize` |
| `trust_evaluator` | `rewrite_required` = true | `heal` → `memory` |
| `trust_evaluator` | otherwise | `curator` |
| `curator` | needs human approval | END (interrupt) |
| `curator` | normal | END |

Max heal cycles defaults to **3** (`MAX_HEAL_CYCLES` in `.env`).

### The 5 "Agents" and Where They Live

| Agent | Responsibility | Python location |
|-------|----------------|-----------------|
| **Planner** | Task decomposition | `prism/agents/planner.py` |
| **Retrieval** | Trust-weighted search | `prism/retrieval/adaptive.py` (not under `agents/`) |
| **Reasoning** | Answer synthesis | `prism/agents/reasoning.py` |
| **Reflection** | Output audit | `prism/agents/reflection.py` |
| **Curator** | Memory lifecycle | `prism/memory/curator.py` |

Extra nodes not in the original 5-agent doc:

| Node | Role | File |
|------|------|------|
| **Confidence estimator** | Pre-reasoning gate | `prism/agents/confidence_estimator.py` |
| **Trust evaluator** | Failure arbitration | `prism/agents/trust_evaluator.py` |

---

## 4. Memory Types and MemScore (Simplified)

### Five Memory Types

Defined in `prism/models/enums.py`:

| Type | Plain English | Example |
|------|---------------|---------|
| **EPISODIC** | Something that happened in a session | "User asked about EV market on 2024-03-15" |
| **SEMANTIC** | A stable fact | "Indian EV market reached ~$4.5B in 2024" |
| **PROCEDURAL** | How to do something | "To run PRISM locally, set PRISM_MOCK_LLM=true" |
| **FAILURE** | A mistake to avoid | "Source X reported wrong market size — penalised" |
| **TEMPORAL** | Time-sensitive information | "Q3 earnings report expires after 90 days" |

Each type has a different **decay rate** — FAILURE memories never decay (so the system keeps learning from mistakes).

### MemScore (Plain English)

Every memory gets a **MemScore** — a number from 0 to 1 that answers: *"How useful is this memory right now?"*

MemScore combines:

- **Relevance** — how related to the current query
- **Source trust** — how reliable the source is
- **Recency** — newer memories score higher (except FAILURE)
- **Usefulness** — how often this memory helped before

Higher MemScore = retrieved first. Very low MemScore = archived by the Curator.

For the full formula, see [MEMSCORE.md](MEMSCORE.md).

### Self-Healing (One Paragraph)

When Reflection returns **FAILURE**, PRISM:

1. Trust Evaluator confirms the failure is real (not a false alarm)
2. Bad sources get a **trust penalty**
3. A **FAILURE** memory is stored
4. Retrieval runs again **excluding** penalised sources
5. Reasoning tries again with better memories

Full detail: [SELF_HEALING.md](SELF_HEALING.md).

---

## 5. How to Build and Run

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.11+ |
| pip | latest |
| Docker | 24+ (optional, for full stack) |

### Track A — Free Local Dev (Recommended First)

No Docker. No paid API keys. Full pipeline with mock responses.

**1. Install**

```powershell
cd C:\Users\vroy4\Downloads\PRISM_Project
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

**2. Configure (optional)**

Copy `.env.example` to `.env` if you have not already. For free dev you do **not** need real API keys.

**3. Start server with mock mode**

```powershell
$env:PRISM_MOCK_LLM = "true"
.venv\Scripts\python.exe -m prism.api.main
```

Or add to `.env` permanently:

```
PRISM_MOCK_LLM=true
```

**4. Open API docs**

Browser: **http://localhost:8000/docs**

**5. Health check**

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Expected: `"status": "healthy"`, `"mock_mode": true`

**6. Run your first agent task**

```powershell
$body = @{
  task = "What are the key players in the Indian EV market?"
  session_id = "demo_001"
  stream = $false
} | ConvertTo-Json

Invoke-RestMethod -Method POST -Uri http://localhost:8000/agent/run -Body $body -ContentType "application/json"
```

**What happens under the hood (Track A):**

- Storage: in-memory vectors + SQLite at `./prism_data/prism.db`
- Sample memories seeded on startup (`prism/storage/vector_store.py`)
- No Neo4j, Redis, or Qdrant required

### Track A2 — Local Open-Source LLM (Ollama)

Run PRISM with **real** LLM responses using free, local open-source models. No cloud API keys.

**1. Install Ollama**

Download from [ollama.com](https://ollama.com), then pull the models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

**2. Configure `.env`**

```env
PRISM_USE_OLLAMA=true
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

Do **not** set `PRISM_MOCK_LLM=true` when using Ollama — you want real model output.

**3. Start the server**

```powershell
.venv\Scripts\python.exe -m prism.api.main
```

**4. Verify**

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Expected: `"llm_backend": "ollama"`, `"ollama_mode": true`

**Notes:**

- All five agents (planner, reasoning, reflection, classifier, curator) route through Ollama.
- Smaller models (e.g. `llama3.2`) may produce imperfect JSON — PRISM extracts JSON from the response automatically.
- For better quality, try `mistral`, `qwen2.5`, or `llama3.1:8b` via `OLLAMA_MODEL`.

### Track B — Full Stack (Optional)

For production-like setup with real databases and real LLM APIs.

**1. Start infrastructure**

```bash
docker-compose up -d
```

**2. Add real API keys to `.env`**

See [Configuration Cheat Sheet](#6-configuration-cheat-sheet) below.

**3. Disable mock mode**

```powershell
Remove-Item Env:PRISM_MOCK_LLM -ErrorAction SilentlyContinue
.venv\Scripts\python.exe -m prism.api.main
```

**4. Optional background curator worker**

```bash
python -m prism.worker
```

Full install details: [SETUP.md](SETUP.md).

### Run Tests

```powershell
.venv\Scripts\pytest tests/ -v
```

With self-healing mock scenario:

```powershell
$env:PRISM_MOCK_SELF_HEAL = "true"
.venv\Scripts\pytest tests/integration/test_self_healing_e2e.py -v
```

### Run Without the Server (Python only)

```python
from prism.graph.state_machine import invoke_graph

result = invoke_graph(
    task="What are key Indian EV players?",
    session_id="test_001",
)

print(result.final_output)
print(f"Confidence: {result.confidence}")
print(f"Memories retrieved: {len(result.retrieved_memories)}")
print(f"Heal cycles: {result.heal_count}")
```

Set `PRISM_MOCK_LLM=true` in your environment before running.

---

## 6. Configuration Cheat Sheet

All settings load from `.env` via `prism/core/config.py`.

### Essential Variables

| Variable | What it controls | Beginner note |
|----------|------------------|---------------|
| `PRISM_MOCK_LLM` | Use fake LLM responses | Set `true` for free local dev |
| `PRISM_USE_OLLAMA` | Route all agents through local Ollama | Set `true` for open-source local LLM |
| `OLLAMA_BASE_URL` | Ollama server URL | Default: `http://localhost:11434` |
| `OLLAMA_MODEL` | Chat model for all agents | Default: `llama3.2` |
| `OLLAMA_EMBEDDING_MODEL` | Embedding model | Default: `nomic-embed-text` |
| `PRISM_MOCK_SELF_HEAL` | Simulate a healing failure on first reasoning pass | For testing only |
| `STORAGE_BACKEND` | `memory` / `postgres` / `qdrant` | Default `memory` is fine for dev |
| `OPENAI_API_KEY` | Embeddings + classifier | Not needed in mock mode |
| `ANTHROPIC_API_KEY` | Planner, reasoning, reflection | Not needed in mock mode |
| `GOOGLE_API_KEY` | Curator | Not needed in mock mode |
| `MAX_HEAL_CYCLES` | Max self-healing retries | Default: 3 |
| `ENABLE_WEB_FALLBACK` | Web search when memory insufficient | Default: false |

### LLM Model Names (Optional)

| Variable | Default |
|----------|---------|
| `PLANNER_MODEL` | claude-sonnet-4-20250514 |
| `REASONING_MODEL` | claude-sonnet-4-20250514 |
| `REFLECTION_MODEL` | claude-sonnet-4-20250514 |
| `CLASSIFIER_MODEL` | gpt-4o-mini |
| `CURATOR_MODEL` | gemini-2.0-flash |
| `EMBEDDING_MODEL` | text-embedding-3-small |

### Common Mistakes

| Mistake | What happens | Fix |
|---------|--------------|-----|
| Placeholder keys + mock off | Startup fails on OpenAI embeddings (401) | Use `PRISM_MOCK_LLM=true` or add real keys |
| `$env:PRISM_MOCK_LLM = "false"` in PowerShell | Forces real API calls | Remove env var or set `true` |
| Real keys but no billing/credits | 429 quota or "balance too low" errors | Add billing or stay on mock mode |
| Multiple servers on port 8000 | Health check hits old instance | Stop old terminals (Ctrl+C), restart one server |

### Storage Backends

| `STORAGE_BACKEND` | What it uses |
|-------------------|--------------|
| `memory` (default) | In-process vector store + SQLite |
| `postgres` | PostgreSQL for metadata |
| `qdrant` | Qdrant vector database |

---

## 7. File and Folder Map

### `__init__.py` files

Each package folder (`prism/`, `api/`, `agents/`, etc.) has an `__init__.py` that marks it as a Python package. No logic — safe to ignore when learning.

### Root Documentation Files

| File | When to read it |
|------|-----------------|
| **GUIDE.md** | **Start here** — this document |
| [README.md](README.md) | Project overview and tech stack |
| [SETUP.md](SETUP.md) | Installation, Docker, dependencies |
| [AGENTS.md](AGENTS.md) | Deep dive on the 5 agents |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Full system design |
| [BUSINESS_LOGIC.md](BUSINESS_LOGIC.md) | Layer-by-layer logic |
| [MEMSCORE.md](MEMSCORE.md) | MemScore formula details |
| [SELF_HEALING.md](SELF_HEALING.md) | Self-healing loop details |
| [API.md](API.md) | Full API reference |

### `prism/` Package Overview

```
prism/
├── api/           HTTP server and REST endpoints
├── agents/        Planner, reasoning, reflection, trust, confidence
├── retrieval/     Search engine (Retrieval Agent lives here)
├── memory/        Store, score, classify, curate
├── graph/         LangGraph pipeline wiring
├── storage/       Vector, SQL, graph backends
├── core/          Config, LLM gateway, mock mode
├── security/      Sanitise, audit, PII masking
├── sdk/           Python client for v1 API
├── metrics/       Healing statistics
├── worker/        Background curator process
├── models/        Pydantic schemas and enums
└── config/        Domain trust YAML rules
```

### `prism/api/` — HTTP Layer

| File | Role | Read when… |
|------|------|------------|
| `main.py` | Entry point: `python -m prism.api.main` | Starting the server |
| `routes.py` | Core endpoints: `/agent/run`, `/memory/*`, `/health`, `/curator/run` | Calling the API |
| `streaming.py` | SSE streaming helpers | Building streaming clients |
| `routers/v1_memory.py` | SDK endpoints: `/v1/memory/remember`, `recall`, `forget` | Integrating external agents |
| `routers/metrics.py` | `/metrics/healing`, `/config/domain-trust`, `/audit/memory/{id}` | Monitoring healing |

### `prism/agents/` — Thinking Steps

| File | Role | Read when… |
|------|------|------------|
| `planner.py` | Decomposes task → sub-tasks + retrieval strategy | Understanding planning |
| `reasoning.py` | CoT/ReAct answer over retrieved memories | Understanding answer generation |
| `reflection.py` | Audits output → CLEAN or FAILURE | Understanding self-checking |
| `trust_evaluator.py` | Arbitrates reflection failures before penalties | Understanding false-positive prevention |
| `confidence_estimator.py` | Pre-reasoning gate: PROCEED / RE_RETRIEVE / ASK_USER | Understanding confidence routing |

### `prism/retrieval/` — Search Engine (Agent 2)

| File | Role | Read when… |
|------|------|------------|
| `adaptive.py` | Main pipeline: hybrid search → filter → rerank → optional web fallback | Understanding retrieval |
| `hybrid.py` | BM25 + dense vector fusion (RRF) | Understanding hybrid search |
| `reranker.py` | MemScore-weighted final ranking | Understanding re-ranking |
| `web_search.py` | Web fallback stub (Tavily if `TAVILY_API_KEY` set) | Enabling web search |

### `prism/memory/` — Memory Layer

| File | Role | Read when… |
|------|------|------------|
| `store.py` | **Central facade** — vector + SQL + graph + sanitise + audit | Understanding memory I/O |
| `classifier.py` | LLM few-shot → memory type label | Understanding classification |
| `scorer.py` | MemScore calculation and updates | Understanding scoring |
| `curator.py` | Merge, decay, archive, compress (7-step cycle) | Understanding memory cleanup |
| `domain_trust_resolver.py` | URL pattern → initial trust from YAML | Domain-specific trust rules |
| `trust_propagator.py` | Cascade trust penalties to related memories | Understanding trust propagation |

### `prism/graph/` — Pipeline Orchestration

| File | Role | Read when… |
|------|------|------------|
| `state_machine.py` | Builds LangGraph; `invoke_graph()` entry | Understanding the main loop |
| `nodes.py` | Wires agents + storage into graph nodes | Understanding what each step does |
| `edges.py` | Conditional routing (reflection, confidence, curator) | Understanding branching logic |
| `checkpointer.py` | Optional Postgres session persistence | Persisting graph state |

### `prism/storage/` — Data Backends

| File | Role | Read when… |
|------|------|------------|
| `vector_store.py` | In-memory default; factory; sample seed data | Default storage + startup seed |
| `qdrant_store.py` | Qdrant vector backend | Production vector search |
| `postgres_store.py` | Async Postgres tables | Production metadata |
| `sql_store.py` | Session stats, penalised sources (SQLite default) | Session/healing tracking |
| `graph_store.py` | In-memory relationship stub | Memory graph links |
| `audit_table.py` | Audit event model | Audit trail schema |

### `prism/core/` — Configuration and LLM Routing

| File | Role | Read when… |
|------|------|------------|
| `config.py` | All settings from `.env` | Environment configuration |
| `gateway.py` | Multi-provider LLM + embeddings + mock responses | LLM routing and mock mode |
| `client.py` | `get_gateway()` singleton | Accessing the LLM gateway |
| `reset.py` | Clear globals for tests | Writing tests |

### `prism/security/` — Safety Layer

| File | Role | Read when… |
|------|------|------------|
| `sanitiser.py` | Strip prompt-injection patterns on ingest | Memory security |
| `readonly_store.py` | Blocks writes during retrieval | Retrieval safety |
| `audit_logger.py` | Immutable audit trail for memory ops | Compliance / debugging |
| `pii_masking.py` | Mask PII before persisting session output | Privacy |
| `guardrails.py` | Curator/reflection guardrails | Safety limits |

### `prism/sdk/` — Python Client

| File | Role | Read when… |
|------|------|------------|
| `client.py` | `PRISMClient` — wraps v1 API + metrics | Building external integrations |
| `__init__.py` | Package exports | Importing the SDK |

### `prism/metrics/` — Observability

| File | Role | Read when… |
|------|------|------------|
| `healing_tracker.py` | Per-agent healing stats over time | Monitoring improvement |
| `models.py` | Metrics data models | Metrics schema |

### `prism/worker/` — Background Jobs

| File | Role | Read when… |
|------|------|------------|
| `__main__.py` | Runs Curator every `WORKER_INTERVAL_HOURS` | Scheduled memory cleanup |

### `prism/models/` — Data Structures

| File | Role | Read when… |
|------|------|------------|
| `schemas.py` | `PRISMState`, `MemoryEvent`, `MemScore`, API models | Understanding state shape |
| `enums.py` | `MemoryType`, `VerdictType`, `FailureType` | Understanding types |
| `confidence.py` | Confidence estimation models | Confidence routing |

### `prism/config/` — Static Config

| File | Role | Read when… |
|------|------|------------|
| `domain_trust.yaml` | Domain-specific URL trust rules (RBI, Reddit, etc.) | Tuning source trust |

### `tests/` — Integration Tests

| File | What it validates |
|------|-------------------|
| `conftest.py` | Shared fixtures (`scorer`, `sample_memory`) |
| `test_graph_e2e.py` | Full graph invoke completes; memories retrieved |
| `test_self_healing_e2e.py` | Bad source penalised; excluded on re-retrieval |
| `test_self_healing.py` | Additional healing scenarios |
| `test_confidence_estimator.py` | RE_RETRIEVE / PROCEED / ASK_USER routing |
| `test_domain_trust.py` | YAML trust rules applied on ingest |
| `test_trust_propagation.py` | Penalty cascades to related memories |
| `test_memory_security.py` | Audit log, sanitiser, read-only store |
| `test_sdk.py` | v1 remember/recall/forget endpoints |
| `test_healing_metrics.py` | Healing tracker status (LEARNING, etc.) |

### Planned vs Implemented (README Caveat)

Some items listed in README's tech stack are **planned or partial**, not fully wired:

| Feature | Status |
|---------|--------|
| In-memory / SQLite / Qdrant storage | Implemented |
| LangGraph pipeline | Implemented |
| Mock mode | Implemented |
| Pinecone | Config only — use Qdrant or memory |
| Presidio PII | Partial (`pii_masking.py` exists) |
| Guardrails AI | Light implementation |
| MLflow / Prometheus | Not wired in main path |
| Cohere reranker | Not in active retrieval path |

---

## 8. API Overview

Interactive docs: **http://localhost:8000/docs**

### Core Endpoints (`prism/api/routes.py`)

| Method | Path | What it does |
|--------|------|--------------|
| `GET` | `/health` | Server status, mock mode, memory count |
| `POST` | `/agent/run` | **Main entry** — runs full PRISM pipeline |
| `GET` | `/memory/search?query=...` | Search memories by query |
| `POST` | `/memory/store` | Manually store a memory |
| `GET` | `/memory/{memory_id}` | Get one memory by ID |
| `GET` | `/session/{session_id}/stats` | Session statistics |
| `POST` | `/curator/run` | Manually trigger curator cycle |

### v1 SDK Endpoints (`prism/api/routers/v1_memory.py`)

| Method | Path | What it does |
|--------|------|--------------|
| `POST` | `/v1/memory/remember` | Store memory from external agent |
| `POST` | `/v1/memory/recall` | Search memories (SDK-style) |
| `POST` | `/v1/memory/forget` | Archive / penalise a memory |

### Metrics Endpoints (`prism/api/routers/metrics.py`)

| Method | Path | What it does |
|--------|------|--------------|
| `GET` | `/metrics/healing?agent_id=...` | Healing curve and banned sources |
| `GET` | `/config/domain-trust?domain=...` | View domain trust rules |
| `GET` | `/audit/memory/{memory_id}` | Audit trail for a memory |

### Example: Agent Run Response

```json
{
  "session_id": "demo_001",
  "final_output": "The Indian EV market features key players including...",
  "confidence": 0.82,
  "memories_retrieved": 5,
  "memories_created": 1,
  "heal_cycles": 0,
  "reflection_verdict": "CLEAN",
  "latency_ms": 1240,
  "cost_usd": 0.0
}
```

Full API reference: [API.md](API.md).

**Note:** Streaming (`stream: true` on `/agent/run`) emits simulated progress events, then runs the full graph — it is not per-node live streaming yet.

---

## 9. FAQ

### Why do I get "quota exceeded" on my first API call?

Your key is valid but the account has **no billing or credits set up**. OpenAI and Google often return 429 on first use without a payment method. Anthropic requires **prepaid credits**. This does not mean you used too much — it means the account is not funded.

**Fix:** Add billing/credits, or use `PRISM_MOCK_LLM=true` for free development.

### Do I need 3 LLM APIs?

**No.** Three providers is an optimization in this repo. For free dev, use mock mode. For production, one provider is enough (with optional code changes to route all agents through it).

### What is PRISM doing in mock mode?

The **full pipeline** runs: plan → retrieve → confidence check → reason → reflect → heal → curate. Only the LLM text generation uses **canned responses** instead of real API calls. Memory, retrieval, routing, and healing logic all execute normally.

### What's the difference between PRISM and ChatGPT?

| ChatGPT | PRISM |
|---------|-------|
| Stateless chat | Persistent typed memory |
| No memory ranking | MemScore + trust-weighted retrieval |
| No self-audit | Reflection on every answer |
| No self-correction | Self-healing loop |
| General knowledge | Answers grounded in **your** memory store |

### Why did startup fail with "Incorrect API key"?

Your `.env` had placeholder keys (`sk-your-key-here`) while mock mode was off. PRISM tried real OpenAI embeddings on startup and got a 401.

**Fix:** `PRISM_MOCK_LLM=true`, or replace placeholders with real keys, or clear `OPENAI_API_KEY=` to use mock embeddings.

### Can I use open-source models locally (Ollama)?

**Yes.** Set `PRISM_USE_OLLAMA=true` in `.env`, install [Ollama](https://ollama.com), and pull `llama3.2` plus `nomic-embed-text`. All agents and embeddings route through your local machine — no cloud API keys needed. See [Track A2](#track-a2--local-open-source-llm-ollama) above.

### Can I use only Google Gemini (free tier)?

Only the **Curator** agent uses Gemini by default. Planner, reasoning, and reflection use Anthropic; embeddings use OpenAI. For Gemini-only, the gateway would need to be reconfigured.

### Where is sample data loaded?

On server startup, `seed_sample_memories()` in `prism/storage/vector_store.py` loads demo EV market memories so retrieval has something to find.

---

## 10. Where to Go Next

Recommended reading order:

1. **This guide** — you are here
2. **Try the API** — http://localhost:8000/docs → `POST /agent/run`
3. [AGENTS.md](AGENTS.md) — deep dive on each agent's prompts and rules
4. [SELF_HEALING.md](SELF_HEALING.md) — how the heal loop works
5. [MEMSCORE.md](MEMSCORE.md) — scoring formula
6. [ARCHITECTURE.md](ARCHITECTURE.md) — full system design
7. [API.md](API.md) — complete endpoint reference
8. [SETUP.md](SETUP.md) — Docker and production setup

### Quick Commands Cheat Sheet

```powershell
# Install
pip install -e ".[dev]"

# Run (free mock)
$env:PRISM_MOCK_LLM = "true"
python -m prism.api.main

# Run (local Ollama — real open-source LLM)
$env:PRISM_USE_OLLAMA = "true"
python -m prism.api.main

# Health
Invoke-RestMethod http://localhost:8000/health

# Agent task
Invoke-RestMethod -Method POST -Uri http://localhost:8000/agent/run `
  -Body '{"task":"What are key Indian EV players?","session_id":"demo","stream":false}' `
  -ContentType "application/json"

# Tests
pytest tests/ -v
```

---

*PRISM — the right memory, retrieved at the right moment, corrected by its own experience.*
