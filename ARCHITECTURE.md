# PRISM — System Architecture

## Overview

PRISM operates as a **three-tier cognitive system** layered on top of any LLM:

```
┌─────────────────────────────────────────────────────────────┐
│                        USER / TASK                          │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                   AGENT ORCHESTRATION TIER                  │
│   Planner → Memory Layer → Reasoning → Reflection → Curator │
│                  (LangGraph StateGraph)                      │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│               MEMORY INTELLIGENCE TIER                      │
│      Classifier | Scorer | Adaptive Retrieval | Healer      │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  HYBRID STORAGE TIER                        │
│         Vector DB | Graph DB | SQL | Redis Cache            │
└─────────────────────────────────────────────────────────────┘
```

---

## Tier 1 — Agent Orchestration (LangGraph StateGraph)

### State Definition

```python
class PRISMState(TypedDict):
    # Input
    task: str
    session_id: str

    # Memory layer outputs
    retrieved_memories: list[MemoryEvent]
    classified_type: MemoryType

    # Reasoning outputs
    reasoning_chain: list[str]
    reasoning_output: str
    confidence: float

    # Reflection outputs
    reflection_audit: ReflectionAudit | None
    heal_count: int           # safety: max 3 healing cycles

    # Final
    final_output: str | None
    memory_updates: list[MemoryUpdate]
```

### Graph Topology

```
[START]
   │
   ▼
[PLANNER NODE]
   │  decomposes task, selects memory strategy
   ▼
[MEMORY INTELLIGENCE NODE]
   │  classify → score → retrieve → re-rank
   ▼
[REASONING NODE]
   │  CoT/ReAct synthesis over retrieved memories
   ▼
[REFLECTION NODE]
   │  audit output for hallucinations + failures
   │
   ├─── verdict: CLEAN ──────────────────────────►[CURATOR NODE]──►[END]
   │                                                   │
   └─── verdict: FAILURE + heal_count < 3 ──►[MEMORY INTELLIGENCE NODE]
                                                  (self-healing loop)
         verdict: FAILURE + heal_count >= 3 ──►[END] (graceful degradation)
```

### Conditional Routing Logic

```python
def route_after_reflection(state: PRISMState) -> str:
    audit = state["reflection_audit"]

    if audit.verdict == "CLEAN":
        return "curator"

    if audit.verdict == "FAILURE":
        if state["heal_count"] < 3:
            return "heal"          # loop back to memory layer
        else:
            return "end"           # max attempts — graceful degradation

def route_after_curator(state: PRISMState) -> str:
    if state.get("pending_human_review"):
        return "human_approval"    # interrupt for high-value deletions
    return "end"
```

---

## Tier 2 — Memory Intelligence Layer

The Memory Intelligence Layer runs between the Planner and the Reasoning Agent. It performs four sequential operations:

### Step 1 — Classification

Every interaction is passed to the Memory Classifier, which returns one of five types:

| Type | Description | Example |
|------|-------------|---------|
| `EPISODIC` | Specific past event | "User corrected Tesla DCF model on June 7" |
| `SEMANTIC` | General factual knowledge | "Indian EV market: Ather, Ola, Ultraviolette" |
| `PROCEDURAL` | How-to process knowledge | "Use hybrid retrieval before financial analysis" |
| `FAILURE` | Recorded mistake | "EV_2022_report.pdf caused hallucination" |
| `TEMPORAL` | Time-sensitive data | "SEBI incentive data — valid until Q4 2026" |

### Step 2 — MemScore Calculation

Every memory gets a composite score. See `MEMSCORE.md` for full formula.

```
MemScore = 0.30·R + 0.25·C + 0.25·U + 0.20·T − 0.30·X
```

### Step 3 — Adaptive Retrieval

Retrieval combines semantic similarity with MemScore weighting:

```
Final Weight = similarity × 0.40 + source_trust × 0.35 + mem_score × 0.25
```

Sources that previously caused failures are automatically suppressed via trust penalty.

### Step 4 — Sufficiency Check

After retrieval, an agentic check runs:

```python
if retrieved_confidence < SUFFICIENCY_THRESHOLD:
    # Fall back to web search (CRAG pattern)
    additional = web_search.query(task)
    memories += synthesize(memories, additional)
```

---

## Tier 3 — Hybrid Storage

### Why Three Databases?

| Database | What it stores | Why |
|----------|---------------|-----|
| **Pinecone / Qdrant** | Embeddings + semantic chunks + metadata | Fast semantic search at scale |
| **Neo4j** | Memory relationships, reasoning chains, contradiction graph | Model connections between memories |
| **PostgreSQL** | MemScores, logs, session history, audit trail | Structured queries, compliance |
| **Redis** | MemScore cache, session state | Sub-10ms lookups during retrieval |

### Memory Event Schema

```python
class MemoryEvent(BaseModel):
    id: str                        # uuid4
    session_id: str
    task: str
    content: str                   # PII-masked before storage
    memory_type: MemoryType
    mem_score: MemScore
    source_trust: float            # 0.0 - 1.0
    contradiction_flag: bool
    reasoning_chain: list[str]     # stored as Procedural memory
    created_at: datetime
    expires_at: datetime | None    # for TEMPORAL memories
    archived: bool
```

### Neo4j Graph Schema

```cypher
// Memory nodes
(:Memory {id, type, content, mem_score, session_id})

// Relationships
(:Memory)-[:USED_IN]->(:Session)
(:Memory)-[:CONTRADICTS]->(:Memory)
(:Memory)-[:DERIVED_FROM]->(:Memory)
(:Memory)-[:CAUSED_FAILURE]->(:FailureRecord)
(:Session)-[:PRODUCED]->(:ReasoningChain)
```

---

## Self-Healing Flow (Full Detail)

```
[Bad source retrieved]
        │
        ▼
[Reasoning Agent generates answer]
        │
        ▼
[Reflection Agent audits output]
        │
        ├── CLEAN ──► continue
        │
        └── FAILURE detected
                │
                ▼
        [Failure Memory Node created]
        {
          type: "FAILURE",
          failure_type: "HALLUCINATION",
          source_doc_id: "EV_2022_report.pdf",
          trust_penalty: 0.35,
          mem_score: 0.12
        }
                │
                ▼
        [Source trust score updated]
        source_trust: 0.90 → 0.55
                │
                ▼
        [Vector DB metadata updated]
        retrieval rank: 2 → 9
                │
                ▼
        [Heal counter incremented]
        heal_count: 0 → 1
                │
                ▼
        [Loop back to Memory Layer]
        (re-retrieve without penalised source)
                │
                ▼
        [Future sessions: source suppressed 87%]
```

---

## Deployment Architecture

```
                    ┌─────────────┐
                    │   Client    │
                    └──────┬──────┘
                           │ HTTPS
                    ┌──────▼──────┐
                    │  FastAPI    │  ← Streaming SSE
                    │  (port 8000)│
                    └──────┬──────┘
                           │
              ┌────────────▼────────────┐
              │     PRISM Graph         │  ← LangGraph
              │  (async execution)      │
              └────┬────────────┬───────┘
                   │            │
         ┌─────────▼──┐  ┌─────▼──────┐
         │  LLM APIs  │  │   Redis    │  ← MemScore cache
         │Claude/GPT/  │  │  (6379)   │
         │  Gemini    │  └────────────┘
         └────────────┘
                   │
     ┌─────────────┼─────────────┐
     │             │             │
┌────▼────┐ ┌─────▼────┐ ┌──────▼────┐
│Pinecone │ │  Neo4j   │ │PostgreSQL │
│ (vector)│ │  (graph) │ │  (meta)   │
└─────────┘ └──────────┘ └───────────┘
```
