# PRISM — Business Logic

Every layer of PRISM has a specific cognitive responsibility. This document explains what each layer does, why it exists, and how it maps to real production code.

---

## Layer 1 — Memory Acquisition

### What it does
Captures every interaction as a structured memory event — not just the query and answer, but the full cognitive trace.

### What gets captured

```python
@dataclass
class InteractionCapture:
    task: str                    # original user query
    retrieved_docs: list[str]    # what was retrieved
    reasoning_steps: list[str]   # how the agent reasoned
    tool_calls: list[ToolCall]   # what tools were invoked
    final_answer: str            # what was generated
    confidence: float            # how confident the output was
    user_corrections: list[str]  # what the user fixed (if any)
    latency_ms: int              # performance tracking
```

### Business rule
Every interaction — successful or not — becomes a memory event. Failures are the most valuable captures because they feed the self-healing loop.

### Example
```
User: "Generate investment report on Indian EV startups"

Captured:
  task: "investment report — Indian EV startups"
  retrieved_docs: ["EV_market_2024.pdf", "Ather_Q3.pdf", "SEBI_policy.pdf"]
  reasoning_steps: ["identified key players", "checked funding rounds", "applied DCF"]
  confidence: 0.79
  user_corrections: []   ← clean session, no healing needed
```

---

## Layer 2 — Memory Classification Engine

### What it does
Routes every captured interaction to the correct memory type using a few-shot LLM classifier.

### The 5 memory types

```
┌─────────────────────────────────────────────────────────────┐
│  EPISODIC    │ Specific events      │ Decay: 30 days        │
│  SEMANTIC    │ General knowledge    │ Decay: 180 days       │
│  PROCEDURAL  │ How-to processes     │ Decay: 365 days       │
│  FAILURE     │ Recorded mistakes    │ Decay: NEVER          │
│  TEMPORAL    │ Time-sensitive data  │ Decay: expiry date    │
└─────────────────────────────────────────────────────────────┘
```

### Classifier prompt logic

```python
CLASSIFIER_FEW_SHOT = [
    {
        "input": "User corrected the DCF valuation — wrong discount rate",
        "output": {"type": "FAILURE", "confidence": 0.95}
    },
    {
        "input": "EV market India: Ather, Ola Electric, Ultraviolette are key players",
        "output": {"type": "SEMANTIC", "confidence": 0.91}
    },
    {
        "input": "Always use hybrid retrieval before financial analysis tasks",
        "output": {"type": "PROCEDURAL", "confidence": 0.89}
    },
    {
        "input": "User asked for Tesla analysis on June 7, 2025",
        "output": {"type": "EPISODIC", "confidence": 0.93}
    },
    {
        "input": "SEBI EV incentive data — valid only until Q4 2026",
        "output": {"type": "TEMPORAL", "confidence": 0.97}
    }
]
```

### Business rule
A single interaction can receive dual classification (e.g., both SEMANTIC and PROCEDURAL). When dual-tagged, both memory nodes are created and linked in Neo4j.

---

## Layer 3 — Memory Scoring Engine (MemScore)

### What it does
Assigns a live composite quality score to every memory. This score governs retrieval ranking, decay rate, and deletion eligibility.

### Formula

```
MemScore = 0.30·R + 0.25·C + 0.25·U + 0.20·T − 0.30·X

R = Relevance       (how related to current task)
C = Confidence      (source reliability history)
U = Usefulness      (past retrieval success rate)
T = Temporal        (freshness decay)
X = Contradiction   (penalty if conflicts with other memories)
```

### Score thresholds

| Score Range | Status | Action |
|------------|--------|--------|
| 0.80 – 1.00 | Premium | Always retrieved, never auto-deleted |
| 0.50 – 0.79 | Active | Normal retrieval pool |
| 0.25 – 0.49 | Fading | Retrieved only if no better option |
| 0.10 – 0.24 | Weak | Queued for archival |
| 0.00 – 0.09 | Dead | Auto-archived next Curator cycle |

### Score update triggers

```python
class MemScoreUpdater:
    def on_successful_retrieval(self, memory_id: str):
        # Usefulness score increases
        self.update(memory_id, usefulness=+0.05)

    def on_failure_detected(self, memory_id: str, penalty: float):
        # Confidence + source_trust decrease
        self.update(memory_id,
                    confidence=-penalty,
                    source_trust=-penalty * 0.8)

    def on_user_correction(self, memory_id: str):
        # Hard confidence penalty
        self.update(memory_id, confidence=-0.30)

    def on_time_decay(self, memory_id: str, memory_type: MemoryType):
        # Temporal score decays based on type
        decay_rate = DECAY_RATES[memory_type]
        self.update(memory_id, temporal=temporal * decay_rate)
```

---

## Layer 4 — Adaptive Retrieval Engine

### What it does
Retrieves memories using a three-stage pipeline: hybrid search → trust filtering → MemScore re-ranking.

### Stage 1 — Hybrid Search

```python
def hybrid_search(query: str, top_k: int = 30) -> list[MemoryEvent]:
    # Dense retrieval (semantic similarity)
    dense = vector_store.search(query, top_k=top_k)

    # Sparse retrieval (keyword matching via BM25)
    sparse = bm25_index.search(query, top_k=top_k)

    # Reciprocal rank fusion
    return reciprocal_rank_fusion(dense, sparse, top_k=top_k)
```

### Stage 2 — Trust Filtering

```python
def trust_filter(memories: list[MemoryEvent]) -> list[MemoryEvent]:
    return [m for m in memories
            if m.source_trust >= MIN_TRUST_THRESHOLD    # 0.30
            and not m.contradiction_flag
            and m.mem_score.total >= MIN_SCORE_THRESHOLD]  # 0.20
```

### Stage 3 — MemScore Re-ranking

```python
def rerank_by_memscore(memories: list[MemoryEvent],
                        query: str) -> list[MemoryEvent]:
    for m in memories:
        m.final_weight = (
            m.similarity_score * 0.40 +
            m.source_trust     * 0.35 +
            m.mem_score.total  * 0.25
        )
    return sorted(memories, key=lambda m: m.final_weight, reverse=True)
```

### Stage 4 — Sufficiency Check (Agentic RAG)

```python
def check_sufficiency(memories: list[MemoryEvent], task: str) -> bool:
    avg_confidence = sum(m.mem_score.confidence for m in memories) / len(memories)
    coverage_score = self.coverage_judge.score(task, memories)

    if avg_confidence < 0.55 or coverage_score < 0.60:
        # CRAG: fall back to web search
        return False
    return True
```

---

## Layer 5 — Reflection & Self-Healing Engine

### What it does
Audits every Reasoning Agent output. Detects hallucinations, retrieval misses, and reasoning errors. Triggers the self-healing loop when failures are found.

### Reflection Agent audit checklist

```python
REFLECTION_CHECKS = [
    "Are all factual claims traceable to a retrieved memory?",
    "Is there a confidence gap > 0.3 vs the previous session?",
    "Did the reasoning use a previously-flagged FAILURE source?",
    "Are there unsupported numerical claims (prices, dates, statistics)?",
    "Does the output contradict any SEMANTIC memory with score > 0.7?",
]
```

### Audit output schema

```python
class ReflectionAudit(BaseModel):
    verdict: Literal["CLEAN", "FAILURE"]
    failure_type: Literal["HALLUCINATION", "RETRIEVAL_MISS",
                           "REASONING_ERROR", "CONTRADICTION"] | None
    affected_memory_ids: list[str]
    affected_source_ids: list[str]
    confidence: float           # how confident the reflection agent is
    rewrite_required: bool
    trust_penalty: float        # penalty to apply to affected sources
    explanation: str
```

### Self-healing cascade

```python
def execute_self_healing(audit: ReflectionAudit, state: PRISMState):
    if not audit.rewrite_required:
        return

    # Step 1: Create Failure Memory Node
    failure_memory = MemoryEvent(
        type=MemoryType.FAILURE,
        content=f"{audit.failure_type}: {audit.explanation}",
        mem_score=MemScore(confidence=0.12, usefulness=0.0),
        source_ids=audit.affected_source_ids
    )
    store.upsert(failure_memory)

    # Step 2: Apply trust penalty to bad sources
    for source_id in audit.affected_source_ids:
        store.update_source_trust(source_id, penalty=audit.trust_penalty)

    # Step 3: Update Vector DB metadata
    for memory_id in audit.affected_memory_ids:
        vector_store.update_metadata(memory_id, {
            "source_trust": store.get_trust(memory_id),
            "contradiction_flag": True
        })

    # Step 4: Increment heal counter
    state["heal_count"] += 1

    # Step 5: Queue re-retrieval (loop back in graph)
    state["retrieved_memories"] = []
```

---

## Layer 6 — Memory Curator Agent

### What it does
Runs asynchronously every 24 hours. Keeps the memory store lean, accurate, and high-quality.

### Curation operations

```python
class MemoryCuratorAgent:

    def run_cycle(self):
        """Full 24-hour curation cycle"""

        # 1. Merge duplicate memories
        duplicates = self.find_duplicates(threshold=0.92)
        for group in duplicates:
            canonical = self.select_canonical(group)
            self.merge_into_canonical(group, canonical)

        # 2. Compress episodic chains into semantic summaries
        old_episodics = self.get_episodics_older_than(days=14)
        for batch in self.batch(old_episodics, size=10):
            summary = self.compress_to_semantic(batch)
            self.store.upsert(summary)
            self.store.archive_batch(batch)

        # 3. Archive low-score memories (with human approval for > 0.8)
        candidates = self.get_below_threshold(score=0.15)
        auto_archive = [m for m in candidates if m.mem_score.total <= 0.80]
        needs_approval = [m for m in candidates if m.mem_score.total > 0.80]

        self.archive_batch(auto_archive)
        if needs_approval:
            self.request_human_approval(needs_approval)  # LangGraph interrupt

        # 4. Promote high-use procedural patterns to fast-retrieval index
        hot_procedurals = self.get_high_usefulness(threshold=0.85)
        self.fast_index.promote(hot_procedurals)

    def compress_to_semantic(self, episodics: list[MemoryEvent]) -> MemoryEvent:
        """Convert 10 episodic events into 1 semantic summary"""
        summary_content = self.llm.summarize(
            events=episodics,
            instruction="Extract the general knowledge, not the specific events"
        )
        return MemoryEvent(
            type=MemoryType.SEMANTIC,
            content=summary_content,
            mem_score=MemScore(
                confidence=avg([e.mem_score.confidence for e in episodics]),
                usefulness=max([e.mem_score.usefulness for e in episodics])
            ),
            derived_from=[e.id for e in episodics]
        )
```

---

## End-to-End Flow Example

**Task:** "Generate a 2-week investment report on Indian EV startups"

```
Day 1, Session 1:
  1. Planner decomposes → ["market size", "key players", "funding", "risks", "outlook"]
  2. Classifier → SEMANTIC (market data) + PROCEDURAL (analysis pattern)
  3. Scorer → MemScore: 0.71 (new memories, moderate confidence)
  4. Retrieval → hybrid search, 8 memories retrieved, 2 filtered (low trust)
  5. Reasoning → CoT synthesis, confidence: 0.74
  6. Reflection → CLEAN ✓
  7. Curator → no action (first session)
  Memory store: 12 new nodes

Day 7, Session 7:
  1. Retrieved memories include Day 1-6 learnings
  2. One source flagged as FAILURE (caused wrong market size on Day 3)
  3. That source automatically excluded from retrieval
  4. MemScore avg: 0.61 → 0.74 (improved from 6 healing cycles)
  5. Reflection → CLEAN ✓ (no failures since Day 5)
  Memory store: 89 nodes, 14 archived, 3 merged

Day 14, Session 14:
  1. Retrieval pulls from 75 active memories (all scored > 0.35)
  2. Procedural memories guide analysis strategy automatically
  3. Failure memories exclude 4 unreliable sources silently
  4. Confidence: 0.91 (highest ever — system learned from all 13 prior sessions)
  5. Healing loops: 0 (system has corrected all known failure patterns)
  Memory store: 143 nodes, 31 archived, 8 merged, 12 compressed to semantic
```

**Result:** Day 14 output is measurably better than Day 1 — not because of a better prompt, but because PRISM built experience.
