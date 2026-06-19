# PRISM — Self-Healing Loop

> The self-healing loop is PRISM's defining innovation. It is the mechanism by which the system finds its own mistakes and corrects its behaviour — without any human intervention.

---

## Why Self-Healing?

Every AI system makes mistakes. The difference is what happens next:

| System | When it fails |
|--------|--------------|
| Standard chatbot | Fails, forgotten |
| RAG system | Fails, same source retrieved again next session |
| PRISM | Fails → detected → recorded → source penalised → never happens again |

---

## The Full Self-Healing Cycle

```
┌─────────────────────────────────────────────────────────────┐
│                     NORMAL FLOW                             │
│  Retrieval → Reasoning → Reflection(CLEAN) → Curator → End  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   SELF-HEALING FLOW                         │
│                                                             │
│  Retrieval → Reasoning → Reflection(FAILURE)               │
│                                  │                          │
│                    ┌─────────────▼──────────────┐           │
│                    │  Trust Evaluator Arbitrates │           │
│                    └─────────────┬──────────────┘           │
│                                  │                          │
│                    ┌─────────────▼──────────────┐           │
│                    │  Failure Memory Created     │           │
│                    │  Source Trust Penalised     │           │
│                    │  Vector DB Metadata Updated │           │
│                    │  Heal Count Incremented     │           │
│                    └─────────────┬──────────────┘           │
│                                  │                          │
│                    heal_count < 3?                           │
│                    YES → loop back to Retrieval             │
│                    NO  → graceful degradation + end         │
└─────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Walkthrough

### Scenario
PRISM retrieves `EV_blog_2022.html` during a market analysis task. The blog contains an outdated market size figure ($2B). The correct figure is $4.5B (from a more reliable source). The Reasoning Agent uses the blog figure and outputs the wrong number.

---

### Step 1 — Failure Detected

```python
# Reflection Agent audit output
audit = ReflectionAudit(
    verdict="FAILURE",
    failure_type="HALLUCINATION",
    affected_memory_ids=["mem_ev_blog_chunk_03"],
    affected_source_ids=["EV_blog_2022.html"],
    confidence=0.89,
    rewrite_required=True,
    trust_penalty=0.35,
    explanation="Market size $2B contradicts SEMANTIC memory mem_ev_report_2024 ($4.5B, score=0.85)"
)
```

---

### Step 2 — Trust Evaluator Arbitrates

```python
# Before any memory is rewritten, Trust Evaluator runs
trust_decision = trust_evaluator.arbitrate(
    prosecution=audit,         # Reflection: "this source caused hallucination"
    defense="blog may be...",  # Trust Evaluator argues the other side
)

# Arbitration result: prosecution wins
# Full penalty approved: 0.35
trust_decision = TrustDecision(apply_penalty=True, penalty=0.35)
```

---

### Step 3 — Failure Memory Node Created

```python
failure_memory = MemoryEvent(
    id="mem_fail_0089",
    type=MemoryType.FAILURE,
    content="HALLUCINATION: EV_blog_2022.html reported $2B market size, contradicts reliable $4.5B figure",
    source_ids=["EV_blog_2022.html"],
    mem_score=MemScore(
        relevance=0.0,
        confidence=0.12,
        usefulness=0.0,
        temporal=1.0,    # FAILURE memories don't decay
        contradiction=0.0
    ),
    source_trust=0.12,
    contradiction_flag=True,
    never_delete=True    # FAILURE memories are permanent
)
store.upsert(failure_memory)
```

---

### Step 4 — Source Trust Penalised

```python
# Before penalty
source_trust["EV_blog_2022.html"] = 0.65  (blog, initial moderate trust)

# Penalty applied
source_trust["EV_blog_2022.html"] = 0.65 - 0.35 = 0.30

# All memory chunks from this source updated
for memory_id in source_chunks["EV_blog_2022.html"]:
    store.update(memory_id, {
        "source_trust": 0.30,
        "confidence": confidence * 0.65,  # proportional reduction
        "contradiction_flag": True
    })
```

---

### Step 5 — Vector DB Metadata Updated

```python
# Pinecone metadata updated for all affected chunks
vector_store.update_metadata("mem_ev_blog_chunk_03", {
    "source_trust": 0.30,
    "contradiction_flag": True,
    "mem_score": 0.21   # recalculated with new trust value
})

# Effect on retrieval:
# Before penalty: final_weight = 0.85×0.40 + 0.65×0.35 + 0.62×0.25 = 0.73
# After penalty:  final_weight = 0.85×0.40 + 0.30×0.35 + 0.21×0.25 = 0.50
# Source drops from rank 2 → rank 9 in retrieval results
```

---

### Step 6 — Re-retrieval Without Bad Source

```python
# State updated with penalised source excluded
state["heal_count"] = 1
state["retrieved_memories"] = []   # cleared for re-retrieval
state["heal_context"] = {
    "penalised_sources": ["EV_blog_2022.html"],
    "failure_type": "HALLUCINATION",
    "previous_confidence": 0.71
}

# Graph routes back to Retrieval node
# Retrieval filter now excludes "EV_blog_2022.html"
# New top result: "EV_market_report_2024.pdf" (trust: 0.85, score: 0.87)
```

---

### Step 7 — Healed Output

```python
# Second reasoning attempt (heal_count=1)
reasoning_output = ReasoningOutput(
    final_answer="Indian EV market reached $4.5B in 2024...",  # correct
    confidence=0.88,   # higher than before
    cited_memory_ids=["mem_ev_report_2024_chunk_02"]
)

# Reflection audit: CLEAN ✓
# Self-healing cycle complete
```

---

### Step 8 — Long-term Effect

```python
# Next 10 sessions: EV_blog_2022.html appearance rate
# Session  1: source rank 2  (before any penalty)
# Session  2: source rank 9  (after 1 HALLUCINATION penalty)
# Session  5: source rank 14 (confidence decayed further)
# Session 10: source rank 22 (effectively suppressed)
# Session 20: source archived (mem_score < 0.15)
```

---

## Failure Types and Penalties

| Failure Type | Trust Penalty | Confidence Impact | Example |
|-------------|--------------|-------------------|---------|
| `HALLUCINATION` | −0.35 | −0.35 | Source cited a figure not in the document |
| `RETRIEVAL_MISS` | −0.20 | −0.20 | Retrieved documents unrelated to the query |
| `REASONING_ERROR` | −0.10 | −0.15 | Source was fine; reasoning chain was wrong |
| `CONTRADICTION` | −0.15 | −0.25 | Source contradicts a higher-trust memory |

---

## Safety Limits

```python
SELF_HEALING_LIMITS = {
    "max_heal_cycles_per_session": 3,     # prevents infinite loops
    "max_trust_penalty_single_event": 0.5, # prevents over-penalisation
    "min_source_trust_floor": 0.05,       # never drop to 0 (edge case protection)
    "require_trust_evaluator_above": 0.3, # all penalties > 0.3 need arbitration
    "failure_memory_retention": "forever" # FAILURE memories never archived
}
```

---

## Metrics to Track

```python
# Prometheus metrics for self-healing loop
healing_loops_total = Counter('prism_healing_loops_total',
                               'Self-healing cycles triggered',
                               ['failure_type'])

healing_success_rate = Gauge('prism_healing_success_rate',
                              'Rate of clean output after healing')

source_trust_avg = Gauge('prism_source_trust_average',
                          'Average source trust across all memories')

failure_memories_total = Gauge('prism_failure_memories_total',
                                'Total failure memory nodes in store')

# Alert: if healing_loops_total > 5 in one session → notify (pattern of bad sources)
# Alert: if healing_success_rate < 0.7 → system may need human review
```

---

## Key Insight

The self-healing loop is not just error correction — it is **experience accumulation**.

Every FAILURE memory node is a permanent record of something that went wrong. Over time, PRISM builds a "scar tissue" of failure knowledge that guides it away from bad sources, bad retrieval patterns, and bad reasoning strategies — automatically, session after session.

```
Sessions 1-5:   6 healing loops (system is learning)
Sessions 6-10:  3 healing loops (known failures suppressed)
Sessions 11-20: 1 healing loop  (rare new failures only)
Sessions 20+:   0 healing loops (mature, experienced system)
```

This trajectory — decreasing failures over time — is the measurable proof that PRISM's self-healing mechanism works.
