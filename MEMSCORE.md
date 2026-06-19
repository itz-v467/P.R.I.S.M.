# PRISM — MemScore Formula

> The MemScore is PRISM's core innovation. It is the number that governs everything: what gets retrieved, what decays, what heals, and what gets deleted.

---

## The Formula

```
MemScore = 0.30·R + 0.25·C + 0.25·U + 0.20·T − 0.30·X
```

---

## Variable Breakdown

### R — Relevance (weight: 0.30)
How relevant is this memory to the current task?

```python
# Set at retrieval time by cosine similarity to query embedding
R = cosine_similarity(memory_embedding, query_embedding)

# Range: 0.0 (completely unrelated) → 1.0 (perfect match)
# Updated: every retrieval
# Example: query="EV market India", memory="Ather Energy funding rounds"
# R = 0.88
```

---

### C — Confidence (weight: 0.25)
How reliable is the source of this memory?

```python
# Initial value set by source type
INITIAL_CONFIDENCE = {
    "peer_reviewed_paper": 0.90,
    "official_company_filing": 0.85,
    "news_article": 0.65,
    "web_scrape": 0.50,
    "user_provided": 0.75,
    "llm_generated": 0.60,
}

# Updated by:
# +0.05 every successful retrieval (source proved useful)
# -0.30 on user correction (source was wrong)
# -0.35 on HALLUCINATION failure (source caused hallucination)
# -0.20 on RETRIEVAL_MISS failure
```

---

### U — Usefulness (weight: 0.25)
Has this memory actually helped in the past?

```python
# Tracks retrieval hit rate
U = successful_retrievals / total_retrievals

# Updated by:
# +0.05 when memory is retrieved AND output is rated CLEAN
# -0.10 when memory is retrieved AND output is rated FAILURE
# Decays slowly if memory is never retrieved

# A memory with high similarity but low usefulness
# will be outranked by a less similar but more useful memory
```

---

### T — Temporal Freshness (weight: 0.20)
How fresh is this information?

```python
# Decay rates by memory type
DECAY_RATES = {
    MemoryType.EPISODIC:    0.97,   # gentle daily decay
    MemoryType.SEMANTIC:    0.995,  # very slow decay
    MemoryType.PROCEDURAL:  0.998,  # almost never decays
    MemoryType.FAILURE:     1.000,  # NEVER decays
    MemoryType.TEMPORAL:    custom, # decays to 0 at expiry_date
}

# Applied daily by Curator Agent
T = T_yesterday * DECAY_RATES[memory.type]

# TEMPORAL memories:
T = max(0, 1.0 - (now - created_at) / (expires_at - created_at))
```

---

### X — Contradiction Penalty (weight: −0.30)
Does this memory conflict with other memories?

```python
# Detected by comparing semantic similarity between memories
# High similarity + opposite sentiment/facts = contradiction

def detect_contradiction(memory_a, memory_b) -> bool:
    similarity = cosine_similarity(a.embedding, b.embedding)
    sentiment_match = sentiments_agree(a.content, b.content)
    return similarity > 0.85 and not sentiment_match

# When contradiction detected:
# Both memories get contradiction_flag = True
# X penalty = 0.20 for the older memory
# X penalty = 0.10 for the newer memory (newer = more likely correct)

# Contradiction is resolved by:
# 1. User confirming which is correct
# 2. Reflection Agent verdict in a future session
# 3. Time: older memory decays below 0.15 and gets archived
```

---

## Worked Example

**Memory:** "Indian EV market size is $4.5B in 2024 (Source: EV_report_2024.pdf)"

```
R (relevance to "EV market analysis")  = 0.88
C (source: reputable industry report)  = 0.80
U (retrieved 4 times, all CLEAN)       = 0.82
T (created 3 weeks ago, SEMANTIC type) = 0.91
X (no contradictions detected)         = 0.00

MemScore = 0.30×0.88 + 0.25×0.80 + 0.25×0.82 + 0.20×0.91 − 0.30×0.00
         = 0.264     + 0.200     + 0.205     + 0.182     − 0.000
         = 0.851  →  PREMIUM tier — always retrieved
```

---

**Memory:** "Indian EV market size is $12B in 2024 (Source: blog_post.html)"

```
R (relevance to "EV market analysis")  = 0.85
C (source: blog post, lower trust)     = 0.45
U (retrieved once, caused FAILURE)     = 0.20
T (created 1 week ago, SEMANTIC type)  = 0.98
X (contradicts $4.5B memory above)     = 0.20

MemScore = 0.30×0.85 + 0.25×0.45 + 0.25×0.20 + 0.20×0.98 − 0.30×0.20
         = 0.255     + 0.1125    + 0.050     + 0.196     − 0.060
         = 0.554  →  ACTIVE tier — but outranked by the $4.5B source

# After one more FAILURE event:
# C: 0.45 → 0.10 (−0.35 HALLUCINATION penalty)
# MemScore drops to ~0.28 → FADING tier → soon archived
```

---

## MemScore in Retrieval Ranking

```python
# Standard RAG: sorts by similarity only
standard_ranking = sorted(memories, key=lambda m: m.similarity, reverse=True)

# PRISM ranking: weighted composite
def prism_rank(memory: MemoryEvent, query_embedding: list[float]) -> float:
    similarity = cosine_similarity(memory.embedding, query_embedding)
    return (
        similarity          * 0.40 +
        memory.source_trust * 0.35 +
        memory.mem_score    * 0.25
    )

prism_ranking = sorted(memories, key=lambda m: prism_rank(m, query_emb), reverse=True)

# Result: high-similarity but low-trust sources are outranked
# by moderate-similarity but highly reliable sources
```

---

## Decay Simulation (30-day EPISODIC memory)

```
Day  0: T = 1.00  |  MemScore = 0.72  (fresh)
Day  7: T = 0.81  |  MemScore = 0.68  (still active)
Day 14: T = 0.66  |  MemScore = 0.65  (fading)
Day 21: T = 0.53  |  MemScore = 0.62  (near archival)
Day 30: T = 0.40  |  MemScore = 0.59  (queued for compression)

Note: High U and C scores slow the decay effect.
A memory that gets retrieved successfully every day
stays in ACTIVE tier even at T = 0.40.
```

---

## MemScore API

```python
from prism.memory.scorer import MemScoreEngine

scorer = MemScoreEngine()

# Calculate score for a memory
score = scorer.calculate(
    relevance=0.88,
    confidence=0.80,
    usefulness=0.82,
    temporal=0.91,
    contradiction=0.00
)
# → MemScore(total=0.851, tier="PREMIUM")

# Apply failure penalty
updated = scorer.apply_failure_penalty(
    memory_id="mem_abc123",
    failure_type=FailureType.HALLUCINATION
)
# → Updates confidence and source_trust in all three DBs

# Get decay projection
projection = scorer.project_decay(
    memory_id="mem_abc123",
    days=30
)
# → [0.72, 0.68, 0.65, ...] — score per day for 30 days
```
