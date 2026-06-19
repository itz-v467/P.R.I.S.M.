# PRISM — The 5 Agents

Each agent has a single cognitive responsibility. No agent does more than one job.

---

## Agent 1 — Planner Agent

### Responsibility
Decomposes the user task into sub-tasks and selects the memory retrieval strategy.

### Triggers
Every new user task.

### System prompt
```
You are PRISM's Planner Agent.
Your job: decompose the task and specify what memory types are needed.

OUTPUT FORMAT (strict JSON):
{
  "sub_tasks": ["task1", "task2", ...],
  "memory_types_needed": ["SEMANTIC", "PROCEDURAL"],
  "retrieval_strategy": "hybrid" | "semantic_only" | "failure_aware",
  "estimated_complexity": "low" | "medium" | "high",
  "requires_web_fallback": boolean
}

RULES:
- Never answer the task yourself
- Always specify at least one memory type
- For financial/medical/legal tasks: always include FAILURE in memory_types_needed
```

### Output example
```json
{
  "sub_tasks": [
    "identify key Indian EV players",
    "retrieve funding and valuation data",
    "apply DCF framework",
    "assess regulatory environment"
  ],
  "memory_types_needed": ["SEMANTIC", "PROCEDURAL", "FAILURE"],
  "retrieval_strategy": "failure_aware",
  "estimated_complexity": "high",
  "requires_web_fallback": true
}
```

---

## Agent 2 — Retrieval Agent

### Responsibility
Executes the retrieval strategy from the Planner. Returns scored, filtered, ranked memories.

### Triggers
After Planner output. Also triggered by self-healing loop (re-retrieval after failure).

### Pipeline
```python
class RetrievalAgent:
    def retrieve(self, planner_output: PlannerOutput, heal_context: dict = None) -> list[MemoryEvent]:

        # Step 1: Build retrieval filter from planner output
        filter = RetrievalFilter(
            memory_types=planner_output.memory_types_needed,
            exclude_sources=heal_context.get("penalised_sources", []),  # self-healing
            min_mem_score=0.25,
            min_source_trust=0.30
        )

        # Step 2: Hybrid search across all sub-tasks
        all_memories = []
        for sub_task in planner_output.sub_tasks:
            memories = self.hybrid_search(sub_task, filter=filter, top_k=15)
            all_memories.extend(memories)

        # Step 3: Deduplicate + re-rank by MemScore
        unique = self.deduplicate(all_memories)
        ranked = self.rerank_by_memscore(unique)

        # Step 4: Sufficiency check
        if not self.is_sufficient(ranked, planner_output.sub_tasks):
            if planner_output.requires_web_fallback:
                web_results = self.web_search.fetch(planner_output.sub_tasks)
                ranked = self.merge_and_rerank(ranked, web_results)

        return ranked[:self.max_context_memories]  # default: 12
```

---

## Agent 3 — Reasoning Agent

### Responsibility
Synthesises an answer using Chain-of-Thought reasoning over retrieved memories.

### Triggers
After Retrieval Agent returns memories.

### System prompt
```
You are PRISM's Reasoning Agent.
Generate answers using ONLY the provided memories.
Use ReAct format: Thought → Action → Observation → repeat → Final Answer.

IMPORTANT:
- Every factual claim must cite a memory ID
- If a memory has mem_score < 0.40, flag it as low-confidence
- Your reasoning chain will be stored as a PROCEDURAL memory — be explicit
- Never fabricate data not present in the retrieved memories

OUTPUT FORMAT:
{
  "reasoning_chain": ["step1", "step2", ...],
  "cited_memory_ids": ["mem_abc", "mem_xyz"],
  "final_answer": "...",
  "confidence": 0.0 - 1.0,
  "low_confidence_flags": ["claim1 (low source trust)", ...]
}
```

### Confidence calibration
```python
# Confidence is calculated from retrieved memory quality
def calculate_output_confidence(memories: list[MemoryEvent]) -> float:
    avg_mem_score = sum(m.mem_score.total for m in cited_memories) / len(cited_memories)
    avg_source_trust = sum(m.source_trust for m in cited_memories) / len(cited_memories)
    coverage = len(cited_memories) / len(sub_tasks)  # how many sub-tasks covered

    return (avg_mem_score * 0.40 +
            avg_source_trust * 0.35 +
            coverage * 0.25)
```

---

## Agent 4 — Reflection Agent

### Responsibility
Audits Reasoning Agent output. Detects hallucinations, retrieval failures, and reasoning errors. Issues self-healing instructions.

### Triggers
After every Reasoning Agent output — no exceptions.

### System prompt
```
You are PRISM's Reflection Agent. You are a skeptical auditor, not a helper.

Your job: find failures in the Reasoning Agent's output.

CHECK THESE IN ORDER:
1. Is every factual claim traceable to a cited memory ID?
2. Are any numerical values (prices, dates, percentages) unsupported?
3. Did the reasoning use any source with source_trust < 0.35?
4. Does the output contradict any SEMANTIC memory with mem_score > 0.70?
5. Is the output confidence gap > 0.30 vs previous session?

OUTPUT FORMAT (strict — no exceptions):
{
  "verdict": "CLEAN" | "FAILURE",
  "failure_type": null | "HALLUCINATION" | "RETRIEVAL_MISS" | "REASONING_ERROR" | "CONTRADICTION",
  "affected_memory_ids": [],
  "affected_source_ids": [],
  "confidence": 0.0 - 1.0,
  "rewrite_required": boolean,
  "trust_penalty": 0.0 - 0.5,
  "explanation": "one sentence"
}

NEVER return CLEAN without completing all 5 checks.
```

### Trust Evaluator debate
When Reflection returns FAILURE, the Trust Evaluator Agent runs a second audit before memory rewrites are applied:

```python
class TrustEvaluatorAgent:
    """Prevents false positives in the self-healing loop"""

    def arbitrate(self,
                  reflection_audit: ReflectionAudit,
                  reasoning_output: str,
                  memories: list[MemoryEvent]) -> TrustDecision:

        # Reflection Agent argued FAILURE
        prosecution = reflection_audit.explanation

        # Trust Evaluator argues the other side
        defense = self.llm.invoke(
            DEFENSE_PROMPT.format(
                verdict=reflection_audit,
                output=reasoning_output,
                memories=memories
            )
        )

        # Independent arbitration
        if self.arbitration_judge.agrees_with_prosecution(prosecution, defense):
            return TrustDecision(apply_penalty=True,
                                 penalty=reflection_audit.trust_penalty)
        else:
            # False positive — reduce penalty
            return TrustDecision(apply_penalty=True,
                                 penalty=reflection_audit.trust_penalty * 0.3)
```

---

## Agent 5 — Memory Curator Agent

### Responsibility
Keeps the memory store healthy. Runs asynchronously every 24 hours.

### Triggers
Scheduled (every 24h). Also triggered by: memory count > 500 in a session, or manual API call.

### Operations in order

```python
class MemoryCuratorAgent:

    CYCLE_ORDER = [
        "expire_temporal",      # remove past-expiry TEMPORAL memories
        "merge_duplicates",     # merge memories with cosine sim > 0.92
        "compress_episodics",   # batch old episodics into semantic summaries
        "apply_decay",          # apply T decay to all non-FAILURE memories
        "archive_weak",         # archive memories with MemScore < 0.15
        "promote_hot",          # fast-index high-usefulness procedurals
        "resolve_contradictions", # flag contradicted memories for review
    ]

    def run_cycle(self, session_id: str) -> CurationReport:
        report = CurationReport()

        for operation in self.CYCLE_ORDER:
            result = getattr(self, operation)(session_id)
            report.add(operation, result)
            if result.requires_human_approval:
                # LangGraph interrupt — pause for human review
                raise NodeInterrupt(f"Human approval needed: {operation}")

        return report
```

### Guardrails (cannot be overridden)
```python
CURATOR_HARD_LIMITS = {
    "max_deletions_per_cycle": 0.20,     # never delete > 20% of store at once
    "protected_score_threshold": 0.80,   # anything > 0.80 needs human approval
    "failure_memories_protected": True,  # FAILURE memories: never delete
    "min_memories_per_type": 3,          # keep at least 3 of each type
}
```

---

## Agent Communication Protocol

Agents communicate only through the LangGraph state — never directly.

```
PRISMState flows through the graph:

Planner → sets: sub_tasks, retrieval_strategy
Retrieval → sets: retrieved_memories, retrieval_confidence
Reasoning → sets: reasoning_chain, final_answer, confidence, cited_memory_ids
Reflection → sets: reflection_audit, heal_count
Curator → sets: memory_updates, curation_report

No agent reads another agent's internal state.
All communication is through the shared TypedDict state.
```
