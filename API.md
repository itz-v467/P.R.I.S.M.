# PRISM — API Reference

Base URL: `http://localhost:8000`

---

## POST /agent/run

Run a task through the full PRISM agent graph.

### Request
```json
{
  "task": "Generate an investment analysis on Indian EV startups",
  "session_id": "sess_abc123",
  "stream": true,
  "options": {
    "max_heal_cycles": 3,
    "min_mem_score": 0.30,
    "require_human_approval": false
  }
}
```

### Response (streaming: false)
```json
{
  "session_id": "sess_abc123",
  "final_output": "The Indian EV market...",
  "confidence": 0.88,
  "memories_retrieved": 12,
  "memories_created": 4,
  "heal_cycles": 1,
  "reflection_verdict": "CLEAN",
  "latency_ms": 3240,
  "cost_usd": 0.0042
}
```

### Response (streaming: true)
Server-Sent Events stream:
```
data: {"type": "planner", "content": "Decomposed into 4 sub-tasks"}
data: {"type": "retrieval", "content": "Retrieved 12 memories"}
data: {"type": "reasoning", "content": "Synthesising..."}
data: {"type": "reflection", "content": "Audit: CLEAN"}
data: {"type": "final", "content": "The Indian EV market..."}
data: {"type": "done", "metadata": {...}}
```

---

## GET /memory/search

Search the memory store directly.

### Request
```
GET /memory/search?query=EV+market+India&types=SEMANTIC,PROCEDURAL&min_score=0.4&limit=10
```

### Response
```json
{
  "memories": [
    {
      "id": "mem_abc123",
      "type": "SEMANTIC",
      "content": "Indian EV market: Ather, Ola Electric, Ultraviolette...",
      "mem_score": {
        "total": 0.851,
        "relevance": 0.88,
        "confidence": 0.80,
        "usefulness": 0.82,
        "temporal": 0.91,
        "contradiction": 0.00,
        "tier": "PREMIUM"
      },
      "source_trust": 0.85,
      "created_at": "2025-06-01T10:30:00Z",
      "session_id": "sess_001"
    }
  ],
  "total": 10,
  "query_embedding_ms": 45
}
```

---

## POST /memory/store

Manually store a memory event.

### Request
```json
{
  "content": "Always use hybrid retrieval before financial analysis",
  "memory_type": "PROCEDURAL",
  "session_id": "sess_abc123",
  "source": "manual",
  "initial_confidence": 0.90
}
```

### Response
```json
{
  "memory_id": "mem_xyz789",
  "type": "PROCEDURAL",
  "mem_score": 0.72,
  "stored_at": "2025-06-09T14:22:00Z"
}
```

---

## GET /memory/{memory_id}

Get full details of a specific memory.

### Response
```json
{
  "id": "mem_abc123",
  "type": "SEMANTIC",
  "content": "...",
  "mem_score": {...},
  "source_trust": 0.85,
  "source_ids": ["EV_report_2024.pdf"],
  "contradiction_flag": false,
  "reasoning_chain": ["step1", "step2"],
  "derived_from": [],
  "created_at": "...",
  "expires_at": null,
  "archived": false,
  "retrieval_count": 4,
  "last_retrieved": "2025-06-07T09:00:00Z"
}
```

---

## GET /session/{session_id}/stats

Get stats for a session.

### Response
```json
{
  "session_id": "sess_abc123",
  "tasks_completed": 14,
  "memories_created": 89,
  "memories_archived": 12,
  "healing_cycles_total": 6,
  "avg_mem_score": 0.74,
  "avg_confidence": 0.82,
  "failure_memories": 3,
  "top_sources": [
    {"source": "EV_report_2024.pdf", "trust": 0.85, "retrievals": 12}
  ],
  "penalised_sources": [
    {"source": "EV_blog_2022.html", "trust": 0.30, "reason": "HALLUCINATION"}
  ]
}
```

---

## POST /curator/run

Manually trigger a Curator cycle.

### Request
```json
{
  "session_id": "sess_abc123",
  "operations": ["merge_duplicates", "apply_decay", "archive_weak"]
}
```

### Response
```json
{
  "merged": 4,
  "archived": 12,
  "compressed": 8,
  "promoted_to_fast_index": 2,
  "pending_human_approval": 1,
  "memory_count_before": 143,
  "memory_count_after": 119,
  "avg_score_before": 0.61,
  "avg_score_after": 0.74
}
```

---

## GET /health

System health check.

### Response
```json
{
  "status": "healthy",
  "services": {
    "vector_store": "connected",
    "graph_store": "connected",
    "sql_store": "connected",
    "redis": "connected",
    "llm_apis": {
      "anthropic": "ok",
      "openai": "ok",
      "google": "ok"
    }
  },
  "memory_store_size": 143,
  "uptime_seconds": 86400
}
```

---

## Error Codes

| Code | Meaning |
|------|---------|
| 422 | Invalid request schema |
| 429 | LLM rate limit hit (auto-retried up to 3 times) |
| 503 | One or more storage backends unavailable |
| 507 | Memory store approaching capacity limit |
