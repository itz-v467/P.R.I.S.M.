from __future__ import annotations

from fastapi import APIRouter, Query

from prism.memory.domain_trust_resolver import DomainTrustResolver
from prism.metrics.healing_tracker import get_healing_tracker
from prism.security.audit_logger import get_audit_logger

router = APIRouter(tags=["metrics"])


@router.get("/metrics/healing")
async def healing_metrics(agent_id: str = Query(...)):
    tracker = get_healing_tracker()
    return tracker.get_metrics(agent_id)


@router.get("/config/domain-trust")
async def domain_trust_config(domain: str = Query("general")):
    resolver = DomainTrustResolver(domain=domain)
    return {"domain": domain, "rules": resolver.list_rules(domain)}


@router.get("/audit/memory/{memory_id}")
async def audit_memory(memory_id: str):
    logger = get_audit_logger()
    events = logger.get_events_for_memory(memory_id)
    return {"memory_id": memory_id, "events": [e.model_dump() for e in events]}
