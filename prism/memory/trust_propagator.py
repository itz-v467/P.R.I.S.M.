from __future__ import annotations

import logging

from prism.core.config import get_settings
from prism.models.enums import MemoryType

logger = logging.getLogger(__name__)


class TrustPropagator:
    """Propagate trust penalties to memories that cite a failed source."""

    DIRECT_PENALTY = 0.20
    HOP2_PENALTY = 0.10
    TRUST_FLOOR = 0.10
    MIN_DROP_TO_PROPAGATE = 0.20

    async def propagate(
        self,
        failed_source_id: str,
        trust_drop: float,
        store,
    ) -> int:
        if trust_drop < self.MIN_DROP_TO_PROPAGATE:
            return 0

        settings = get_settings()
        max_depth = settings.prism_propagation_depth
        updated_count = 0

        depth1_ids = await self._apply_penalty_to_citers(
            failed_source_id, self.DIRECT_PENALTY, 1, store
        )
        updated_count += len(depth1_ids)

        if max_depth >= 2:
            for mem_id in depth1_ids:
                mem = await store.get(mem_id)
                if mem:
                    hop2 = await self._apply_penalty_to_citers(
                        mem_id,
                        self.HOP2_PENALTY,
                        2,
                        store,
                        also_match_source=mem.source_ids,
                    )
                    updated_count += len(hop2)

        if updated_count:
            logger.info(
                "Trust propagation from %s: %d memories updated",
                failed_source_id,
                updated_count,
            )
        return updated_count

    async def _apply_penalty_to_citers(
        self,
        target: str,
        penalty: float,
        depth: int,
        store,
        also_match_source: list[str] | None = None,
    ) -> list[str]:
        updated_ids: list[str] = []
        targets = {target} | set(also_match_source or [])

        for mem in await store.list_all():
            if mem.memory_type == MemoryType.FAILURE:
                continue
            cites_target = bool(set(mem.cites) & targets) or bool(set(mem.source_ids) & targets)
            if not cites_target:
                continue

            new_penalty = min(1.0, mem.inherited_trust_penalty + penalty)
            if abs(new_penalty - mem.inherited_trust_penalty) < 1e-6:
                continue

            effective = max(self.TRUST_FLOOR, mem.source_trust - new_penalty)
            updated = mem.model_copy(
                update={
                    "inherited_trust_penalty": new_penalty,
                    "propagation_depth": depth,
                    "source_trust": effective,
                    "mem_score": mem.mem_score.model_copy(
                        update={
                            "contradiction": min(
                                1.0, mem.mem_score.contradiction + penalty * 0.5
                            )
                        }
                    ),
                }
            )
            await store.upsert(updated, triggered_by="trust_propagator")
            updated_ids.append(mem.id)

        return updated_ids
