from __future__ import annotations


class ReadOnlyViolation(PermissionError):
    """Raised when a read-only memory store receives a write operation."""


class ReadOnlyMemoryStore:
    """Wrapper that blocks all write operations on the memory store."""

    def __init__(self, base_store) -> None:
        self._base = base_store

    async def search(self, query: str, filters=None):
        return await self._base.search(query, filters)

    async def get(self, memory_id: str):
        return await self._base.get(memory_id)

    async def list_all(self):
        return await self._base.list_all()

    async def upsert(self, *args, **kwargs):
        raise ReadOnlyViolation("Retrieval paths cannot write to memory store")

    async def store_manual(self, *args, **kwargs):
        raise ReadOnlyViolation("Retrieval paths cannot write to memory store")

    async def update_source_trust(self, *args, **kwargs):
        raise ReadOnlyViolation("Retrieval paths cannot write to memory store")

    @property
    def gateway(self):
        return self._base.gateway
