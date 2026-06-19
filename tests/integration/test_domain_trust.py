import pytest

from prism.core.reset import reset_prism_globals
from prism.memory.domain_trust_resolver import DomainTrustResolver
from prism.memory.store import get_memory_store
from prism.models.enums import MemoryType


def test_rbi_url_finance_domain():
    resolver = DomainTrustResolver(domain="finance")
    assert resolver.get_trust("https://www.rbi.org.in/report2024.pdf") == 0.97


def test_reddit_finance_domain():
    resolver = DomainTrustResolver(domain="finance")
    assert resolver.get_trust("https://www.reddit.com/r/india/ev_post") == 0.20


def test_unknown_url_finance_default():
    resolver = DomainTrustResolver(domain="finance")
    assert resolver.get_trust("https://www.newsite.com/article") == 0.55


def test_same_url_general_domain():
    resolver = DomainTrustResolver(domain="general")
    assert resolver.get_trust("https://www.newsite.com/article") == 0.70


@pytest.mark.asyncio
async def test_store_uses_domain_trust_on_ingest():
    reset_prism_globals()
    store = get_memory_store()
    mem = await store.store_manual(
        content="Finance data",
        memory_type=MemoryType.SEMANTIC,
        session_id="s1",
        source="https://www.rbi.org.in/report2024.pdf",
        domain="finance",
    )
    assert mem.source_trust == 0.97
    assert mem.source_trust != 0.70
