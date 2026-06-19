"""Reset global PRISM singletons — used in tests."""

from __future__ import annotations

from prism.core.config import reset_settings_cache


def reset_prism_globals() -> None:
    """Clear cached settings, gateway, and storage backends."""
    reset_settings_cache()

    from prism.core import client as client_mod
    from prism.memory import store as store_mod
    from prism.storage import vector_store as vs_mod

    if client_mod._gateway is not None:
        client_mod._gateway.reset_mock_state()
    client_mod._gateway = None

    if vs_mod._vector_store is not None and hasattr(vs_mod._vector_store, "clear"):
        vs_mod._vector_store.clear()
    vs_mod._vector_store = None
    vs_mod._graph_store = None
    vs_mod._sql_store = None

    store_mod._store = None

    from prism.metrics import healing_tracker as ht_mod
    from prism.security import audit_logger as audit_mod

    ht_mod._tracker = None
    audit_mod._audit_logger = None
