from __future__ import annotations

import logging

from prism.core.config import get_settings

logger = logging.getLogger(__name__)


def get_checkpointer():
    """Return LangGraph checkpointer — MemorySaver by default, Postgres when configured."""
    settings = get_settings()

    if settings.storage_backend == "postgres" and "postgresql" in settings.database_url:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            conn_string = settings.database_url.replace("postgresql+asyncpg", "postgresql")
            checkpointer = PostgresSaver.from_conn_string(conn_string)
            checkpointer.setup()
            logger.info("Using PostgresSaver checkpointer")
            return checkpointer
        except ImportError:
            logger.warning("langgraph-checkpoint-postgres not installed — using MemorySaver")
        except Exception as exc:
            logger.warning("Postgres checkpointer unavailable: %s — using MemorySaver", exc)

    from langgraph.checkpoint.memory import MemorySaver

    return MemorySaver()
