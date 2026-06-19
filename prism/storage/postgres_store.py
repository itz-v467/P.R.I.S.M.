from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy import Column, Float, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class SourceTrustRow(Base):
    __tablename__ = "source_trust"

    source_id = Column(String(255), primary_key=True)
    trust = Column(Float, default=0.75)


class SessionStatsRow(Base):
    __tablename__ = "session_stats"

    session_id = Column(String(255), primary_key=True)
    tasks_completed = Column(Float, default=0)
    memories_created = Column(Float, default=0)
    healing_cycles_total = Column(Float, default=0)
    data_json = Column(Text, default="{}")


class PostgresSQLStore:
    """PostgreSQL/SQLite metadata store via SQLAlchemy sync engine."""

    def __init__(self, database_url: str) -> None:
        sync_url = database_url.replace("postgresql+asyncpg", "postgresql").replace(
            "sqlite+aiosqlite", "sqlite"
        )
        if sync_url.startswith("sqlite") and ":///" in sync_url:
            db_path = sync_url.split("///")[-1]
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(sync_url, echo=False)
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine)

    def _session(self) -> Session:
        return self._Session()

    async def init(self) -> None:
        Base.metadata.create_all(self._engine)

    async def record_session_task(self, session_id: str, task: str) -> None:
        with self._session() as db:
            row = db.get(SessionStatsRow, session_id)
            if row is None:
                row = SessionStatsRow(session_id=session_id, data_json=json.dumps({"tasks": []}))
                db.add(row)
            row.tasks_completed = (row.tasks_completed or 0) + 1
            data = json.loads(row.data_json or "{}")
            data.setdefault("tasks", []).append(task)
            row.data_json = json.dumps(data)
            db.commit()

    async def get_session_stats(self, session_id: str) -> dict:
        with self._session() as db:
            row = db.get(SessionStatsRow, session_id)
            if row is None:
                return {
                    "tasks_completed": 0,
                    "memories_created": 0,
                    "memories_archived": 0,
                    "healing_cycles_total": 0,
                }
            return {
                "tasks_completed": int(row.tasks_completed or 0),
                "memories_created": int(row.memories_created or 0),
                "memories_archived": 0,
                "healing_cycles_total": int(row.healing_cycles_total or 0),
            }

    async def get_source_trust(self, source_id: str) -> float:
        with self._session() as db:
            row = db.get(SourceTrustRow, source_id)
            return row.trust if row else 0.75

    async def update_source_trust(self, source_id: str, penalty: float) -> float:
        with self._session() as db:
            row = db.get(SourceTrustRow, source_id)
            current = row.trust if row else 0.75
            new_trust = max(0.05, current - penalty)
            if row is None:
                db.add(SourceTrustRow(source_id=source_id, trust=new_trust))
            else:
                row.trust = new_trust
            db.commit()
            return new_trust

    async def list_penalised_sources(self) -> list[dict]:
        with self._session() as db:
            rows = db.query(SourceTrustRow).filter(SourceTrustRow.trust < 0.50).all()
            return [{"source": r.source_id, "trust": r.trust, "reason": "penalised"} for r in rows]

    async def health_check(self) -> bool:
        try:
            with self._session() as db:
                db.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.warning("SQL health check failed: %s", exc)
            return False
