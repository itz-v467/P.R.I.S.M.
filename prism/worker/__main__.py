"""Async Curator worker — runs curation cycles on a schedule."""

from __future__ import annotations

import asyncio
import logging
import signal

from prism.core.config import get_settings
from prism.memory.curator import MemoryCuratorAgent

logger = logging.getLogger(__name__)


async def run_curator_cycle(session_id: str = "global") -> None:
    curator = MemoryCuratorAgent()
    report = await curator.run_cycle(session_id)
    logger.info(
        "Curator cycle complete: merged=%d archived=%d compressed=%d",
        report.merged,
        report.archived,
        report.compressed,
    )


async def run_worker() -> None:
    settings = get_settings()
    interval = settings.worker_interval_hours * 3600
    logger.info("PRISM worker started — curator interval %.1fh", settings.worker_interval_hours)

    stop = asyncio.Event()

    def _handle_sig(*_args):
        stop.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    while not stop.is_set():
        try:
            await run_curator_cycle()
        except Exception as exc:
            logger.exception("Curator cycle failed: %s", exc)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue

    logger.info("PRISM worker stopped")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
