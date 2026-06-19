"""Run PRISM SDK demo against local API (or use MockPRISMClient offline)."""

import os
import sys

os.environ.setdefault("PRISM_MOCK_LLM", "true")


def main() -> int:
    use_mock = "--mock" in sys.argv or os.getenv("PRISM_SDK_MOCK", "").lower() in ("1", "true", "yes")
    base_url = os.getenv("PRISM_API_URL", "http://localhost:8000")

    if use_mock:
        from prism.sdk import MockPRISMClient

        print("Using MockPRISMClient (no server required)")
        memory = MockPRISMClient(agent_id="demo_agent")
    else:
        from prism.sdk import PRISMClient, PRISMConnectionError

        print(f"Connecting to {base_url} ...")
        try:
            health = PRISMClient(base_url, agent_id="demo_agent").health()
            print(f"Server health: {health}")
        except Exception as exc:
            print(f"ERROR: Cannot reach PRISM API at {base_url}")
            print(f"  {exc}")
            print("\nStart the server first:")
            print("  set PRISM_MOCK_LLM=true")
            print("  .venv\\Scripts\\python.exe -m prism.api.main")
            print("\nOr run offline:")
            print("  .venv\\Scripts\\python.exe scripts\\demo_sdk.py --mock")
            return 1

        memory = PRISMClient(base_url, agent_id="demo_agent")

    stored = memory.remember(
        "Indian EV market is $4.5B in 2024",
        "https://rbi.org.in/report.pdf",
        memory_type="SEMANTIC",
        domain="finance",
    )
    print("\nRemember:", stored)

    results = memory.recall("EV market size India", top_k=3)
    print("\nRecall:")
    for r in results.memories:
        print(f"  [{r.memory_id}] score={r.mem_score:.2f} trust={r.source_trust:.2f} — {r.content[:60]}...")

    stats = memory.healing_stats()
    print(f"\nHealing stats: {stats.model_dump()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
