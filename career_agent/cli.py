"""Demo CLI for CareerAgent (uses a sample profile without interactive prompts).

Usage:
    python -m career_agent.cli
"""
from __future__ import annotations

import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from career_agent.agent import demo_flow


def main() -> None:
    if load_dotenv is not None:
        load_dotenv()
    use_real_ai = os.getenv("USE_REAL_GENAI", "false").strip().lower() in ("1", "true", "yes")
    use_public_jobs = os.getenv("ENABLE_PUBLIC_JOB_APIS", "false").strip().lower() in ("1", "true", "yes")
    use_real_search = bool((os.getenv("TAVILY_API_KEY") or "").strip()) or use_public_jobs
    demo_flow(use_real_model=use_real_ai, use_real_search=use_real_search)


if __name__ == "__main__":
    main()
