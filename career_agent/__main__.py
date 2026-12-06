"""Allow `python -m career_agent \"Data Analyst\"` execution without global install."""
from __future__ import annotations

import sys

from career_agent.simple_cli import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
