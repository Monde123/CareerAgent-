"""Top-level interactive entrypoint wrapper for CareerAgent."""
from __future__ import annotations

from career_agent.interactive import (
    DEFAULT_PLAN_PATH,
    DEFAULT_PROFILE_PATH,
    MAX_CV_FILE_BYTES,
    _read_cv_input,
    build_base_profile,
    main,
    run_diagnostic,
)

__all__ = [
    "DEFAULT_PLAN_PATH",
    "DEFAULT_PROFILE_PATH",
    "MAX_CV_FILE_BYTES",
    "_read_cv_input",
    "build_base_profile",
    "main",
    "run_diagnostic",
]

if __name__ == "__main__":
    main()
