"""Safe atomic JSON persistence for user profiles and generated career plans."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Union

from career_agent.models.profile import PostProfile

PathLike = Union[str, Path]


def save_json_atomic(path: PathLike, payload: Dict[str, Any]) -> Path:
    """Write a JSON dictionary atomically to disk using UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def save_profile(profile: PostProfile, path: PathLike) -> Path:
    """Persist a validated PostProfile to disk."""
    validated = PostProfile.model_validate(profile.model_dump())
    return save_json_atomic(path, validated.model_dump(mode="json"))


def load_profile(path: PathLike) -> PostProfile:
    """Load and strictly validate a PostProfile from disk."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Profile file not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Profile file must contain a JSON object")
    return PostProfile.model_validate(raw)


def save_career_plan(plan: Dict[str, Any], path: PathLike) -> Path:
    """Persist a generated CareerAgent pipeline output cleanly to disk."""
    if not isinstance(plan, dict):
        raise ValueError("plan must be a dict")
    return save_json_atomic(path, plan)
