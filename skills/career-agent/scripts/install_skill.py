"""Zero-dependency installer for the public CareerAgent skill."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

SKILL_NAME = "career-agent"
_ALLOWED_SUBITEMS = ("SKILL.md", "scripts", "examples", "references")


def _ignore_python_caches(_directory: str, names: List[str]) -> List[str]:
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))]


def resolve_source_dir() -> Path:
    source = Path(__file__).resolve().parents[1]
    if not (source / "SKILL.md").is_file():
        raise FileNotFoundError(f"Canonical SKILL.md not found under {source}")
    return source


def resolve_destination_dir(scope: str, target_root: Optional[Path] = None) -> Path:
    if target_root is not None:
        base = target_root.expanduser().resolve()
    elif scope == "project":
        base = (Path.cwd() / ".agents" / "skills").resolve()
    else:
        base = (Path.home() / ".agents" / "skills").resolve()
    return base / SKILL_NAME


def install_skill(
    *,
    scope: str = "user",
    target_root: Optional[Path] = None,
    force: bool = False,
    dry_run: bool = False,
) -> Path:
    source = resolve_source_dir()
    destination = resolve_destination_dir(scope=scope, target_root=target_root)

    if destination == source:
        raise ValueError(f"Destination {destination} is identical to source {source}")
    if destination.exists() and not force:
        raise FileExistsError(
            f"Destination already exists: {destination}. Pass --force to overwrite."
        )

    if dry_run:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and force:
        shutil.rmtree(destination)

    destination.mkdir(parents=True, exist_ok=True)
    for entry_name in _ALLOWED_SUBITEMS:
        src_entry = source / entry_name
        if not src_entry.exists():
            continue
        dst_entry = destination / entry_name
        if src_entry.is_dir():
            shutil.copytree(src_entry, dst_entry, ignore=_ignore_python_caches)
        else:
            shutil.copy2(src_entry, dst_entry)

    return destination


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="install_skill",
        description="Install the career-agent skill into ~/.agents/skills/ or ./.agents/skills/.",
    )
    parser.add_argument(
        "--scope",
        choices=["user", "project"],
        default="user",
        help="Install globally for the user (~/.agents/skills) or into current project (./.agents/skills).",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Custom parent skills directory (overrides --scope; installs into <target>/career-agent).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite an existing installation.")
    parser.add_argument("--dry-run", action="store_true", help="Preview target path without copying files.")
    args = parser.parse_args(argv)

    try:
        dest = install_skill(
            scope=args.scope,
            target_root=args.target,
            force=args.force,
            dry_run=args.dry_run,
        )
        prefix = "[DRY-RUN] Would install" if args.dry_run else "Installed"
        print(f"{prefix} skill '{SKILL_NAME}' -> {dest}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
