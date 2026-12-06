"""Headless JSON runner for the public CareerAgent skill."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def _ensure_package_importable(repo_root: Optional[str] = None) -> None:
    if repo_root:
        candidate = Path(repo_root).resolve()
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        return
    try:
        import career_agent  # noqa: F401
    except ImportError:
        local_root = Path(__file__).resolve().parents[3]
        if (local_root / "career_agent").is_dir():
            sys.path.insert(0, str(local_root))


def _load_json_dict(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Profile file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Profile JSON must be an object, got {type(data).__name__}")
    return data


def _read_cv_file(path: Path, max_chars: int = 50_000) -> str:
    from career_agent.document_io import extract_cv_text
    return extract_cv_text(path, max_chars=max_chars)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_career_plan",
        description="Run CareerAgent headlessly and emit strictly validated JSON.",
    )
    parser.add_argument(
        "--mode",
        choices=["pipeline", "cv-audit", "diagnostic", "roles", "roadmap", "opportunities", "cert-cost", "write-cv"],
        default="pipeline",
        help="Specialist role or full pipeline to execute.",
    )
    parser.add_argument("--profile", type=Path, help="Path to user profile JSON file.")
    parser.add_argument("--cv", type=Path, help="Path to plain-text CV (.txt) file.")
    parser.add_argument("--role", type=str, help="Target job title (required for roadmap/opportunities/write-cv).")
    parser.add_argument("--cert", type=str, help="Certification name (required for cert-cost).")
    parser.add_argument("--num-roles", type=int, default=2, help="Number of role suggestions (1-5).")
    parser.add_argument("--num-questions", type=int, default=3, help="Number of diagnostic questions (1-10).")
    parser.add_argument("--hours", type=int, help="Weekly study hours for roadmap (1-168).")
    parser.add_argument("--horizon", type=int, default=6, help="Roadmap horizon in months (1-60).")
    parser.add_argument("--budget", type=int, help="Maximum certification budget in USD.")
    parser.add_argument("--location", type=str, help="Optional location filter for job search.")
    parser.add_argument("--tone", type=str, default="professional", help="CV tone: professional|concise|technical|executive.")
    parser.add_argument("--no-cv-gen", action="store_true", help="Skip CV generation inside pipeline mode.")
    parser.add_argument("--live-jobs", action="store_true", help="Enable scraping-free public job JSON APIs (Remotive, Arbeitnow, configured ATS) without requiring Tavily.")
    parser.add_argument("--mock", action="store_true", help="Force deterministic offline mock mode regardless of env vars.")
    parser.add_argument("--repo-root", type=str, help="Optional path to a local CareerAgent checkout.")
    parser.add_argument("--config", type=Path, help="Optional path to a career_agent.config.json file.")
    parser.add_argument("--output", type=Path, help="Optional output file path to save the resulting JSON atomically.")
    return parser


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if load_dotenv is not None and not args.mock:
        load_dotenv()

    _ensure_package_importable(args.repo_root)
    try:
        from career_agent.agent import CareerAgentRuntime
        from career_agent.ai_client import AIClient
        from career_agent.config import CareerAgentConfig
        from career_agent.search_tool import WebSearchTool
        from career_agent.storage import save_json_atomic
    except ImportError as exc:
        err = {
            "error": (
                f"Could not import career_agent ({exc}). "
                "Install it with: pip install git+https://github.com/Monde123/CareerAgent-.git"
            )
        }
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 2

    try:
        cfg = CareerAgentConfig.from_optional(args.config)
        profile = _load_json_dict(args.profile) if args.profile else None
        cv_text = _read_cv_file(args.cv, max_chars=cfg.audits.max_cv_chars) if args.cv else None

        runtime = CareerAgentRuntime(
            ai=AIClient(force_mock=args.mock, model_routing=cfg.models),
            search=WebSearchTool(
                force_mock=args.mock,
                enable_public_apis=True if (args.live_jobs and not args.mock) else None,
                data_sources=cfg.data_sources,
            ),
            config=cfg,
        )

        mode = args.mode
        result: Any

        if mode == "cv-audit":
            if not cv_text:
                raise ValueError("--cv is required for --mode cv-audit")
            if profile is not None:
                enriched, extracted = runtime.enrich_profile_with_cv(profile, cv_text)
                result = {"profile": enriched, "skills": extracted}
            else:
                result = {"skills": runtime.analyze_cv(cv_text)}

        elif mode == "diagnostic":
            if profile is None:
                raise ValueError("--profile is required for --mode diagnostic")
            result = {
                "questions": runtime.generate_diagnostic_questions(
                    profile, num_questions=args.num_questions
                )
            }

        elif mode == "roles":
            if profile is None:
                raise ValueError("--profile is required for --mode roles")
            if cv_text:
                profile, _ = runtime.enrich_profile_with_cv(profile, cv_text)
            result = {"roles": runtime.suggest_roles(profile, num_roles=args.num_roles)}

        elif mode == "roadmap":
            if profile is None:
                raise ValueError("--profile is required for --mode roadmap")
            if not args.role:
                raise ValueError("--role is required for --mode roadmap")
            hours = args.hours if args.hours is not None else (profile.get("availability_hours_per_week") or 8)
            result = {
                "roadmap": runtime.make_roadmap(
                    profile, args.role, hours_per_week=hours, horizon_months=args.horizon
                )
            }

        elif mode == "opportunities":
            if not args.role:
                raise ValueError("--role is required for --mode opportunities")
            loc = args.location if args.location is not None else (profile.get("location_preference") if profile else None)
            result = runtime.find_opportunities(args.role, location=loc)

        elif mode == "cert-cost":
            if not args.cert:
                raise ValueError("--cert is required for --mode cert-cost")
            budget = args.budget if args.budget is not None else (profile.get("certification_budget_usd") if profile else None)
            result = runtime.verify_certification_cost(args.cert, budget_usd=budget)

        elif mode == "write-cv":
            if profile is None:
                raise ValueError("--profile is required for --mode write-cv")
            if not args.role:
                raise ValueError("--role is required for --mode write-cv")
            result = runtime.write_cv(profile, args.role, tone=args.tone)

        else:  # pipeline
            if profile is None:
                raise ValueError("--profile is required for --mode pipeline")
            result = runtime.run_pipeline(
                profile,
                cv_text=cv_text,
                num_diagnostic_questions=args.num_questions,
                num_roles=args.num_roles,
                hours_per_week=args.hours,
                horizon_months=args.horizon,
                include_cv_generation=not args.no_cv_gen,
                cv_tone=args.tone,
            )

        if args.output is not None:
            save_json_atomic(args.output, result)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
