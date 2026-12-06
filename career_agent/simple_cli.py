"""Simple, short CLI entrypoint (`career`) centered on a target career."""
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

from career_agent.agent import CareerAgentRuntime, demo_flow
from career_agent.ai_client import AIClient
from career_agent.config import CareerAgentConfig
from career_agent.document_io import extract_cv_text
from career_agent.models.profile import PostProfile
from career_agent.search_tool import WebSearchTool
from career_agent.storage import save_json_atomic

DEFAULT_CONFIG_PATH = Path("career_agent.config.json")
DEFAULT_PROFILE_PATH = Path("outputs/profile.json")
_SUBCOMMANDS = {"run", "jobs", "audit", "roadmap", "cv", "cert", "discover", "demo"}


def _read_cv(path: Path, max_chars: int) -> str:
    return extract_cv_text(path, max_chars=max_chars)


def _build_profile(
    *,
    target: Optional[str],
    profile_path: Optional[Path],
    skills_csv: Optional[str],
    hours: Optional[int],
    budget: Optional[int],
    location: Optional[str],
) -> Dict[str, Any]:
    if profile_path is not None:
        if not profile_path.is_file():
            raise FileNotFoundError(f"Profile file not found: {profile_path}")
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Profile JSON must be an object")
    elif DEFAULT_PROFILE_PATH.is_file():
        raw = json.loads(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    else:
        raw = {
            "learner_id": "local_user",
            "name": "Candidate",
            "skills": [],
            "availability_hours_per_week": hours or 8,
            "career_goal": target or "Career transition",
        }

    if target:
        raw["career_goal"] = target
    if skills_csv:
        parsed_skills = [s.strip() for s in skills_csv.split(",") if s.strip()]
        if parsed_skills:
            raw["skills"] = parsed_skills
    if hours is not None:
        raw["availability_hours_per_week"] = hours
    if budget is not None:
        raw["certification_budget_usd"] = budget
    if location is not None:
        raw["location_preference"] = location

    return PostProfile.model_validate(raw).model_dump()


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, help="Path to career_agent.config.json (auto-detected if present).")
    p.add_argument("--profile", type=Path, help="Optional profile JSON (defaults to outputs/profile.json or built from target).")
    p.add_argument("--cv", type=Path, help="Optional plain-text CV (.txt) file.")
    p.add_argument("--skills", type=str, help="Comma-separated skills (e.g. 'Python,SQL,Excel').")
    p.add_argument("--hours", type=int, help="Weekly hours available (1-168).")
    p.add_argument("--horizon", type=int, default=6, help="Roadmap horizon in months (default: 6).")
    p.add_argument("--budget", type=int, help="Certification budget in USD.")
    p.add_argument("--location", type=str, help="Preferred location (e.g. Remote, Paris).")
    p.add_argument("--tone", type=str, default="professional", help="CV tone.")
    p.add_argument("--live-jobs", action="store_true", help="Enable scraping-free public job APIs.")
    p.add_argument("--mock", action="store_true", help="Force offline deterministic mock mode.")
    p.add_argument("--out", type=Path, help="Save JSON output atomically to this file.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="career",
        description="Simple CareerAgent CLI. Example: career \"Data Analyst\" --mock",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run full career pipeline for a target career.")
    p_run.add_argument("target", nargs="?", help="Target career/role (e.g. 'Data Analyst').")
    _add_common_flags(p_run)

    p_jobs = sub.add_parser("jobs", help="Search verified job opportunities for a target career.")
    p_jobs.add_argument("target", help="Target career/role.")
    _add_common_flags(p_jobs)

    p_audit = sub.add_parser("audit", help="Forensic audit of a CV (.pdf, .docx, .odt, .rtf, .html, .txt, .md).")
    p_audit.add_argument("cv_file", type=Path, help="Path to CV file.")
    _add_common_flags(p_audit)

    p_discover = sub.add_parser("discover", help="Discover and add skills via targeted Q&A when you have no CV.")
    p_discover.add_argument("target", nargs="?", help="Optional target career/role.")
    p_discover.add_argument("--answers", type=str, help="Optional JSON list of answers for non-interactive mode.")
    _add_common_flags(p_discover)

    p_road = sub.add_parser("roadmap", help="Generate a time-coherent learning roadmap.")
    p_road.add_argument("target", help="Target career/role.")
    _add_common_flags(p_road)

    p_cv = sub.add_parser("cv", help="Generate a fact-locked ATS CV for a target career.")
    p_cv.add_argument("target", help="Target career/role.")
    _add_common_flags(p_cv)

    p_cert = sub.add_parser("cert", help="Verify official certification pricing.")
    p_cert.add_argument("name", help="Certification name.")
    _add_common_flags(p_cert)

    p_demo = sub.add_parser("demo", help="Run quick offline demo.")
    p_demo.add_argument("--live-jobs", action="store_true", help="Use live public job APIs.")
    return parser


def _normalize_argv(argv: List[str]) -> List[str]:
    """Allow `career \"Data Analyst\" ...` as shorthand for `career run \"Data Analyst\" ...`."""
    if not argv:
        return ["run"]
    first = argv[0]
    if first in _SUBCOMMANDS or first in {"-h", "--help"}:
        return argv
    return ["run", *argv]


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(raw_argv))

    if args.command == "demo":
        demo_flow(use_real_model=False, use_real_search=bool(args.live_jobs))
        return 0

    if load_dotenv is not None and not getattr(args, "mock", False):
        load_dotenv()

    try:
        if args.config is not None:
            cfg = CareerAgentConfig.from_file(args.config)
        elif DEFAULT_CONFIG_PATH.is_file():
            cfg = CareerAgentConfig.from_file(DEFAULT_CONFIG_PATH)
        else:
            cfg = CareerAgentConfig()

        runtime = CareerAgentRuntime(
            ai=AIClient(force_mock=args.mock, model_routing=cfg.models),
            search=WebSearchTool(
                force_mock=args.mock,
                enable_public_apis=True if (args.live_jobs and not args.mock) else None,
                data_sources=cfg.data_sources,
            ),
            config=cfg,
        )

        cmd = args.command
        result: Any

        if cmd == "audit":
            cv_text = _read_cv(args.cv_file, max_chars=cfg.audits.max_cv_chars)
            result = runtime.analyze_cv(cv_text)
        elif cmd == "discover":
            target = getattr(args, "target", None)
            profile = _build_profile(
                target=target,
                profile_path=args.profile,
                skills_csv=args.skills,
                hours=args.hours,
                budget=args.budget,
                location=args.location,
            )
            questions = runtime.generate_skill_discovery_questions(
                profile, target_career=target, num_questions=4
            )
            qa_pairs: List[Dict[str, str]] = []
            if getattr(args, "answers", None):
                raw_answers = json.loads(args.answers)
                if not isinstance(raw_answers, list):
                    raise ValueError("--answers must be a JSON array of strings")
                for q_obj, ans in zip(questions, raw_answers):
                    ans_str = str(ans).strip()
                    if ans_str:
                        qa_pairs.append({"question": q_obj["question"], "answer": ans_str})
            else:
                for idx, q_obj in enumerate(questions, start=1):
                    ans_str = input(f"[{idx}/{len(questions)}] {q_obj['question']} ").strip()
                    if ans_str:
                        qa_pairs.append({"question": q_obj["question"], "answer": ans_str})
            if qa_pairs:
                profile, extracted = runtime.discover_skills_from_answers(profile, qa_pairs)
            else:
                extracted = []
            result = {"profile": profile, "discovered_skills": extracted, "questions": questions}
        elif cmd == "jobs":
            result = runtime.find_opportunities(args.target, location=args.location)
        elif cmd == "cert":
            result = runtime.verify_certification_cost(args.name, budget_usd=args.budget)
        else:
            target = getattr(args, "target", None)
            profile = _build_profile(
                target=target,
                profile_path=args.profile,
                skills_csv=args.skills,
                hours=args.hours,
                budget=args.budget,
                location=args.location,
            )
            cv_text = _read_cv(args.cv, max_chars=cfg.audits.max_cv_chars) if args.cv else None
            if cv_text and cmd in {"roadmap", "cv"}:
                profile, _ = runtime.enrich_profile_with_cv(profile, cv_text)

            if cmd == "roadmap":
                result = runtime.make_roadmap(
                    profile,
                    target,
                    hours_per_week=args.hours or profile.get("availability_hours_per_week") or 8,
                    horizon_months=args.horizon,
                )
            elif cmd == "cv":
                result = runtime.write_cv(profile, target, tone=args.tone)
            else:
                result = runtime.run_pipeline(
                    profile,
                    cv_text=cv_text,
                    hours_per_week=args.hours,
                    horizon_months=args.horizon,
                    cv_tone=args.tone,
                )

        if getattr(args, "out", None) is not None:
            payload = result if isinstance(result, dict) else {"result": result}
            save_json_atomic(args.out, payload)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
