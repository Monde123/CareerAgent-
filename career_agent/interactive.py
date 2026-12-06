"""Interactive entrypoint for CareerAgent v3.

Pipeline:
  1. Optional load of an existing saved profile OR 10-question fixed survey
  2. Deterministic skill self-rating (`rate_skill_levels`)
  3. Optional CV analysis (`enrich_profile_with_cv` — feeds directly into profile)
  4. Adaptive diagnostic follow-up questions (`generate_diagnostic_questions`)
  5. Role suggestion (`suggest_roles`)
  6. Time- & budget-aware learning roadmap (`make_roadmap`)
  7. Grounded job opportunities (`find_opportunities`)
  8. Budget-aware certification price verification (`verify_certification_cost`)
  9. Optional fact-locked ATS CV generation (`write_cv`)
 10. Optional atomic JSON export (`storage.py`)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.document_io import extract_cv_text
from career_agent.models.profile import PostProfile
from career_agent.search_tool import WebSearchTool
from career_agent.storage import load_profile, save_career_plan, save_profile
from career_agent.surveys import run_career_survey

DEFAULT_PROFILE_PATH = Path("outputs/profile.json")
DEFAULT_PLAN_PATH = Path("outputs/career_plan.json")
MAX_CV_FILE_BYTES = 500_000


def _read_cv_input(raw_input: str) -> str:
    """Read CV from .pdf/.docx/.odt/.rtf/.html/.txt/.md or return pasted text."""
    return extract_cv_text(raw_input, max_file_bytes=MAX_CV_FILE_BYTES)


def build_base_profile(existing_path: Optional[Path] = DEFAULT_PROFILE_PATH) -> PostProfile:
    """Load an existing profile if requested, or collect answers via interactive survey."""
    if existing_path and existing_path.is_file():
        reuse = input(f"Profil sauvegardé détecté ({existing_path}). Le charger ? (o/n) ").strip().lower()
        if reuse == "o":
            try:
                return load_profile(existing_path)
            except (ValueError, ValidationError, OSError) as exc:
                print(f"⚠️  Impossible de charger {existing_path} ({exc}). Nouveau questionnaire.\n")

    while True:
        raw = run_career_survey()
        name = input("Ton prénom/nom (pour le CV) ? ").strip() or "Utilisateur"
        english_level = (
            input("Niveau d'anglais estimé (A2, B1, B2, C1, natif — Enter pour ignorer) ? ").strip() or None
        )
        try:
            return PostProfile(
                learner_id="local_user",
                name=name,
                english_level=english_level,
                **raw,
            )
        except ValidationError as exc:
            print("\n⚠️  Certaines réponses ne sont pas valides :")
            for err in exc.errors():
                champ = ".".join(str(x) for x in err["loc"])
                print(f"   - {champ} : {err['msg']}")
            print("On recommence le questionnaire.\n")


def run_diagnostic(agent: CareerAgentRuntime, profile: PostProfile) -> PostProfile:
    """Enrich profile with deterministic skill ratings and adaptive diagnostic answers."""
    profile_dict = profile.model_dump()

    print("\n--- Auto-évaluation de niveau ---")
    skill_levels = (
        agent.rate_skill_levels(profile_dict["skills"], ask_fn=input)
        if profile_dict.get("skills")
        else {}
    )

    print("\n--- Quelques questions pour affiner le diagnostic ---")
    print("(générées à partir de ton profil pour cerner le vrai blocage et tes contraintes)\n")
    questions = agent.generate_diagnostic_questions(profile_dict, num_questions=4)

    notes = []
    for idx, q in enumerate(questions, start=1):
        answer = input(f"[{idx}/{len(questions)}] {q['question']} ").strip()
        notes.append(f"Q ({q['purpose']}): {q['question']}\nR: {answer}")

    enriched = {
        **profile_dict,
        "skill_levels": skill_levels,
        "diagnostic_notes": "\n\n".join(notes),
    }
    return PostProfile.model_validate(enriched)


def main() -> None:
    if load_dotenv is not None:
        load_dotenv()

    ai = AIClient()
    search = WebSearchTool()
    agent = CareerAgentRuntime(ai=ai, search=search)

    print(
        f"[Mode IA] {'réel (' + ai.provider + ')' if not ai.is_mock else 'MOCK — configure GEMINI_API_KEY ou GOOGLE_CLOUD_PROJECT'}"
    )
    print(
        f"[Mode recherche web] {'réel (Tavily)' if not search.is_mock else 'MOCK — configure TAVILY_API_KEY'}\n"
    )

    profile = build_base_profile()
    profile_dict = profile.model_dump()

    # Optional CV analysis BEFORE diagnostic & role recommendation so extracted skills enrich decisions
    has_cv = input("\nAs-tu un CV existant à analyser (.pdf, .docx, .odt, .txt, .rtf, .html) ? (o/n) ").strip().lower()
    if has_cv == "o":
        cv_raw = input("Chemin du fichier CV (ou colle le texte directement) : ")
        try:
            cv_text = _read_cv_input(cv_raw)
            if cv_text:
                print("\n=== Analyse du CV & enrichissement du profil ===")
                profile_dict, skills_found = agent.enrich_profile_with_cv(profile_dict, cv_text)
                profile = PostProfile.model_validate(profile_dict)
                print(json.dumps(skills_found, indent=2, ensure_ascii=False))
        except (ValueError, UnicodeDecodeError, OSError, RuntimeError) as exc:
            print(f"⚠️  Analyse CV ignorée : {exc}")
    elif not profile_dict.get("skills"):
        want_discover = input(
            "Pas de CV ? Veux-tu répondre à quelques questions précises pour identifier et ajouter tes compétences ? (o/n) "
        ).strip().lower()
        if want_discover == "o":
            print("\n=== Découverte guidée des compétences ===")
            disc_questions = agent.generate_skill_discovery_questions(
                profile_dict, target_career=profile_dict.get("career_goal"), num_questions=4
            )
            qa_pairs = []
            for idx, q in enumerate(disc_questions, start=1):
                ans = input(f"[{idx}/{len(disc_questions)}] {q['question']} ").strip()
                if ans:
                    qa_pairs.append({"question": q["question"], "answer": ans})
            if qa_pairs:
                profile_dict, discovered = agent.discover_skills_from_answers(profile_dict, qa_pairs)
                print("Compétences détectées :")
                print(json.dumps(discovered, indent=2, ensure_ascii=False))
            extra = input(
                "Souhaites-tu ajouter d'autres compétences manuellement (séparées par des virgules, sinon Entrée) ? "
            ).strip()
            if extra:
                merged = list(profile_dict.get("skills") or [])
                seen = {s.lower() for s in merged}
                for item in extra.split(","):
                    clean = item.strip()
                    if clean and clean.lower() not in seen:
                        merged.append(clean)
                        seen.add(clean.lower())
                profile_dict["skills"] = merged
            profile = PostProfile.model_validate(profile_dict)

    profile = run_diagnostic(agent, profile)
    profile_dict = profile.model_dump()

    print("\n=== Rôles suggérés ===")
    roles = agent.suggest_roles(profile_dict, num_roles=2)
    print(json.dumps(roles, indent=2, ensure_ascii=False))
    if not roles:
        print("Aucun rôle suggéré, arrêt.")
        return
    chosen_role = roles[0]["role"]

    print(f"\n=== Roadmap pour '{chosen_role}' ===")
    roadmap = agent.make_roadmap(
        profile_dict,
        chosen_role,
        hours_per_week=profile_dict.get("availability_hours_per_week") or 8,
        horizon_months=6,
    )
    print(json.dumps(roadmap, indent=2, ensure_ascii=False))

    print(f"\n=== Opportunités d'emploi pour '{chosen_role}' ===")
    opportunities = agent.find_opportunities(
        chosen_role, location=profile_dict.get("location_preference")
    )
    print(json.dumps(opportunities, indent=2, ensure_ascii=False))

    certs = roles[0].get("suggested_certifications") or []
    price_check = None
    if certs:
        print(f"\n=== Vérification du prix de : {certs[0]} ===")
        price_check = agent.verify_certification_cost(
            certs[0], budget_usd=profile_dict.get("certification_budget_usd")
        )
        print(json.dumps(price_check, indent=2, ensure_ascii=False))

    generated_cv = None
    want_cv = input("\nVeux-tu que je rédige un CV pour ce rôle ? (o/n) ").strip().lower()
    if want_cv == "o":
        print("\n=== CV généré ===")
        generated_cv = agent.write_cv(profile_dict, chosen_role)
        print(json.dumps(generated_cv, indent=2, ensure_ascii=False))

    save_choice = input("\nSauvegarder ton profil et ce plan en JSON local (outputs/) ? (o/n) ").strip().lower()
    if save_choice == "o":
        save_profile(profile, DEFAULT_PROFILE_PATH)
        save_career_plan(
            {
                "profile": profile_dict,
                "roles": roles,
                "chosen_role": chosen_role,
                "roadmap": roadmap,
                "opportunities": opportunities,
                "certification_check": price_check,
                "generated_cv": generated_cv,
            },
            DEFAULT_PLAN_PATH,
        )
        print(f"✅ Sauvegardé dans {DEFAULT_PROFILE_PATH} et {DEFAULT_PLAN_PATH}")

    print("\n" + "=" * 40)
    print("Plan de carrière terminé.")
    print("=" * 40)


if __name__ == "__main__":
    main()
