"""Interactive CLI survey for collecting a structured user career profile."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional


def _ask_int(
    prompt: str,
    default: int = 0,
    *,
    min_value: int = 0,
    max_value: Optional[int] = None,
    ask_fn: Optional[Callable[[str], str]] = None,
    max_attempts: int = 10,
) -> int:
    ask = ask_fn or input
    for _ in range(max_attempts):
        raw = ask(prompt).strip()
        if raw == "":
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  -> Merci d'entrer un nombre entier valide (ex: 8). Réessaie.")
            continue

        if value < min_value:
            print(f"  -> La valeur doit être >= {min_value}. Réessaie.")
            continue
        if max_value is not None and value > max_value:
            print(f"  -> La valeur doit être <= {max_value}. Réessaie.")
            continue
        return value

    raise ValueError(f"Trop de tentatives invalides pour la saisie entière ({prompt!r}).")


def run_career_survey(ask_fn: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
    """Collect the 10-question baseline career survey cleanly into profile fields."""
    ask = ask_fn or input
    print("\n--- Diagnostic Carrière IA (2026) ---\n")

    job_title = ask("[1/10] Ton poste actuel (ou 'aucun') ? ").strip()
    skills_raw = ask("[2/10] Tes compétences techniques, séparées par des virgules (ex: Python, SQL, Excel) ? ").strip()
    interests = ask("[3/10] Tes principaux centres d'intérêt (ex: IA, Cybersécurité, Cloud, Management) ? ").strip()
    work_style = ask("[4/10] Style de travail préféré (Technique, Stratégie, Management) ? ").strip()
    hours_per_week = _ask_int(
        "[5/10] Heures par semaine disponibles pour te former (0-168, défaut 5) ? ",
        default=5,
        min_value=0,
        max_value=168,
        ask_fn=ask,
    )
    budget = _ask_int(
        "[6/10] Budget annuel max pour des certifications, en USD (0 si aucun) ? ",
        default=0,
        min_value=0,
        max_value=1_000_000,
        ask_fn=ask,
    )
    learning_format = ask("[7/10] Format d'apprentissage préféré (Vidéo, Documentation, Projets) ? ").strip()
    career_goal = ask("[8/10] Objectif de poste/salaire visé à 1-5 ans ? ").strip()
    location_pref = ask("[9/10] Préférence de localisation (Remote, Local, International) ? ").strip()
    risk_tolerance = ask("[10/10] Tolérance au risque (Emploi stable ou Startup à forte croissance) ? ").strip()

    skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

    return {
        "experience_summary": (
            f"Poste actuel : {job_title or 'aucun'}. "
            f"Format d'apprentissage préféré : {learning_format or 'non précisé'}. "
            f"Intérêts : {interests or 'non précisés'}."
        ),
        "skills": skills,
        "availability_hours_per_week": hours_per_week,
        "career_goal": career_goal,
        "certification_budget_usd": budget,
        "location_preference": location_pref or None,
        "risk_tolerance": risk_tolerance or None,
        "work_style_preference": work_style or None,
        "learning_format_preference": learning_format or None,
    }
