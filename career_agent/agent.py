"""CareerAgent multi-role runtime orchestrator.

Coordinates 6 specialized, schema-validated roles:
  1. Diagnostic Interviewer (`generate_diagnostic_questions`, `rate_skill_levels`)
  2. Forensic CV Auditor (`analyze_cv`, `enrich_profile_with_cv`)
  3. Career Strategist (`suggest_roles`)
  4. Curriculum Architect (`make_roadmap`)
  5. Market & Certification Analyst (`find_opportunities`, `verify_certification_cost`)
  6. Fact-Locked ATS CV Writer (`write_cv`)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

from pydantic import ValidationError

from career_agent import prompts
from career_agent.ai_client import AIClient
from career_agent.config import CareerAgentConfig
from career_agent.models.profile import PostProfile
from career_agent.schemas import (
    CertificationCostCheck,
    CVOutput,
    DiagnosticQuestionSet,
    OpportunitiesSummary,
    RoadmapOutput,
    RoleSuggestionList,
    SkillDiscoveryQuestionSet,
    SkillsExtraction,
)
from career_agent.search_tool import WebSearchTool

ALLOWED_CV_TONES = {"professional", "concise", "technical", "executive"}
_SKILL_LEVEL_ALIASES: Dict[str, str] = {
    "1": "débutant",
    "d": "débutant",
    "debutant": "débutant",
    "débutant": "débutant",
    "beginner": "débutant",
    "2": "intermédiaire",
    "i": "intermédiaire",
    "intermediaire": "intermédiaire",
    "intermédiaire": "intermédiaire",
    "intermediate": "intermédiaire",
    "3": "avancé",
    "a": "avancé",
    "avance": "avancé",
    "avancé": "avancé",
    "advanced": "avancé",
}
_PLACEHOLDER_HOSTS = {"example.com", "www.example.com", "localhost", "127.0.0.1"}

_PRICE_PATTERNS = [
    (re.compile(r"(?:US\$|\$)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:[.,]\d{1,2})?)", re.IGNORECASE), "USD"),
    (re.compile(r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:[.,]\d{1,2})?)\s*(?:USD|\$)", re.IGNORECASE), "USD"),
    (re.compile(r"(?:EUR|€)\s*(\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)", re.IGNORECASE), "EUR"),
    (re.compile(r"(\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\s*(?:EUR|€)", re.IGNORECASE), "EUR"),
    (re.compile(r"(?:GBP|£)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:[.,]\d{1,2})?)", re.IGNORECASE), "GBP"),
]


def _parse_money_amount(raw: str) -> Optional[float]:
    cleaned = raw.strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", cleaned):
        cleaned = cleaned.replace(",", "")
    elif "," in cleaned and "." not in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) == 3:
            cleaned = "".join(parts)
        else:
            cleaned = cleaned.replace(",", ".")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if value >= 0 else None


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} cannot be empty or whitespace")
    return value.strip()


def _detect_billing_model(text: str) -> str:
    low = text.lower()
    if any(tok in low for tok in ("/month", "per month", "monthly", "par mois", "/mois")):
        return "subscription_monthly"
    if any(tok in low for tok in ("/year", "per year", "annual", "annuel", "/an")):
        return "subscription_annual"
    if any(tok in low for tok in ("exam fee", "registration fee", "voucher", "one-time", "frais d'examen")):
        return "one_time"
    has_free_trial = "free trial" in low or "essai gratuit" in low
    if not has_free_trial and any(tok in low for tok in ("100% free", "completely free", "entièrement gratuit", "gratuit", "free")):
        return "free"
    return "unknown"


def _extract_grounded_price(results: List[Dict[str, Any]]) -> Tuple[bool, Optional[float], Optional[str], str, List[str]]:
    """Extract conservative grounded price information from real search snippets."""
    matches: List[Tuple[float, str, str, str]] = []
    source_urls: List[str] = []

    for item in results:
        url = str(item.get("url") or "").strip()
        text = f"{item.get('title', '')} {item.get('snippet', '')}"
        if not url:
            continue
        item_matched = False
        for pattern, currency in _PRICE_PATTERNS:
            for m in pattern.finditer(text):
                amount = _parse_money_amount(m.group(1))
                if amount is None:
                    continue
                billing = _detect_billing_model(text)
                matches.append((amount, currency, billing, url))
                item_matched = True
        if item_matched and url not in source_urls:
            source_urls.append(url)

    non_zero = [entry for entry in matches if entry[0] > 0]
    chosen = non_zero[0] if non_zero else (matches[0] if matches else None)
    if chosen is not None:
        amount, currency, billing, _ = chosen
        if billing == "unknown":
            billing = "free" if amount == 0.0 else "one_time"
        return True, amount, currency, billing, source_urls

    # Check explicit free mention when no monetary amount appeared
    for item in results:
        url = str(item.get("url") or "").strip()
        text = f"{item.get('title', '')} {item.get('snippet', '')}"
        if _detect_billing_model(text) == "free":
            if url and url not in source_urls:
                source_urls.append(url)
            return True, 0.0, "USD", "free", source_urls

    return False, None, None, "unknown", []


class CareerAgentRuntime:
    def __init__(
        self,
        ai: Optional[AIClient] = None,
        search: Optional[WebSearchTool] = None,
        config: Optional[Union[CareerAgentConfig, Dict[str, Any], str, Path]] = None,
    ):
        self.config = CareerAgentConfig.from_optional(config)
        self.ai = ai or AIClient(model_routing=self.config.models)
        self.search = search or WebSearchTool(data_sources=self.config.data_sources)

    def _validate_profile(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(profile, dict):
            raise ValueError("profile must be a dictionary")
        parsed = PostProfile.model_validate(profile)
        return parsed.model_dump()

    # ---- 1. Adaptive Diagnostic ----
    def generate_diagnostic_questions(
        self, profile: Dict[str, Any], num_questions: int = 4
    ) -> List[Dict[str, str]]:
        """Return validated, profile-specific diagnostic questions."""
        if not isinstance(num_questions, int) or num_questions < 1 or num_questions > 10:
            raise ValueError("num_questions must be an integer between 1 and 10")
        validated_profile = self._validate_profile(profile)
        prompt = prompts.apply_audit_customization(
            prompts.build_diagnostic_questions_prompt(validated_profile, num_questions),
            "diagnostic_questions",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(
            prompt, DiagnosticQuestionSet, task_type="diagnostic_questions"
        )
        return [q.model_dump() for q in result.questions[:num_questions]]

    @staticmethod
    def rate_skill_levels(
        skills: List[str],
        ask_fn: Optional[Callable[[str], str]] = None,
        *,
        max_attempts_per_skill: int = 5,
    ) -> Dict[str, str]:
        """Deterministic skill level self-assessment with normalization and infinite-loop protection."""
        if max_attempts_per_skill < 1:
            raise ValueError("max_attempts_per_skill must be >= 1")
        ask = ask_fn or input

        levels: Dict[str, str] = {}
        seen = set()

        for raw_skill in skills:
            if not isinstance(raw_skill, str):
                raise ValueError("Each skill must be a string")
            skill = raw_skill.strip()
            if not skill or skill.lower() in seen:
                continue
            seen.add(skill.lower())

            accepted = False
            for _ in range(max_attempts_per_skill):
                answer = ask(
                    f"  Niveau en '{skill}' (1=débutant / 2=intermédiaire / 3=avancé) ? "
                ).strip().lower()
                canonical = _SKILL_LEVEL_ALIASES.get(answer)
                if canonical:
                    levels[skill] = canonical
                    accepted = True
                    break
                print("  -> Réponds par : débutant (1), intermédiaire (2), ou avancé (3).")

            if not accepted:
                raise ValueError(
                    f"Impossible d'obtenir un niveau valide pour '{skill}' "
                    f"après {max_attempts_per_skill} tentative(s)."
                )
        return levels

    # ---- 2. Forensic CV Analysis ----
    def analyze_cv(self, cv_text: str, *, max_chars: Optional[int] = None) -> List[Dict[str, Any]]:
        """Extract strictly evidenced skills from a CV text with binary & size guards."""
        effective_max = max_chars if max_chars is not None else self.config.audits.max_cv_chars
        if not isinstance(cv_text, str) or not cv_text.strip():
            raise ValueError("cv_text est vide : rien à analyser.")
        stripped = cv_text.strip()
        if stripped.startswith("%PDF-") or "\x00" in stripped:
            raise ValueError(
                "cv_text semble être un fichier binaire/PDF brut. "
                "Extrais d'abord le texte en clair avant l'analyse."
            )
        if len(stripped) > effective_max:
            raise ValueError(
                f"cv_text dépasse la limite de {effective_max} caractères ({len(stripped)} reçus)."
            )

        prompt = prompts.apply_audit_customization(
            prompts.build_cv_analysis_prompt(stripped),
            "cv_analysis",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(prompt, SkillsExtraction, task_type="cv_analysis")

        deduped: Dict[str, Dict[str, Any]] = {}
        for item in result.skills:
            dumped = item.model_dump()
            key = dumped["skill"].lower()
            if key not in deduped:
                deduped[key] = dumped
            else:
                existing_ev = deduped[key]["evidence"]
                for ev in dumped["evidence"]:
                    if ev not in existing_ev:
                        existing_ev.append(ev)
                if deduped[key]["years_experience"] is None and dumped["years_experience"] is not None:
                    deduped[key]["years_experience"] = dumped["years_experience"]
        return list(deduped.values())

    def enrich_profile_with_cv(
        self, profile: Dict[str, Any], cv_text: str
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Analyze CV text and merge extracted evidenced skills into a copy of the profile."""
        validated = PostProfile.model_validate(profile)
        extracted = self.analyze_cv(cv_text)
        enriched = validated.merge_cv_skills(extracted)
        return enriched.model_dump(), extracted

    def generate_skill_discovery_questions(
        self,
        profile: Dict[str, Any],
        target_career: Optional[str] = None,
        num_questions: int = 4,
    ) -> List[Dict[str, str]]:
        """Generate targeted questions to uncover skills when the user has no CV."""
        if not isinstance(num_questions, int) or num_questions < 1 or num_questions > 8:
            raise ValueError("num_questions must be an integer between 1 and 8")
        validated_profile = self._validate_profile(profile)
        prompt = prompts.apply_audit_customization(
            prompts.build_skill_discovery_questions_prompt(
                validated_profile, target_career=target_career, num_questions=num_questions
            ),
            "skill_discovery_questions",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(
            prompt, SkillDiscoveryQuestionSet, task_type="skill_discovery_questions"
        )
        return [q.model_dump() for q in result.questions[:num_questions]]

    def discover_skills_from_answers(
        self,
        profile: Dict[str, Any],
        qa_pairs: List[Dict[str, str]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Extract fact-locked skills from user Q&A answers and merge into a copy of profile."""
        if not qa_pairs:
            raise ValueError("qa_pairs cannot be empty")
        validated = PostProfile.model_validate(profile)
        prompt = prompts.apply_audit_customization(
            prompts.build_skills_from_answers_prompt(qa_pairs, validated.model_dump()),
            "skills_from_answers",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(
            prompt, SkillsExtraction, task_type="skills_from_answers"
        )
        extracted = [item.model_dump() for item in result.skills]
        enriched = validated.merge_cv_skills(extracted)
        return enriched.model_dump(), extracted

    # ---- 3. Career Role Suggestions ----
    def suggest_roles(self, profile: Dict[str, Any], num_roles: int = 2) -> List[Dict[str, Any]]:
        if not isinstance(num_roles, int) or num_roles < 1 or num_roles > 5:
            raise ValueError("num_roles must be an integer between 1 and 5")
        validated_profile = self._validate_profile(profile)
        prompt = prompts.apply_audit_customization(
            prompts.build_role_suggestion_prompt(validated_profile, num_roles),
            "role_suggestion",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(
            prompt, RoleSuggestionList, task_type="role_suggestion"
        )

        unique_roles: List[Dict[str, Any]] = []
        seen = set()
        for role_obj in result.roles:
            dumped = role_obj.model_dump()
            key = dumped["role"].lower()
            if key in seen:
                continue
            seen.add(key)
            unique_roles.append(dumped)
            if len(unique_roles) >= num_roles:
                break
        return unique_roles

    # ---- 4. Learning Roadmap ----
    def make_roadmap(
        self,
        profile: Dict[str, Any],
        selected_role: str,
        hours_per_week: int = 8,
        horizon_months: int = 6,
    ) -> Dict[str, Any]:
        validated_profile = self._validate_profile(profile)
        clean_role = _require_non_empty(selected_role, "selected_role")
        if not isinstance(hours_per_week, int) or hours_per_week < 1 or hours_per_week > 168:
            raise ValueError("hours_per_week must be an integer between 1 and 168")
        if not isinstance(horizon_months, int) or horizon_months < 1 or horizon_months > 60:
            raise ValueError("horizon_months must be an integer between 1 and 60")

        prompt = prompts.apply_audit_customization(
            prompts.build_roadmap_prompt(
                validated_profile, clean_role, hours_per_week, horizon_months
            ),
            "roadmap",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(prompt, RoadmapOutput, task_type="roadmap")
        roadmap_dict = result.roadmap.model_dump()

        # In real (non-mock) mode, strip placeholder example.com/localhost URLs so users never get dead demo links.
        if not self.ai.is_mock:
            for milestone in roadmap_dict.get("milestones", []):
                cleaned_resources = []
                for res in milestone.get("recommended_resources", []):
                    host = urlparse(res.get("url", "")).netloc.lower()
                    if host not in _PLACEHOLDER_HOSTS:
                        cleaned_resources.append(res)
                milestone["recommended_resources"] = cleaned_resources

        return roadmap_dict

    # ---- 5. Grounded Market & Certification Verification ----
    def find_opportunities(
        self, role: str, location: Optional[str] = None, max_results: int = 5
    ) -> Dict[str, Any]:
        clean_role = _require_non_empty(role, "role")
        if not isinstance(max_results, int) or max_results < 1 or max_results > 20:
            raise ValueError("max_results must be an integer between 1 and 20")

        search_resp = self.search.search_job_offers_with_meta(
            clean_role, location=location, max_results=max_results
        )

        if search_resp.error:
            return {
                "opportunities_summary": (
                    f"La recherche d'opportunités pour '{clean_role}' a échoué : {search_resp.error}."
                ),
                "opportunities": [],
                "sources_used": [],
                "_search_was_mock": False,
                "_search_cached": False,
                "_dropped_ungrounded_urls": [],
                "providers_used": search_resp.providers_used,
                "provider_warnings": search_resp.provider_errors,
                "search_error": search_resp.error,
                "status": "error",
            }

        if not search_resp.results:
            return {
                "opportunities_summary": (
                    f"Aucune offre trouvée dans les résultats pour '{clean_role}'."
                ),
                "opportunities": [],
                "sources_used": [],
                "_search_was_mock": search_resp.is_mock,
                "_search_cached": search_resp.cached,
                "_dropped_ungrounded_urls": [],
                "providers_used": search_resp.providers_used,
                "provider_warnings": search_resp.provider_errors,
                "search_error": None,
                "status": "mock" if search_resp.is_mock else "empty",
            }

        prompt = prompts.apply_audit_customization(
            prompts.build_opportunity_summary_prompt(clean_role, search_resp.results),
            "opportunity_summary",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(
            prompt, OpportunitiesSummary, task_type="opportunity_summary"
        )
        out = result.model_dump()

        if search_resp.is_mock:
            out["opportunities"] = []
            out["sources_used"] = []
            out["_dropped_ungrounded_urls"] = []
        else:
            allowed_urls = {
                str(item.get("url", "")).strip()
                for item in search_resp.results
                if item.get("url")
            }
            dropped: List[str] = []

            grounded_opps = []
            for opp in out.get("opportunities", []):
                if opp["url"] in allowed_urls:
                    grounded_opps.append(opp)
                else:
                    dropped.append(opp["url"])

            grounded_sources = []
            for src in out.get("sources_used", []):
                if src in allowed_urls:
                    if src not in grounded_sources:
                        grounded_sources.append(src)
                elif src not in dropped:
                    dropped.append(src)

            for opp in grounded_opps:
                if opp["url"] not in grounded_sources:
                    grounded_sources.append(opp["url"])

            out["opportunities"] = grounded_opps
            out["sources_used"] = grounded_sources
            out["_dropped_ungrounded_urls"] = dropped

        out["_search_was_mock"] = search_resp.is_mock
        out["_search_cached"] = search_resp.cached
        out["providers_used"] = search_resp.providers_used
        out["provider_warnings"] = search_resp.provider_errors
        out["search_error"] = None
        out["status"] = "mock" if search_resp.is_mock else "ok"
        return out

    def verify_certification_cost(
        self,
        certification_name: str,
        *,
        budget_usd: Optional[int] = None,
        max_results: int = 3,
    ) -> Dict[str, Any]:
        clean_cert = _require_non_empty(certification_name, "certification_name")
        if budget_usd is not None and budget_usd < 0:
            raise ValueError("budget_usd cannot be negative")

        search_resp = self.search.search_certification_price_with_meta(
            clean_cert, max_results=max_results
        )

        if search_resp.error:
            check = CertificationCostCheck(
                certification=clean_cert,
                status="error",
                official_price_found=False,
                price_amount=None,
                currency=None,
                billing_model="unknown",
                price_summary=f"Impossible de vérifier le prix (erreur recherche : {search_resp.error}).",
                within_budget=None,
                source_urls=[],
                search_results=[],
                is_mock=False,
                search_error=search_resp.error,
            )
            return check.model_dump()

        if search_resp.is_mock:
            check = CertificationCostCheck(
                certification=clean_cert,
                status="mock",
                official_price_found=False,
                price_amount=None,
                currency=None,
                billing_model="unknown",
                price_summary="[MOCK] Recherche simulée (TAVILY_API_KEY manquante) — prix non vérifié.",
                within_budget=None,
                source_urls=[],
                search_results=search_resp.results,
                is_mock=True,
                search_error=None,
            )
            return check.model_dump()

        found, amount, currency, billing, urls = _extract_grounded_price(search_resp.results)
        within_budget: Optional[bool] = None
        if found and amount is not None and budget_usd is not None:
            if currency == "USD" or billing == "free":
                within_budget = amount <= float(budget_usd)

        if found:
            if billing == "free":
                summary = f"Option gratuite trouvée dans les résultats pour '{clean_cert}'."
            else:
                summary = f"Tarif relevé : {amount:.2f} {currency} ({billing}) via les résultats officiels."
            status = "verified"
        else:
            summary = (
                f"Aucun tarif explicite confirmé dans les extraits pour '{clean_cert}' ; "
                "vérifier directement les liens sources."
            )
            status = "unverified"

        check = CertificationCostCheck(
            certification=clean_cert,
            status=status,
            official_price_found=found,
            price_amount=amount,
            currency=currency,
            billing_model=billing,  # type: ignore[arg-type]
            price_summary=summary,
            within_budget=within_budget,
            source_urls=urls,
            search_results=search_resp.results,
            is_mock=False,
            search_error=None,
        )
        return check.model_dump()

    # ---- 6. Fact-Locked CV Writer ----
    def write_cv(
        self,
        profile: Dict[str, Any],
        selected_role: str,
        tone: str = "professional",
    ) -> Dict[str, Any]:
        validated_profile = self._validate_profile(profile)
        clean_role = _require_non_empty(selected_role, "selected_role")
        clean_tone = _require_non_empty(tone, "tone").lower()
        allowed_tones = set(self.config.audits.allowed_cv_tones) or ALLOWED_CV_TONES
        if clean_tone not in allowed_tones:
            raise ValueError(f"tone must be one of {sorted(allowed_tones)}, got {tone!r}")

        prompt = prompts.apply_audit_customization(
            prompts.build_cv_prompt(validated_profile, clean_role, clean_tone),
            "cv_writer",
            audit_config=self.config.audits,
        )
        result = self.ai.generate_structured(prompt, CVOutput, task_type="cv_writer")
        return result.model_dump()

    # ---- Full Composable Pipeline ----
    def run_pipeline(
        self,
        profile: Dict[str, Any],
        *,
        cv_text: Optional[str] = None,
        num_diagnostic_questions: int = 3,
        num_roles: int = 2,
        hours_per_week: Optional[int] = None,
        horizon_months: int = 6,
        max_opportunities: int = 5,
        include_cv_generation: bool = True,
        cv_tone: str = "professional",
    ) -> Dict[str, Any]:
        """Run the complete end-to-end headless CareerAgent pipeline on a profile."""
        working_profile = self._validate_profile(profile)
        cv_analysis: List[Dict[str, Any]] = []
        if cv_text and cv_text.strip():
            working_profile, cv_analysis = self.enrich_profile_with_cv(working_profile, cv_text)

        diagnostic_questions = self.generate_diagnostic_questions(
            working_profile, num_questions=num_diagnostic_questions
        )
        roles = self.suggest_roles(working_profile, num_roles=num_roles)
        chosen_role = roles[0]["role"]

        effective_hours = (
            hours_per_week
            if hours_per_week is not None
            else (working_profile.get("availability_hours_per_week") or 8)
        )
        roadmap = self.make_roadmap(
            working_profile,
            chosen_role,
            hours_per_week=effective_hours,
            horizon_months=horizon_months,
        )
        opportunities = self.find_opportunities(
            chosen_role,
            location=working_profile.get("location_preference"),
            max_results=max_opportunities,
        )

        certs = roles[0].get("suggested_certifications") or []
        certification_check = (
            self.verify_certification_cost(
                certs[0],
                budget_usd=working_profile.get("certification_budget_usd"),
            )
            if certs
            else None
        )

        generated_cv = (
            self.write_cv(working_profile, chosen_role, tone=cv_tone)
            if include_cv_generation
            else None
        )

        return {
            "profile": working_profile,
            "cv_analysis": cv_analysis,
            "diagnostic_questions": diagnostic_questions,
            "roles": roles,
            "chosen_role": chosen_role,
            "roadmap": roadmap,
            "opportunities": opportunities,
            "certification_check": certification_check,
            "generated_cv": generated_cv,
            "meta": {
                "ai_is_mock": self.ai.is_mock,
                "ai_provider": self.ai.provider,
                "search_is_mock": self.search.is_mock,
                "ai_stats": vars(self.ai.stats),
                "search_stats": vars(self.search.stats),
            },
        }


# ---- Demo ----
SAMPLE_PROFILE = {
    "learner_id": "user_123",
    "name": "Alex Exemple",
    "experience_summary": "1 an de stage support data, Python basique, un peu d'Excel",
    "skills": ["python", "excel"],
    "availability_hours_per_week": 8,
    "career_goal": "Devenir Data Analyst",
    "certification_budget_usd": 100,
    "english_level": "B1",
}


def demo_flow(use_real_model: bool = False, use_real_search: bool = False):
    """Automated non-interactive demonstration flow."""
    import json
    import os

    print("=== Démo CareerAgent (v3 : rôles optimisés + grounded verification) ===\n")
    ai = AIClient(force_mock=not use_real_model)
    search = WebSearchTool(force_mock=not use_real_search)
    agent = CareerAgentRuntime(ai=ai, search=search)

    print(f"[Mode IA] {'réel (' + ai.provider + ')' if not ai.is_mock else 'MOCK (pas de clé configurée)'}")
    print(f"[Mode recherche web] {'réel (Tavily)' if not search.is_mock else 'MOCK (pas de TAVILY_API_KEY)'}\n")

    sample_cv_text = "Alex Exemple - Stage support data 2023. Compétences: Python, Excel, requêtes SQL basiques."
    print("0) Analyse du CV existant & enrichissement profil...")
    try:
        enriched_profile, skills_found = agent.enrich_profile_with_cv(SAMPLE_PROFILE, sample_cv_text)
    except ValidationError as e:
        print("Profil invalide :\n", e.json())
        return
    print(json.dumps(skills_found, indent=2, ensure_ascii=False))

    print("\n1) Questions de diagnostic adaptatif...")
    questions = agent.generate_diagnostic_questions(enriched_profile, num_questions=3)
    print(json.dumps(questions, indent=2, ensure_ascii=False))

    print("\n2) Suggestion de rôles...")
    roles = agent.suggest_roles(enriched_profile, num_roles=2)
    print(json.dumps(roles, indent=2, ensure_ascii=False))
    if not roles:
        print("Aucun rôle retourné, arrêt de la démo.")
        return
    chosen = roles[0]["role"]

    print(f"\n3) Roadmap pour '{chosen}'...")
    roadmap = agent.make_roadmap(enriched_profile, chosen, hours_per_week=8, horizon_months=6)
    print(json.dumps(roadmap, indent=2, ensure_ascii=False))

    print(f"\n4) Recherche d'opportunités réelles pour '{chosen}'...")
    opportunities = agent.find_opportunities(chosen)
    print(json.dumps(opportunities, indent=2, ensure_ascii=False))

    print("\n5) Vérification du prix d'une certification suggérée...")
    certs = roles[0].get("suggested_certifications") or []
    if certs:
        price_check = agent.verify_certification_cost(
            certs[0], budget_usd=enriched_profile.get("certification_budget_usd")
        )
        print(json.dumps(price_check, indent=2, ensure_ascii=False))

    print("\nDémo terminée.")


if __name__ == "__main__":
    demo_flow()
