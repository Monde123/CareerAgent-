"""Shared isolated fixtures and test doubles (zero network, zero host env leakage)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import pytest
import requests


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee every test starts with zero external API keys or model overrides."""
    vars_to_clear = [
        "TAVILY_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "USE_REAL_GENAI",
        "LLM_MODEL_DEFAULT",
        "LLM_MODEL_ROLE_SUGGEST",
        "LLM_MODEL_ROADMAP",
        "LLM_MODEL_CV",
        "LLM_MODEL_DIAGNOSTIC",
        "LLM_MODEL_MARKET",
        "ENABLE_PUBLIC_JOB_APIS",
        "ATS_GREENHOUSE_TOKENS",
        "ATS_LEVER_SLUGS",
        "FRANCE_TRAVAIL_CLIENT_ID",
        "FRANCE_TRAVAIL_CLIENT_SECRET",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "ADZUNA_COUNTRY",
    ]
    for name in vars_to_clear:
        monkeypatch.delenv(name, raising=False)


@dataclass
class FakeUsage:
    prompt_token_count: int = 100
    candidates_token_count: int = 50


@dataclass
class FakeGenAIResponse:
    text: Optional[str]
    usage_metadata: Optional[FakeUsage] = None


class FakeGenAIModels:
    def __init__(self, handler: Callable[[str, str, Any], Any]):
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model, contents, config)


class FakeGenAIClient:
    """Drop-in isolated fake for google.genai.Client."""

    def __init__(self, handler: Callable[[str, str, Any], Any]):
        self.models = FakeGenAIModels(handler)


class FakeHTTPResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = ""):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)  # type: ignore[arg-type]

    def json(self) -> Any:
        if isinstance(self._json_data, Exception):
            raise self._json_data
        return self._json_data


class FakeHTTPSession:
    """Drop-in isolated fake for requests.Session."""

    def __init__(self, handler: Callable[[str, Dict[str, Any], int], Any]):
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def post(self, url: str, json: Dict[str, Any], timeout: int = 15) -> Any:
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return self._handler(url, json, timeout)


@pytest.fixture
def noop_sleep():
    recorded: List[float] = []

    def _sleep(seconds: float) -> None:
        recorded.append(seconds)

    return _sleep, recorded


@pytest.fixture
def best_case_profile() -> Dict[str, Any]:
    return {
        "learner_id": "learner_best_01",
        "name": "Camille Laurent",
        "email": "camille.laurent@example.org",
        "experience_summary": "3 ans en analyse opérations logistiques avec Python, SQL et automatisation reporting.",
        "experiences": [
            {
                "title": "Operations Reporting Analyst",
                "employer": "LogiFlow SAS",
                "start_date": "2023-03",
                "end_date": "2026-06",
                "achievements": [
                    "Automatisé 12 tableaux de bord SQL/Python",
                    "Réduit le temps de clôture hebdomadaire",
                ],
            }
        ],
        "skills": ["Python", "SQL", "Power BI", "Git"],
        "availability_hours_per_week": 10,
        "career_goal": "Devenir Analytics Engineer en CDI remote dans 6 mois",
        "privacy_consent": True,
        "potential_career_fields": ["Analytics Engineering", "Data Analysis"],
        "certification_budget_usd": 300,
        "location_preference": "Remote France",
        "risk_tolerance": "Emploi stable",
        "work_style_preference": "Technique",
        "english_level": "B2",
        "learning_format_preference": "Projets",
        "skill_levels": {"Python": "intermédiaire", "SQL": "avancé", "Power BI": "intermédiaire", "Git": "débutant"},
        "diagnostic_notes": "Objectif précis : passer sur dbt et modélisation entrepôt cloud.",
    }


@pytest.fixture
def middle_case_profile() -> Dict[str, Any]:
    return {
        "learner_id": "learner_mid_02",
        "name": "Samir Benali",
        "experience_summary": "2 ans support client N2, macros Excel et requêtes ponctuelles.",
        "skills": ["Excel", "Support client", "SQL basique"],
        "availability_hours_per_week": 6,
        "career_goal": "Évoluer vers un métier data mieux payé sans tout quitter tout de suite",
        "certification_budget_usd": 120,
        "location_preference": "Lyon",
        "risk_tolerance": "Modérée",
        "work_style_preference": "Technique",
        "english_level": "B1",
    }


@pytest.fixture
def worst_case_minimal_profile() -> Dict[str, Any]:
    return {
        "learner_id": "u_min",
        "name": "Sans Expérience",
        "experience_summary": "",
        "skills": [],
        "availability_hours_per_week": 2,
        "career_goal": "",
        "certification_budget_usd": 0,
    }
