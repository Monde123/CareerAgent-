"""Resilient LLM client supporting Gemini (Developer API & Vertex AI), model routing,
strict JSON extraction, Pydantic schema repair, telemetry, and deterministic mocks.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, ValidationError
import requests

from career_agent.config import ModelRoutingConfig

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except Exception:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    GENAI_AVAILABLE = False

T = TypeVar("T", bound=BaseModel)

TASK_MODEL_ENV_MAP: Dict[str, Tuple[str, str]] = {
    "role_suggestion": ("LLM_MODEL_ROLE_SUGGEST", "gemini-2.5-pro"),
    "roadmap": ("LLM_MODEL_ROADMAP", "gemini-2.5-pro"),
    "cv_analysis": ("LLM_MODEL_CV", "gemini-2.5-flash"),
    "cv_writer": ("LLM_MODEL_CV", "gemini-2.5-flash"),
    "diagnostic_questions": ("LLM_MODEL_DIAGNOSTIC", "gemini-2.5-flash"),
    "skill_discovery_questions": ("LLM_MODEL_DIAGNOSTIC", "gemini-2.5-flash"),
    "skills_from_answers": ("LLM_MODEL_CV", "gemini-2.5-flash"),
    "opportunity_summary": ("LLM_MODEL_MARKET", "gemini-2.5-flash"),
}

_ROLE_HEADER_RE = re.compile(r"^\s*\[ROLE:\s*([a-z_]+)\]", re.IGNORECASE)
_COUNT_ROLES_RE = re.compile(r"propose\s+exactly\s+(\d+)\s+.*roles?", re.IGNORECASE)
_COUNT_QUESTIONS_RE = re.compile(r"generate\s+exactly\s+(\d+)\s+targeted", re.IGNORECASE)
_SELECTED_ROLE_RE = re.compile(r'into\s+"([^"]+)"|role\s+"([^"]+)"', re.IGNORECASE)
_HORIZON_RE = re.compile(r"over\s+(\d+)\s+month|horizon_months=(\d+)", re.IGNORECASE)
_HOURS_RE = re.compile(r"at\s+(\d+)\s+hour|available=(\d+)", re.IGNORECASE)


def _clean_env(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_xml_json(prompt: str, tag: str) -> Optional[Any]:
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE)
    match = pattern.search(prompt)
    if not match:
        return None
    raw = match.group(1).replace("<\\/", "</")
    try:
        return json.loads(raw)
    except Exception:
        return None


def _extract_json_object(raw_text: Optional[str]) -> Dict[str, Any]:
    """Parse a JSON object from LLM text, stripping optional markdown code fences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM returned an empty response")

    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"Response is not valid JSON object: {text[:160]!r}")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse JSON object from response: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object (dict), got {type(parsed).__name__}")
    return parsed


@dataclass
class AICallStats:
    total_calls: int = 0
    mock_calls: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    api_retries: int = 0
    schema_retries: int = 0
    failures: int = 0
    total_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class AIClient:
    """Wrapper over google.genai (Developer API or Vertex AI) with model routing,
    separate transport & schema retries, telemetry, optional caching, and clear mocks.
    """

    def __init__(
        self,
        project: Optional[str] = None,
        location: Optional[str] = None,
        model: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        client: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        enable_cache: bool = False,
        cache_ttl_seconds: int = 300,
        force_mock: bool = False,
        model_routing: Optional[ModelRoutingConfig] = None,
        session: Optional[Any] = None,
    ):
        routing = model_routing or ModelRoutingConfig()
        self.model_routing = routing
        effective_force_mock = force_mock or (routing.provider == "mock")

        self.project = None if effective_force_mock else (_clean_env(project) or _clean_env(os.getenv("GOOGLE_CLOUD_PROJECT")))
        self.location = _clean_env(location) or _clean_env(os.getenv("GOOGLE_CLOUD_LOCATION")) or "global"
        self.api_key = None if effective_force_mock else (
            _clean_env(api_key)
            or (_clean_env(os.getenv(routing.api_key_env)) if routing.api_key_env else None)
            or _clean_env(os.getenv("GEMINI_API_KEY"))
            or _clean_env(os.getenv("GOOGLE_API_KEY"))
        )
        self._explicit_model = _clean_env(model)
        self._default_env_model = _clean_env(routing.default_model) or _clean_env(os.getenv("LLM_MODEL_DEFAULT"))
        self.model = self._explicit_model or self._default_env_model or _clean_env(os.getenv("LLM_MODEL_ROLE_SUGGEST")) or "gemini-2.5-pro"

        self._sleep = sleep_fn or time.sleep
        self._http_session = session or requests.Session()
        self.enable_cache = enable_cache
        self.cache_ttl_seconds = max(0, int(cache_ttl_seconds))
        self._cache: Dict[Tuple[str, str, str], Tuple[float, Dict[str, Any]]] = {}
        self.stats = AICallStats()

        self.client = None if effective_force_mock else client
        self.provider = "mock"
        self.is_mock = True
        self.init_error: Optional[str] = None

        if effective_force_mock:
            return
        if client is not None:
            self.client = client
            self.provider = "injected"
            self.is_mock = False
        elif routing.provider == "openai_compatible":
            if not routing.base_url:
                self.init_error = "models.base_url is required when provider='openai_compatible'"
            else:
                self.provider = "openai_compatible"
                self.is_mock = False
        elif GENAI_AVAILABLE and self.api_key:
            try:
                self.client = genai.Client(api_key=self.api_key)
                self.provider = "gemini_api"
                self.is_mock = False
            except Exception as exc:
                self.client = None
                self.init_error = str(exc)
        elif GENAI_AVAILABLE and self.project:
            try:
                self.client = genai.Client(vertexai=True, project=self.project, location=self.location)
                self.provider = "vertex_ai"
                self.is_mock = False
            except Exception as exc:
                self.client = None
                self.init_error = str(exc)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _detect_task_type(self, prompt: str, task_type: Optional[str] = None) -> str:
        if task_type:
            return task_type
        header = _ROLE_HEADER_RE.match(prompt)
        if header:
            return header.group(1).lower()
        low = prompt.lower()
        if "propose exactly" in low or "role suggestion" in low:
            return "role_suggestion"
        if "diagnostic" in low or "clarifying" in low:
            return "diagnostic_questions"
        if "skills, tools and technologies" in low or "skills_extractor" in low:
            return "cv_analysis"
        if "opportunit" in low:
            return "opportunity_summary"
        if "cv writer" in low or "tailored cv" in low or "cv_prompt" in low:
            return "cv_writer"
        if "roadmap" in low:
            return "roadmap"
        return "generic"

    def resolve_model(self, task_type: Optional[str] = None, explicit_model: Optional[str] = None) -> str:
        if _clean_env(explicit_model):
            return str(_clean_env(explicit_model))
        if self._explicit_model:
            return self._explicit_model
        if task_type and task_type in self.model_routing.role_models:
            configured = _clean_env(self.model_routing.role_models[task_type])
            if configured:
                return configured
        if task_type and task_type in TASK_MODEL_ENV_MAP:
            env_name, fallback = TASK_MODEL_ENV_MAP[task_type]
            env_override = _clean_env(os.getenv(env_name))
            if env_override:
                return env_override
            if self._default_env_model:
                return self._default_env_model
            return fallback
        return self.model

    def _build_generate_config(
        self,
        timeout: int,
        output_model: Optional[Type[BaseModel]] = None,
    ) -> Any:
        if types is None or not hasattr(types, "GenerateContentConfig"):
            return None
        kwargs: Dict[str, Any] = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        if output_model is not None:
            kwargs["response_schema"] = output_model
        if timeout > 0 and hasattr(types, "HttpOptions"):
            kwargs["http_options"] = types.HttpOptions(timeout=int(timeout * 1000))
        try:
            return types.GenerateContentConfig(**kwargs)
        except TypeError:
            kwargs.pop("http_options", None)
            try:
                return types.GenerateContentConfig(**kwargs)
            except TypeError:
                kwargs.pop("response_schema", None)
                return types.GenerateContentConfig(**kwargs)

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        cand_tokens = getattr(usage, "candidates_token_count", 0) or 0
        self.stats.input_tokens += int(prompt_tokens)
        self.stats.output_tokens += int(cand_tokens)

    def _mock_response(self, prompt: str, task_type: Optional[str] = None) -> str:
        """Deterministic, parameter-aware mock JSON clearly marked `[MOCK]`."""
        task = self._detect_task_type(prompt, task_type)
        profile = _extract_xml_json(prompt, "USER_PROFILE") or {}

        if task == "role_suggestion":
            m = _COUNT_ROLES_RE.search(prompt)
            count = max(1, min(int(m.group(1)), 5)) if m else 2
            templates = [
                {
                    "role": "Data Analyst",
                    "seniority_estimate": "entry",
                    "required_skills": ["SQL", "Python", "Data Visualization", "Excel", "Statistics", "Communication"],
                    "gap_analysis": "[MOCK] Profil de base pertinent ; renforcer SQL analytique et visualisation.",
                    "suggested_certifications": ["Google Data Analytics Professional Certificate (Coursera)"],
                    "confidence": 0.72,
                },
                {
                    "role": "Analytics Engineer",
                    "seniority_estimate": "junior",
                    "required_skills": ["SQL", "dbt", "Python", "Data Modeling", "Git", "Cloud Warehouses"],
                    "gap_analysis": "[MOCK] Progression logique vers l'ingénierie analytique ; prévoir dbt et modélisation.",
                    "suggested_certifications": ["dbt Analytics Engineering Certification (dbt Labs)"],
                    "confidence": 0.58,
                },
                {
                    "role": "Business Intelligence Developer",
                    "seniority_estimate": "junior",
                    "required_skills": ["SQL", "Power BI", "Tableau", "Data Modeling", "KPI Design", "Stakeholder Management"],
                    "gap_analysis": "[MOCK] Option orientée tableaux de bord métier et restitution KPI.",
                    "suggested_certifications": ["Microsoft Certified: Power BI Data Analyst Associate (Microsoft)"],
                    "confidence": 0.65,
                },
                {
                    "role": "Operations Data Specialist",
                    "seniority_estimate": "entry",
                    "required_skills": ["Excel", "SQL", "Python", "Process Automation", "Reporting"],
                    "gap_analysis": "[MOCK] Passerelle rapide vers la donnée opérationnelle.",
                    "suggested_certifications": ["IBM Data Analyst Professional Certificate (Coursera)"],
                    "confidence": 0.70,
                },
                {
                    "role": "Junior Data Scientist",
                    "seniority_estimate": "entry",
                    "required_skills": ["Python", "SQL", "Statistics", "Scikit-learn", "Experimentation"],
                    "gap_analysis": "[MOCK] Parcours plus ambitieux demandant des bases solides en statistiques et ML.",
                    "suggested_certifications": ["Machine Learning Specialization (DeepLearning.AI)"],
                    "confidence": 0.45,
                },
            ]
            return json.dumps({"roles": templates[:count]}, ensure_ascii=False, indent=2)

        if task == "roadmap":
            role_match = _SELECTED_ROLE_RE.search(prompt)
            role_name = (role_match.group(1) or role_match.group(2)) if role_match else "Data Analyst"
            h_match = _HORIZON_RE.search(prompt)
            horizon_months = int(h_match.group(1) or h_match.group(2)) if h_match else 6
            horizon_months = max(1, min(horizon_months, 60))
            hrs_match = _HOURS_RE.search(prompt)
            hours_per_week = int(hrs_match.group(1) or hrs_match.group(2)) if hrs_match else 8
            hours_per_week = max(1, min(hours_per_week, 168))

            total_weeks = max(2, min(horizon_months * 4, 24))
            m1_weeks = max(1, total_weeks // 2)
            m2_weeks = max(1, total_weeks - m1_weeks)
            m1_hours = max(1, m1_weeks * hours_per_week)
            m2_hours = max(1, m2_weeks * hours_per_week)

            roadmap = {
                "roadmap": {
                    "role": role_name,
                    "horizon_months": horizon_months,
                    "total_hours_per_week": hours_per_week,
                    "milestones": [
                        {
                            "name": f"[MOCK] Fondations cœur de métier ({role_name})",
                            "duration_weeks": m1_weeks,
                            "objectives": ["Maîtriser SQL avancé", "Structurer des pipelines d'analyse Python"],
                            "recommended_resources": [
                                {
                                    "title": "[MOCK] Ressource SQL & Data",
                                    "url": "https://example.com/mock-sql",
                                    "source": "MockLearning",
                                }
                            ],
                            "deliverable": "Étude de cas documentée sur jeu de données public",
                            "estimated_hours": m1_hours,
                        },
                        {
                            "name": f"[MOCK] Projet portfolio & préparation entretiens ({role_name})",
                            "duration_weeks": m2_weeks,
                            "objectives": ["Construire un tableau de bord complet", "Préparer les études de cas techniques"],
                            "recommended_resources": [
                                {
                                    "title": "[MOCK] Guide Portfolio",
                                    "url": "https://example.com/mock-portfolio",
                                    "source": "MockLearning",
                                }
                            ],
                            "deliverable": "Dépôt GitHub + note de synthèse métier",
                            "estimated_hours": m2_hours,
                        },
                    ],
                    "checkpoints": [
                        "[MOCK] Premier projet publié avec README clair",
                        "[MOCK] Simulation d'entretien technique réussie",
                    ],
                }
            }
            return json.dumps(roadmap, ensure_ascii=False, indent=2)

        if task == "cv_writer":
            role_match = _SELECTED_ROLE_RE.search(prompt)
            role_name = (role_match.group(1) or role_match.group(2)) if role_match else "Data Analyst"
            name = profile.get("name") or "Candidat"
            skills = profile.get("skills") or ["Compétence à préciser (verify)"]
            return json.dumps(
                {
                    "cv_text": (
                        f"[MOCK] {name} — Candidature ciblée : {role_name}\n"
                        f"Compétences déclarées : {', '.join(skills)}\n"
                        "Expérience : basée uniquement sur le profil fourni (verify)."
                    ),
                    "sections": [
                        {"heading": "Profil Cible", "items": [f"[MOCK] Orientation vers {role_name}"]},
                        {"heading": "Compétences", "items": [str(s) for s in skills]},
                        {"heading": "Expériences", "items": ["[MOCK] Résumé basé sur le profil fourni (verify)"]},
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )

        if task == "cv_analysis":
            cv_match = re.search(r"<CV_TEXT>\s*(.*?)\s*</CV_TEXT>", prompt, re.DOTALL | re.IGNORECASE)
            cv_body = cv_match.group(1) if cv_match else ""
            known = ["Python", "SQL", "Excel", "Power BI", "Tableau", "Docker", "Git", "JavaScript"]
            extracted = []
            for skill in known:
                if re.search(rf"\b{re.escape(skill)}\b", cv_body, re.IGNORECASE):
                    extracted.append(
                        {
                            "skill": skill,
                            "years_experience": None,
                            "evidence": [f"[MOCK] Mention '{skill}' détectée dans le CV"],
                        }
                    )
            if not extracted and cv_body.strip():
                extracted.append(
                    {
                        "skill": "Communication",
                        "years_experience": None,
                        "evidence": ["[MOCK] Texte de CV fourni sans outil technique reconnu en mode simulé"],
                    }
                )
            return json.dumps({"skills": extracted}, ensure_ascii=False, indent=2)

        if task == "skills_from_answers":
            answers_body = _extract_xml_json(prompt, "USER_ANSWERS")
            text_blob = json.dumps(answers_body, ensure_ascii=False) if answers_body is not None else prompt
            low_ans = text_blob.lower()
            candidates = [
                ("Python", "python"),
                ("SQL", "sql"),
                ("Excel", "excel"),
                ("Power BI", "power bi"),
                ("Tableau", "tableau"),
                ("Git", "git"),
                ("Docker", "docker"),
                ("JavaScript", "javascript"),
                ("TypeScript", "typescript"),
                ("React", "react"),
                ("Linux", "linux"),
            ]
            extracted = []
            for skill_name, token in candidates:
                if token in low_ans:
                    extracted.append(
                        {
                            "skill": skill_name,
                            "years_experience": None,
                            "evidence": [f"[MOCK] Mention '{skill_name}' dans les réponses utilisateur"],
                        }
                    )
            return json.dumps({"skills": extracted}, ensure_ascii=False, indent=2)

        if task == "skill_discovery_questions":
            m = _COUNT_QUESTIONS_RE.search(prompt)
            count = max(1, min(int(m.group(1)), 8)) if m else 4
            pool = [
                {
                    "question": "[MOCK] Quels logiciels ou outils utilises-tu le plus souvent au travail ou en projet (ex. Excel, SQL, Python, Notion) ?",
                    "focus_area": "daily_tools",
                },
                {
                    "question": "[MOCK] As-tu déjà automatisé une tâche, nettoyé des données ou créé un tableau de bord / rapport ? Avec quel outil ?",
                    "focus_area": "data_and_reporting",
                },
                {
                    "question": "[MOCK] Quel projet concret dont tu es fier(e) as-tu réalisé (même personnel ou associatif) et quelles étapes as-tu gérées ?",
                    "focus_area": "projects_and_automation",
                },
                {
                    "question": "[MOCK] Quelles langues parles-tu ou utilises-tu professionnellement, et as-tu encadré ou formé d'autres personnes ?",
                    "focus_area": "domain_and_languages",
                },
            ]
            questions = [pool[i % len(pool)] for i in range(count)]
            return json.dumps({"questions": questions}, ensure_ascii=False, indent=2)

        if task == "opportunity_summary":
            return json.dumps(
                {
                    "opportunities_summary": "[MOCK] Résumé fictif d'opportunités car le mode simulé est actif.",
                    "opportunities": [],
                    "sources_used": [],
                },
                ensure_ascii=False,
                indent=2,
            )

        if task == "diagnostic_questions":
            m = _COUNT_QUESTIONS_RE.search(prompt)
            count = max(1, min(int(m.group(1)), 10)) if m else 4
            pool = [
                {
                    "question": "[MOCK] Quel est le principal obstacle concret qui freine ta progression aujourd'hui ?",
                    "purpose": "identify_blocker",
                },
                {
                    "question": "[MOCK] Quel projet réel peux-tu décrire pour illustrer ton niveau actuel dans ta compétence clé ?",
                    "purpose": "check_skill_level",
                },
                {
                    "question": "[MOCK] À quoi ressemblerait un succès mesurable pour toi d'ici 12 mois (poste, rythme, rémunération) ?",
                    "purpose": "clarify_goal",
                },
                {
                    "question": "[MOCK] Quelles contraintes pratiques (budget, anglais, mobilité, charge familiale) devons-nous intégrer ?",
                    "purpose": "surface_constraint",
                },
            ]
            questions = [pool[i % len(pool)] for i in range(count)]
            return json.dumps({"questions": questions}, ensure_ascii=False, indent=2)

        return json.dumps({"message": "[MOCK] generic fallback", "task": task}, ensure_ascii=False)

    def generate_json(
        self,
        prompt: str,
        timeout: int = 30,
        max_retries: int = 3,
        *,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> Dict[str, Any]:
        """Generate and parse a JSON object using Gemini (or deterministic mock).

        Raises:
            ValueError: if the model/mock returns invalid or non-object JSON.
            RuntimeError: if all API transport retries fail.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        resolved_task = self._detect_task_type(prompt, task_type)
        resolved_model = self.resolve_model(resolved_task, explicit_model=model)
        schema_key = response_schema.__name__ if response_schema is not None else ""
        cache_key = (resolved_model, resolved_task, f"{schema_key}:{prompt}")

        if self.enable_cache and cache_key in self._cache:
            ts, cached_val = self._cache[cache_key]
            if time.monotonic() - ts <= self.cache_ttl_seconds:
                self.stats.total_calls += 1
                self.stats.cache_hits += 1
                return json.loads(json.dumps(cached_val))
            del self._cache[cache_key]

        started = time.perf_counter()
        self.stats.total_calls += 1

        if self.is_mock or (self.client is None and self.provider != "openai_compatible"):
            self.stats.mock_calls += 1
            text = self._mock_response(prompt, task_type=resolved_task)
            parsed = _extract_json_object(text)
            self.stats.total_latency_ms += (time.perf_counter() - started) * 1000.0
            if self.enable_cache:
                self._cache[cache_key] = (time.monotonic(), parsed)
            return parsed

        config = (
            self._build_generate_config(timeout=timeout, output_model=response_schema)
            if self.provider != "openai_compatible"
            else None
        )
        effective_timeout = max(timeout, self.model_routing.timeout_seconds) if self.provider == "openai_compatible" else timeout
        last_err: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            self.stats.api_calls += 1
            try:
                if self.provider == "openai_compatible":
                    parsed = self._call_openai_compatible(
                        prompt, resolved_model, timeout=effective_timeout
                    )
                else:
                    response = self.client.models.generate_content(
                        model=resolved_model,
                        contents=prompt,
                        config=config,
                    )
                    self._record_usage(response)
                    parsed = _extract_json_object(getattr(response, "text", None))
                self.stats.total_latency_ms += (time.perf_counter() - started) * 1000.0
                if self.enable_cache:
                    self._cache[cache_key] = (time.monotonic(), parsed)
                return parsed
            except ValueError as exc:
                # Response arrived, but content was empty or malformed JSON: let schema repair fix it.
                self.stats.total_latency_ms += (time.perf_counter() - started) * 1000.0
                raise exc
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    self.stats.api_retries += 1
                    backoff = (2 ** attempt) + random.random() * 0.25
                    self._sleep(backoff)

        self.stats.failures += 1
        self.stats.total_latency_ms += (time.perf_counter() - started) * 1000.0
        raise RuntimeError(f"LLM call failed after {max_retries} attempt(s): {last_err}") from last_err

    def _call_openai_compatible(self, prompt: str, model: str, *, timeout: int) -> Dict[str, Any]:
        """Call an OpenAI-compatible /chat/completions endpoint (Ollama, OpenRouter, vLLM, OpenAI)."""
        base = str(self.model_routing.base_url or "").rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = self._http_session.post(
            url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            },
            headers=headers,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI-compatible response missing choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None

        usage = payload.get("usage") if isinstance(payload, dict) else None
        if isinstance(usage, dict):
            self.stats.input_tokens += int(usage.get("prompt_tokens") or 0)
            self.stats.output_tokens += int(usage.get("completion_tokens") or 0)
        return _extract_json_object(content)

    def generate_structured(
        self,
        prompt: str,
        output_model: Type[T],
        max_retries: int = 3,
        *,
        api_retries: int = 3,
        timeout: int = 30,
        model: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> T:
        """Generate a JSON response and strictly validate it against `output_model`.

        Separates transport retries (`api_retries`) from schema-repair retries (`max_retries`).
        If transport fails after `api_retries`, `RuntimeError` propagates immediately.
        If JSON parsing or Pydantic validation fails, exact errors are fed back to the LLM.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")

        resolved_task = self._detect_task_type(prompt, task_type)
        current_prompt = prompt
        last_error: Any = None

        for attempt in range(1, max_retries + 1):
            try:
                raw = self.generate_json(
                    current_prompt,
                    timeout=timeout,
                    max_retries=api_retries,
                    model=model,
                    task_type=resolved_task,
                    response_schema=output_model,
                )
            except ValueError as exc:
                last_error = exc
                if attempt < max_retries:
                    self.stats.schema_retries += 1
                    current_prompt = (
                        f"{prompt}\n\n"
                        f"IMPORTANT — your previous response was invalid JSON "
                        f"(attempt {attempt}/{max_retries}):\n{exc}\n"
                        f"Return ONLY a valid JSON object matching the schema. No markdown fences."
                    )
                continue

            try:
                return output_model.model_validate(raw)
            except ValidationError as exc:
                last_error = exc
                if attempt < max_retries:
                    self.stats.schema_retries += 1
                    current_prompt = (
                        f"{prompt}\n\n"
                        f"IMPORTANT — your previous response failed schema validation "
                        f"(attempt {attempt}/{max_retries}) with these errors:\n{exc}\n"
                        f"Return ONLY corrected JSON that satisfies every constraint exactly. "
                        f"No explanation, no markdown, just the JSON object."
                    )

        self.stats.failures += 1
        raise RuntimeError(
            f"Failed to obtain valid output for schema {output_model.__name__} "
            f"after {max_retries} attempt(s). Last error: {last_error}"
        )
