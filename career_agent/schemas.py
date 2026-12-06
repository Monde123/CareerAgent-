"""Strict Pydantic v2 output validation schemas for every CareerAgent LLM task.

Every LLM output is validated against these models. Invalid outputs (empty strings,
ungrounded skills without evidence, malformed URLs, impossible roadmap schedules,
unrecognized seniority or diagnostic purposes) are rejected immediately and repaired.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_SENIORITY = {"entry", "junior", "mid", "senior"}
ALLOWED_DIAGNOSTIC_PURPOSES = {
    "clarify_goal",
    "check_skill_level",
    "identify_blocker",
    "surface_constraint",
}
ALLOWED_BILLING_MODELS = {
    "one_time",
    "subscription_monthly",
    "subscription_annual",
    "free",
    "unknown",
}


def _require_non_empty_str(value: str, *, field_name: str = "value", min_len: int = 1) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if len(cleaned) < min_len:
        raise ValueError(f"{field_name} must contain at least {min_len} non-whitespace character(s)")
    return cleaned


def _clean_required_str_list(items: List[str], *, field_name: str, deduplicate: bool = False) -> List[str]:
    if not isinstance(items, list):
        raise ValueError(f"{field_name} must be a list of strings")
    cleaned: List[str] = []
    seen = set()
    for item in items:
        s = _require_non_empty_str(item, field_name=field_name)
        key = s.lower()
        if deduplicate and key in seen:
            continue
        seen.add(key)
        cleaned.append(s)
    return cleaned


def _validate_http_url(value: str, *, field_name: str = "url") -> str:
    cleaned = _require_non_empty_str(value, field_name=field_name)
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} must not contain whitespace: {cleaned!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid http/https URL, got {cleaned!r}")
    return cleaned


class RoleSuggestion(BaseModel):
    role: str
    seniority_estimate: str
    required_skills: List[str] = Field(..., min_length=1)
    gap_analysis: str
    suggested_certifications: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("role", "gap_analysis")
    @classmethod
    def _non_empty_text(cls, v: str, info) -> str:
        return _require_non_empty_str(v, field_name=info.field_name)

    @field_validator("seniority_estimate")
    @classmethod
    def _valid_seniority(cls, v: str) -> str:
        normalized = _require_non_empty_str(v, field_name="seniority_estimate").lower()
        if normalized not in ALLOWED_SENIORITY:
            raise ValueError(
                f"seniority_estimate must be one of {sorted(ALLOWED_SENIORITY)}, got {v!r}"
            )
        return normalized

    @field_validator("required_skills")
    @classmethod
    def _valid_required_skills(cls, v: List[str]) -> List[str]:
        cleaned = _clean_required_str_list(v, field_name="required_skills", deduplicate=True)
        if not cleaned:
            raise ValueError("required_skills must contain at least one non-empty skill")
        return cleaned

    @field_validator("suggested_certifications")
    @classmethod
    def _valid_certs(cls, v: List[str]) -> List[str]:
        return _clean_required_str_list(v, field_name="suggested_certifications", deduplicate=True)

    @field_validator("confidence")
    @classmethod
    def _finite_confidence(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("confidence must be a finite number")
        return v


class RoleSuggestionList(BaseModel):
    roles: List[RoleSuggestion] = Field(..., min_length=1)


class LearningResource(BaseModel):
    title: str
    url: str
    source: str

    @field_validator("title", "source")
    @classmethod
    def _non_empty_fields(cls, v: str, info) -> str:
        return _require_non_empty_str(v, field_name=info.field_name)

    @field_validator("url")
    @classmethod
    def _valid_url(cls, v: str) -> str:
        return _validate_http_url(v, field_name="url")


class Milestone(BaseModel):
    name: str
    duration_weeks: int = Field(ge=1, le=260)
    objectives: List[str] = Field(..., min_length=1)
    recommended_resources: List[LearningResource] = Field(default_factory=list)
    deliverable: str
    estimated_hours: int = Field(ge=1, le=5000)

    @field_validator("name", "deliverable")
    @classmethod
    def _non_empty_fields(cls, v: str, info) -> str:
        return _require_non_empty_str(v, field_name=info.field_name)

    @field_validator("objectives")
    @classmethod
    def _valid_objectives(cls, v: List[str]) -> List[str]:
        cleaned = _clean_required_str_list(v, field_name="objectives", deduplicate=True)
        if not cleaned:
            raise ValueError("objectives must contain at least one non-empty objective")
        return cleaned


class Roadmap(BaseModel):
    role: str
    horizon_months: int = Field(ge=1, le=60)
    total_hours_per_week: int = Field(ge=1, le=168)
    milestones: List[Milestone] = Field(..., min_length=1)
    checkpoints: List[str] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def _non_empty_role(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="role")

    @field_validator("checkpoints")
    @classmethod
    def _valid_checkpoints(cls, v: List[str]) -> List[str]:
        return _clean_required_str_list(v, field_name="checkpoints", deduplicate=True)

    @model_validator(mode="after")
    def _check_schedule_coherence(self) -> "Roadmap":
        total_weeks = sum(m.duration_weeks for m in self.milestones)
        max_allowed_weeks = math.ceil(self.horizon_months * 4.5) + 4
        if total_weeks > max_allowed_weeks:
            raise ValueError(
                f"Total milestone duration ({total_weeks} weeks) exceeds horizon_months="
                f"{self.horizon_months} (max {max_allowed_weeks} weeks). Compress or merge milestones."
            )

        total_hours = sum(m.estimated_hours for m in self.milestones)
        available_hours = max(
            self.total_hours_per_week * total_weeks,
            self.total_hours_per_week * self.horizon_months * 4.5,
        )
        max_allowed_hours = available_hours * 1.5 + 10
        if total_hours > max_allowed_hours:
            raise ValueError(
                f"Total estimated_hours ({total_hours}h) exceeds realistic capacity "
                f"({available_hours:.0f}h at {self.total_hours_per_week}h/week). Reduce scope or hours."
            )
        return self


class RoadmapOutput(BaseModel):
    roadmap: Roadmap


class CVSection(BaseModel):
    heading: str
    items: List[str] = Field(..., min_length=1)

    @field_validator("heading")
    @classmethod
    def _non_empty_heading(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="heading")

    @field_validator("items")
    @classmethod
    def _valid_items(cls, v: List[str]) -> List[str]:
        cleaned = _clean_required_str_list(v, field_name="items")
        if not cleaned:
            raise ValueError("section items must contain at least one non-empty entry")
        return cleaned


class CVOutput(BaseModel):
    cv_text: str
    sections: List[CVSection] = Field(..., min_length=1)

    @field_validator("cv_text")
    @classmethod
    def _non_empty_cv_text(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="cv_text", min_len=10)


class ExtractedSkill(BaseModel):
    skill: str
    years_experience: Optional[float] = Field(None, ge=0.0, le=70.0)
    evidence: List[str] = Field(..., min_length=1)

    @field_validator("skill")
    @classmethod
    def _non_empty_skill(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="skill")

    @field_validator("years_experience")
    @classmethod
    def _finite_years(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("years_experience must be a finite number or null")
        return v

    @field_validator("evidence")
    @classmethod
    def _valid_evidence(cls, v: List[str]) -> List[str]:
        cleaned = _clean_required_str_list(v, field_name="evidence", deduplicate=True)
        if not cleaned:
            raise ValueError("evidence must cite at least one quote or observation from the CV")
        return cleaned


class SkillsExtraction(BaseModel):
    skills: List[ExtractedSkill]


class JobOpportunity(BaseModel):
    title: str
    url: str
    note: Optional[str] = None

    @field_validator("title")
    @classmethod
    def _non_empty_title(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="title")

    @field_validator("url")
    @classmethod
    def _valid_url(cls, v: str) -> str:
        return _validate_http_url(v, field_name="url")

    @field_validator("note")
    @classmethod
    def _clean_note(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = v.strip()
        return stripped or None


class OpportunitiesSummary(BaseModel):
    opportunities_summary: str
    opportunities: List[JobOpportunity] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)

    @field_validator("opportunities_summary")
    @classmethod
    def _non_empty_summary(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="opportunities_summary")

    @field_validator("sources_used")
    @classmethod
    def _valid_sources(cls, v: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for url in v:
            valid = _validate_http_url(url, field_name="sources_used")
            if valid not in seen:
                seen.add(valid)
                cleaned.append(valid)
        return cleaned


class CertificationCostCheck(BaseModel):
    certification: str
    status: Literal["mock", "error", "verified", "unverified"]
    official_price_found: bool
    price_amount: Optional[float] = Field(None, ge=0.0)
    currency: Optional[str] = None
    billing_model: Literal["one_time", "subscription_monthly", "subscription_annual", "free", "unknown"] = "unknown"
    price_summary: str
    within_budget: Optional[bool] = None
    source_urls: List[str] = Field(default_factory=list)
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    is_mock: bool
    search_error: Optional[str] = None


class DiagnosticQuestion(BaseModel):
    question: str
    purpose: str

    @field_validator("question")
    @classmethod
    def _non_empty_question(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="question", min_len=8)

    @field_validator("purpose")
    @classmethod
    def _valid_purpose(cls, v: str) -> str:
        normalized = _require_non_empty_str(v, field_name="purpose").lower()
        if normalized not in ALLOWED_DIAGNOSTIC_PURPOSES:
            raise ValueError(
                f"purpose must be one of {sorted(ALLOWED_DIAGNOSTIC_PURPOSES)}, got {v!r}"
            )
        return normalized


class DiagnosticQuestionSet(BaseModel):
    questions: List[DiagnosticQuestion] = Field(..., min_length=1)


class SkillDiscoveryQuestion(BaseModel):
    question: str
    focus_area: str

    @field_validator("question")
    @classmethod
    def _non_empty_discovery_question(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="question", min_len=8)

    @field_validator("focus_area")
    @classmethod
    def _non_empty_focus_area(cls, v: str) -> str:
        return _require_non_empty_str(v, field_name="focus_area", min_len=2)


class SkillDiscoveryQuestionSet(BaseModel):
    questions: List[SkillDiscoveryQuestion] = Field(..., min_length=1, max_length=8)
