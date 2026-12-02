"""Pydantic v2 models for the CareerAgent user profile."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def _require_clean_text(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty or whitespace")
    return cleaned


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Expected a string value")
    return value.strip()


def _clean_string_list(
    values: Optional[List[str]],
    *,
    field_name: str,
    max_items: Optional[int] = None,
    deduplicate: bool = True,
) -> Optional[List[str]]:
    if values is None:
        return None
    cleaned_items: List[str] = []
    seen = set()
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"Each item in {field_name} must be a string")
        stripped = item.strip()
        if not stripped:
            continue
        key = stripped.lower()
        if deduplicate and key in seen:
            continue
        seen.add(key)
        cleaned_items.append(stripped)
    if max_items is not None and len(cleaned_items) > max_items:
        raise ValueError(f"At most {max_items} {field_name} are allowed")
    return cleaned_items


def _clean_skill_levels(values: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    if values is None:
        return None
    cleaned: Dict[str, str] = {}
    for k, v in values.items():
        key = _require_clean_text(k, field_name="skill_levels key")
        val = _require_clean_text(v, field_name=f"skill_levels[{key!r}]")
        cleaned[key] = val
    return cleaned


class ExperienceItem(BaseModel):
    """A single work, project, or education experience entry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=200)
    employer: Optional[str] = Field(None, max_length=200)
    start_date: Optional[str] = Field(None, max_length=50)
    end_date: Optional[str] = Field(None, max_length=50)
    achievements: List[str] = Field(default_factory=list)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: str) -> str:
        return _require_clean_text(v, field_name="title")

    @field_validator("achievements")
    @classmethod
    def _validate_achievements(cls, v: Optional[List[str]]) -> List[str]:
        return _clean_string_list(v or [], field_name="achievements", deduplicate=False) or []


class ProfileBase(BaseModel):
    """Core validated fields for creating and reading a user career profile."""

    model_config = ConfigDict(str_strip_whitespace=True)

    learner_id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(..., min_length=1, max_length=200)
    email: Optional[EmailStr] = None
    experience_summary: Optional[str] = Field("", max_length=2000)
    experiences: Optional[List[ExperienceItem]] = Field(default_factory=list)
    skills: Optional[List[str]] = Field(default_factory=list)
    availability_hours_per_week: Optional[int] = Field(0, ge=0, le=168)
    career_goal: Optional[str] = Field("", max_length=1000)
    privacy_consent: bool = Field(False)
    potential_career_fields: Optional[List[str]] = Field(default_factory=list)

    # Survey & preference fields
    certification_budget_usd: Optional[int] = Field(None, ge=0, le=1_000_000)
    location_preference: Optional[str] = Field(None, max_length=200)
    risk_tolerance: Optional[str] = Field(None, max_length=100)
    work_style_preference: Optional[str] = Field(None, max_length=100)
    english_level: Optional[str] = Field(None, max_length=50)
    learning_format_preference: Optional[str] = Field(None, max_length=100)

    # Diagnostic & CV enrichment fields
    skill_levels: Optional[Dict[str, str]] = Field(default_factory=dict)
    cv_verified_skills: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    diagnostic_notes: Optional[str] = Field("", max_length=5000)

    @field_validator("learner_id")
    @classmethod
    def _validate_learner_id(cls, v: str) -> str:
        return _require_clean_text(v, field_name="learner_id")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        return _require_clean_text(v, field_name="name")

    @field_validator("skills")
    @classmethod
    def _clean_skills(cls, v: Optional[List[str]]) -> List[str]:
        return _clean_string_list(v or [], field_name="skills") or []

    @field_validator("potential_career_fields")
    @classmethod
    def _limit_career_fields(cls, v: Optional[List[str]]) -> List[str]:
        return _clean_string_list(v or [], field_name="potential_career_fields", max_items=3) or []

    @field_validator("skill_levels")
    @classmethod
    def _validate_skill_levels(cls, v: Optional[Dict[str, str]]) -> Dict[str, str]:
        return _clean_skill_levels(v or {}) or {}

    @field_validator("experience_summary", "career_goal", "diagnostic_notes")
    @classmethod
    def _normalize_text_defaults(cls, v: Optional[str]) -> str:
        return _clean_optional_text(v) or ""


class PostProfile(ProfileBase):
    """Model used to create/validate a complete user profile."""

    def merge_cv_skills(self, extracted_skills: List[Dict[str, Any]]) -> "PostProfile":
        """Return a new PostProfile enriched with verified CV skills without mutating self."""
        existing = list(self.skills or [])
        seen = {s.lower() for s in existing}
        for item in extracted_skills:
            name = (item.get("skill") or "").strip() if isinstance(item, dict) else ""
            if name and name.lower() not in seen:
                seen.add(name.lower())
                existing.append(name)

        merged_verified = list(self.cv_verified_skills or [])
        verified_by_name = {
            (entry.get("skill") or "").strip().lower(): idx
            for idx, entry in enumerate(merged_verified)
            if isinstance(entry, dict) and entry.get("skill")
        }
        for item in extracted_skills:
            if not isinstance(item, dict):
                continue
            skill_name = (item.get("skill") or "").strip()
            if not skill_name:
                continue
            key = skill_name.lower()
            if key in verified_by_name:
                merged_verified[verified_by_name[key]] = item
            else:
                verified_by_name[key] = len(merged_verified)
                merged_verified.append(item)

        return self.model_copy(
            update={
                "skills": existing,
                "cv_verified_skills": merged_verified,
            }
        )


class UpdateProfile(BaseModel):
    """Model used for partial updates to an existing profile (same bounds as ProfileBase)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: Optional[str] = Field(None, min_length=1, max_length=200)
    email: Optional[EmailStr] = None
    experience_summary: Optional[str] = Field(None, max_length=2000)
    experiences: Optional[List[ExperienceItem]] = None
    skills: Optional[List[str]] = None
    availability_hours_per_week: Optional[int] = Field(None, ge=0, le=168)
    career_goal: Optional[str] = Field(None, max_length=1000)
    privacy_consent: Optional[bool] = None
    potential_career_fields: Optional[List[str]] = None
    certification_budget_usd: Optional[int] = Field(None, ge=0, le=1_000_000)
    location_preference: Optional[str] = Field(None, max_length=200)
    risk_tolerance: Optional[str] = Field(None, max_length=100)
    work_style_preference: Optional[str] = Field(None, max_length=100)
    english_level: Optional[str] = Field(None, max_length=50)
    learning_format_preference: Optional[str] = Field(None, max_length=100)
    skill_levels: Optional[Dict[str, str]] = None
    cv_verified_skills: Optional[List[Dict[str, Any]]] = None
    diagnostic_notes: Optional[str] = Field(None, max_length=5000)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return _require_clean_text(v, field_name="name")

    @field_validator("skills")
    @classmethod
    def _clean_skill_update(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_string_list(v, field_name="skills")

    @field_validator("potential_career_fields")
    @classmethod
    def _limit_career_fields(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        return _clean_string_list(v, field_name="potential_career_fields", max_items=3)

    @field_validator("skill_levels")
    @classmethod
    def _validate_skill_levels(cls, v: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
        return _clean_skill_levels(v)

    def apply_to(self, profile: PostProfile) -> PostProfile:
        """Apply non-unset fields to an existing PostProfile and revalidate."""
        updates = self.model_dump(exclude_unset=True)
        merged = {**profile.model_dump(), **updates}
        return PostProfile.model_validate(merged)
