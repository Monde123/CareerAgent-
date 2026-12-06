"""Declarative JSON configuration for CareerAgent.

Allows users to customize data-retrieval URLs, custom JSON job feeds,
LLM providers/models, and audit rules without modifying Python source code.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

DEFAULT_REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
DEFAULT_ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"
DEFAULT_GREENHOUSE_URL_TEMPLATE = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
DEFAULT_LEVER_URL_TEMPLATE = "https://api.lever.co/v0/postings/{slug}"
DEFAULT_LEVER_EU_URL_TEMPLATE = "https://api.eu.lever.co/v0/postings/{slug}"
DEFAULT_FRANCE_TRAVAIL_TOKEN_URL = (
    "https://entreprise.francetravail.fr/connexion/oauth2/access_token?realm=%2Fpartenaire"
)
DEFAULT_FRANCE_TRAVAIL_SEARCH_URL = (
    "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search"
)
DEFAULT_ADZUNA_URL_TEMPLATE = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"
DEFAULT_TAVILY_URL = "https://api.tavily.com/search"

DEFAULT_FIELD_MAP: Dict[str, str] = {
    "title": "title",
    "url": "url",
    "company": "company",
    "location": "location",
    "description": "description",
    "published_at": "published_at",
}


def resolve_env_placeholders(value: str) -> str:
    """Expand `${ENV_VAR}` placeholders using environment variables (empty string if unset)."""
    return _ENV_VAR_RE.sub(lambda m: os.getenv(m.group(1), ""), value)


def _validate_http_url(url: str, *, field_name: str) -> str:
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError(f"{field_name} must start with http:// or https://, got {url!r}")
    return cleaned


class CustomJsonSourceConfig(BaseModel):
    """User-defined JSON API source for job offers."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=80)
    url: str = Field(..., min_length=10, max_length=500)
    method: Literal["GET", "POST"] = "GET"
    headers: Dict[str, str] = Field(default_factory=dict)
    query_param: Optional[str] = Field(default=None, max_length=60)
    items_path: Optional[str] = Field(default=None, max_length=120)
    field_map: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_FIELD_MAP))
    enabled: bool = True

    @field_validator("url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        return _validate_http_url(v, field_name="custom_source.url")


class DataSourcesConfig(BaseModel):
    """Configurable endpoints and toggles for built-in and custom data sources."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    remotive_enabled: bool = True
    remotive_url: str = DEFAULT_REMOTIVE_URL
    arbeitnow_enabled: bool = True
    arbeitnow_url: str = DEFAULT_ARBEITNOW_URL
    greenhouse_url_template: str = DEFAULT_GREENHOUSE_URL_TEMPLATE
    lever_url_template: str = DEFAULT_LEVER_URL_TEMPLATE
    lever_eu_url_template: str = DEFAULT_LEVER_EU_URL_TEMPLATE
    france_travail_token_url: str = DEFAULT_FRANCE_TRAVAIL_TOKEN_URL
    france_travail_search_url: str = DEFAULT_FRANCE_TRAVAIL_SEARCH_URL
    adzuna_url_template: str = DEFAULT_ADZUNA_URL_TEMPLATE
    tavily_url: str = DEFAULT_TAVILY_URL
    custom_sources: List[CustomJsonSourceConfig] = Field(default_factory=list)

    @field_validator(
        "remotive_url",
        "arbeitnow_url",
        "greenhouse_url_template",
        "lever_url_template",
        "lever_eu_url_template",
        "france_travail_token_url",
        "france_travail_search_url",
        "adzuna_url_template",
        "tavily_url",
    )
    @classmethod
    def _check_urls(cls, v: str) -> str:
        return _validate_http_url(v, field_name="data_sources URL")


class ModelRoutingConfig(BaseModel):
    """LLM backend and per-role model routing configuration."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: Literal["auto", "mock", "gemini", "openai_compatible"] = "auto"
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    default_model: Optional[str] = None
    role_models: Dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=45, ge=5, le=300)

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _validate_http_url(v, field_name="models.base_url").rstrip("/")


class AuditConfig(BaseModel):
    """Customizable audit rules, CV tones, and prompt additions/overrides."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    allowed_cv_tones: List[str] = Field(
        default_factory=lambda: ["professional", "concise", "technical", "executive"]
    )
    max_cv_chars: int = Field(default=50_000, ge=1_000, le=500_000)
    prompt_additions: Dict[str, str] = Field(default_factory=dict)
    prompt_overrides: Dict[str, str] = Field(default_factory=dict)

    @field_validator("allowed_cv_tones")
    @classmethod
    def _check_tones(cls, v: List[str]) -> List[str]:
        cleaned = [item.strip().lower() for item in v if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("allowed_cv_tones must contain at least one tone")
        return list(dict.fromkeys(cleaned))


class CareerAgentConfig(BaseModel):
    """Top-level declarative configuration for CareerAgentRuntime."""

    model_config = ConfigDict(extra="forbid")

    data_sources: DataSourcesConfig = Field(default_factory=DataSourcesConfig)
    models: ModelRoutingConfig = Field(default_factory=ModelRoutingConfig)
    audits: AuditConfig = Field(default_factory=AuditConfig)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "CareerAgentConfig":
        """Load and validate a CareerAgentConfig from a JSON file."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Config file not found: {source}")
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Config file must contain a JSON object")
        return cls.model_validate(raw)

    @classmethod
    def from_optional(
        cls, config: Optional[Union["CareerAgentConfig", Dict[str, Any], str, Path]]
    ) -> "CareerAgentConfig":
        """Normalize None, a dict, a file path, or an existing CareerAgentConfig."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if isinstance(config, (str, Path)):
            return cls.from_file(config)
        if isinstance(config, dict):
            return cls.model_validate(config)
        raise ValueError("Unsupported config type")
