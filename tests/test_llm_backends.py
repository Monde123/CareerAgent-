"""Isolated worst/middle/best case tests for OpenAI-compatible LLM backend and audit overrides."""
from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.config import AuditConfig, CareerAgentConfig, ModelRoutingConfig
from career_agent.schemas import SkillsExtraction


class _DummyHttpResponse:
    def __init__(self, payload: Dict[str, Any], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Dict[str, Any]:
        return self._payload


class _DummyOpenAISession:
    def __init__(self, responses: list[Any]):
        self._responses = list(responses)
        self.calls: list[Dict[str, Any]] = []

    def post(self, url: str, json: Any = None, headers: Any = None, timeout: int = 30) -> _DummyHttpResponse:
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.mark.worst_case
def test_openai_compatible_requires_base_url_and_handles_http_failure():
    client_no_url = AIClient(
        model_routing=ModelRoutingConfig(provider="openai_compatible", base_url=None)
    )
    assert client_no_url.is_mock is True
    assert client_no_url.init_error is not None

    session = _DummyOpenAISession([_DummyHttpResponse({}, status_code=500)])
    client = AIClient(
        model_routing=ModelRoutingConfig(
            provider="openai_compatible",
            base_url="http://localhost:11434/v1",
        ),
        session=session,
        sleep_fn=lambda _: None,
    )
    assert client.provider == "openai_compatible"
    assert client.is_mock is False
    with pytest.raises(RuntimeError, match="LLM call failed"):
        client.generate_json("[ROLE: cv_analysis] test", max_retries=1)


@pytest.mark.middle_case
def test_openai_compatible_schema_repair_and_audit_customization(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CUSTOM_LLM_KEY", "sk-test-xyz")
    bad_then_good = [
        _DummyHttpResponse(
            {
                "choices": [{"message": {"content": json.dumps({"skills": "not-a-list"})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ),
        _DummyHttpResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "skills": [
                                        {
                                            "skill": "Python",
                                            "years_experience": 2.0,
                                            "evidence": ["Built Python ETL pipelines"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15},
            }
        ),
    ]
    session = _DummyOpenAISession(bad_then_good)
    cfg = CareerAgentConfig(
        models=ModelRoutingConfig(
            provider="openai_compatible",
            base_url="https://api.example.ai/v1",
            api_key_env="CUSTOM_LLM_KEY",
            role_models={"cv_analysis": "custom-audit-model"},
        ),
        audits=AuditConfig(
            allowed_cv_tones=["executive", "academic"],
            prompt_additions={"cv_analysis": "Focus on ETL tooling."},
        ),
    )
    ai = AIClient(model_routing=cfg.models, session=session, sleep_fn=lambda _: None)
    runtime = CareerAgentRuntime(ai=ai, config=cfg)

    skills = runtime.analyze_cv("Built Python ETL pipelines in 2024-2026.")
    assert len(skills) == 1
    assert skills[0]["skill"] == "Python"
    assert session.calls[0]["url"] == "https://api.example.ai/v1/chat/completions"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer sk-test-xyz"
    assert session.calls[0]["json"]["model"] == "custom-audit-model"
    assert "Focus on ETL tooling." in session.calls[0]["json"]["messages"][0]["content"]
    assert ai.stats.input_tokens == 30


@pytest.mark.best_case
def test_custom_allowed_cv_tones_enforced_by_runtime():
    cfg = CareerAgentConfig(
        models=ModelRoutingConfig(provider="mock"),
        audits=AuditConfig(allowed_cv_tones=["academic"]),
    )
    runtime = CareerAgentRuntime(config=cfg)
    profile = {
        "learner_id": "u1",
        "name": "Test User",
        "skills": ["Python"],
        "availability_hours_per_week": 6,
    }
    cv = runtime.write_cv(profile, "Research Engineer", tone="academic")
    assert cv["cv_text"]
    with pytest.raises(ValueError, match="tone must be one of"):
        runtime.write_cv(profile, "Research Engineer", tone="professional")
