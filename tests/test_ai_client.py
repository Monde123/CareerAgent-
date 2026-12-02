"""Isolated tests for AIClient transport retries, schema repair, routing, and mock isolation."""
from __future__ import annotations

import json
import types as py_types

import pytest

from career_agent import ai_client as ai_mod
from career_agent.ai_client import AIClient
from career_agent.prompts import build_diagnostic_questions_prompt, build_role_suggestion_prompt
from career_agent.schemas import DiagnosticQuestionSet, RoleSuggestionList
from tests.conftest import FakeGenAIClient, FakeGenAIResponse, FakeUsage


@pytest.mark.worst_case
class TestAIClientWorstCase:
    def test_whitespace_keys_and_force_mock_never_initialize_real_client(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "   ")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "\t\n ")
        ai = AIClient()
        assert ai.is_mock is True
        assert ai.provider == "mock"

        monkeypatch.setenv("GEMINI_API_KEY", "real-looking-key")
        forced = AIClient(force_mock=True)
        assert forced.is_mock is True
        assert forced.client is None

    def test_invalid_retry_bounds_raise_value_error(self):
        ai = AIClient(force_mock=True)
        with pytest.raises(ValueError):
            ai.generate_json("hello", max_retries=0)
        with pytest.raises(ValueError):
            ai.generate_structured("hello", DiagnosticQuestionSet, max_retries=0)

    def test_transport_failure_does_not_multiply_retries_or_sleep_after_final_attempt(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep
        call_counter = {"n": 0}

        def failing_handler(model, contents, config):
            call_counter["n"] += 1
            raise ConnectionError("503 Service Unavailable")

        fake_client = FakeGenAIClient(failing_handler)
        ai = AIClient(client=fake_client, sleep_fn=sleep_fn)

        with pytest.raises(RuntimeError, match="failed after 2 attempt"):
            ai.generate_structured(
                build_diagnostic_questions_prompt({"name": "Test"}, num_questions=2),
                DiagnosticQuestionSet,
                max_retries=3,
                api_retries=2,
            )

        # Must NOT do 3 * 2 = 6 retries; transport failure stops after api_retries=2
        assert call_counter["n"] == 2
        # Only 1 sleep between attempt 1 and attempt 2, ZERO sleep after attempt 2!
        assert len(sleeps) == 1
        assert ai.stats.api_retries == 1
        assert ai.stats.failures == 1

    def test_empty_response_and_non_object_json_exhaust_schema_retries(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep
        responses = iter([None, "[1, 2, 3]", "plain prose without json"])

        fake_client = FakeGenAIClient(lambda m, c, cfg: FakeGenAIResponse(text=next(responses)))
        ai = AIClient(client=fake_client, sleep_fn=sleep_fn)

        with pytest.raises(RuntimeError, match="DiagnosticQuestionSet"):
            ai.generate_structured(
                "[ROLE: diagnostic_questions] prompt",
                DiagnosticQuestionSet,
                max_retries=3,
                api_retries=3,
            )

        assert len(fake_client.models.calls) == 3
        assert sleeps == []  # JSON/schema errors repair immediately without backoff sleep
        assert ai.stats.schema_retries == 2
        assert ai.stats.failures == 1

    def test_mock_keyword_collision_prevented_when_profile_mentions_roadmap(self):
        prompt = build_diagnostic_questions_prompt(
            {
                "learner_id": "u1",
                "name": "Alex",
                "career_goal": "Build a complete ML roadmap and find job opportunities",
            },
            num_questions=4,
        )
        ai = AIClient(force_mock=True)
        parsed = ai.generate_structured(prompt, DiagnosticQuestionSet)
        assert len(parsed.questions) == 4


@pytest.mark.middle_case
class TestAIClientMiddleCase:
    def test_markdown_fenced_and_invalid_first_attempt_repairs_on_second_attempt(self, noop_sleep):
        sleep_fn, _ = noop_sleep
        seen_prompts = []

        def handler(model, contents, config):
            seen_prompts.append(contents)
            if len(seen_prompts) == 1:
                return FakeGenAIResponse(
                    text='```json\n{"questions": [{"question": "Too short?", "purpose": "bad_purpose"}]}\n```'
                )
            return FakeGenAIResponse(
                text='```json\n{"questions": [{"question": "Quel projet réel prouve ton niveau actuel ?", "purpose": "check_skill_level"}]}\n```',
                usage_metadata=FakeUsage(prompt_token_count=200, candidates_token_count=60),
            )

        fake_client = FakeGenAIClient(handler)
        ai = AIClient(client=fake_client, sleep_fn=sleep_fn)
        result = ai.generate_structured(
            "[ROLE: diagnostic_questions] ask",
            DiagnosticQuestionSet,
            max_retries=3,
        )

        assert len(seen_prompts) == 2
        assert "failed schema validation" in seen_prompts[1]
        assert "bad_purpose" in seen_prompts[1]
        assert result.questions[0].purpose == "check_skill_level"
        assert ai.stats.schema_retries == 1
        assert ai.stats.input_tokens == 200
        assert ai.stats.output_tokens == 60

    def test_task_model_routing_and_env_overrides(self, monkeypatch):
        ai = AIClient(force_mock=True)
        assert ai.resolve_model("role_suggestion") == "gemini-2.5-pro"
        assert ai.resolve_model("roadmap") == "gemini-2.5-pro"
        assert ai.resolve_model("cv_analysis") == "gemini-2.5-flash"
        assert ai.resolve_model("diagnostic_questions") == "gemini-2.5-flash"

        monkeypatch.setenv("LLM_MODEL_CV", "gemini-2.5-flash-lite")
        assert ai.resolve_model("cv_analysis") == "gemini-2.5-flash-lite"

        explicit = AIClient(model="custom-model", force_mock=True)
        assert explicit.resolve_model("cv_analysis") == "custom-model"

    def test_response_caching_respects_flag(self):
        fake_client = FakeGenAIClient(
            lambda m, c, cfg: FakeGenAIResponse(
                text=json.dumps(
                    {
                        "roles": [
                            {
                                "role": "Data Analyst",
                                "seniority_estimate": "junior",
                                "required_skills": ["SQL"],
                                "gap_analysis": "Solid baseline.",
                                "confidence": 0.75,
                            }
                        ]
                    }
                )
            )
        )
        ai_cached = AIClient(client=fake_client, enable_cache=True, cache_ttl_seconds=60)
        prompt = build_role_suggestion_prompt({"learner_id": "u1", "name": "Camille"}, num_roles=1)

        ai_cached.generate_structured(prompt, RoleSuggestionList)
        ai_cached.generate_structured(prompt, RoleSuggestionList)
        assert len(fake_client.models.calls) == 1
        assert ai_cached.stats.cache_hits == 1


@pytest.mark.best_case
class TestAIClientBestCase:
    def test_config_wires_timeout_and_response_schema_when_genai_types_present(self, monkeypatch):
        captured = {}

        class FakeHttpOptions:
            def __init__(self, timeout: int):
                self.timeout = timeout

        class FakeConfig:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        fake_types = py_types.SimpleNamespace(
            GenerateContentConfig=FakeConfig,
            HttpOptions=FakeHttpOptions,
        )
        monkeypatch.setattr(ai_mod, "types", fake_types)

        fake_client = FakeGenAIClient(
            lambda m, c, cfg: FakeGenAIResponse(
                text='{"questions": [{"question": "Quel est ton objectif mesurable sur 12 mois ?", "purpose": "clarify_goal"}]}',
                usage_metadata=FakeUsage(prompt_token_count=120, candidates_token_count=45),
            )
        )
        ai = AIClient(client=fake_client)
        res = ai.generate_structured(
            "[ROLE: diagnostic_questions] prompt",
            DiagnosticQuestionSet,
            timeout=12,
        )

        assert res.questions[0].purpose == "clarify_goal"
        assert captured["temperature"] == 0.1
        assert captured["response_mime_type"] == "application/json"
        assert captured["response_schema"] is DiagnosticQuestionSet
        assert captured["http_options"].timeout == 12_000
        assert ai.stats.failures == 0
        assert ai.stats.schema_retries == 0
