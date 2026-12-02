"""Isolated tests for interactive main.py, edge deduplication, empty search, free certs, and SDK init paths."""
from __future__ import annotations

import builtins
import json
import types as py_types

import pytest

import main as app_main
from career_agent import ai_client as ai_mod
from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.search_tool import WebSearchTool
from tests.conftest import FakeGenAIClient, FakeGenAIResponse, FakeHTTPResponse, FakeHTTPSession


@pytest.mark.worst_case
class TestPipelineAndEntrypointsWorstCase:
    def test_main_read_cv_input_rejects_oversized_and_non_utf8_files(self, tmp_path):
        big_file = tmp_path / "huge.txt"
        big_file.write_text("a" * (app_main.MAX_CV_FILE_BYTES + 10), encoding="utf-8")
        with pytest.raises(ValueError, match="volumineux"):
            app_main._read_cv_input(str(big_file))

        bad_encoding = tmp_path / "latin1_corrupt.txt"
        bad_encoding.write_bytes(b"\xff\xfe\xfd\x80\x81")
        with pytest.raises(UnicodeDecodeError):
            app_main._read_cv_input(str(bad_encoding))

    def test_run_pipeline_explicit_zero_hours_raises_value_error(self, best_case_profile):
        runtime = CareerAgentRuntime(ai=AIClient(force_mock=True), search=WebSearchTool(force_mock=True))
        with pytest.raises(ValueError, match="hours_per_week"):
            runtime.run_pipeline(best_case_profile, hours_per_week=0)

    def test_safety_blocked_property_on_response_text_triggers_schema_retry(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep
        calls = {"n": 0}

        class BlockedResponse:
            @property
            def text(self):
                raise ValueError("Response blocked by safety filter")

        def handler(model, contents, config):
            calls["n"] += 1
            if calls["n"] == 1:
                return BlockedResponse()
            return FakeGenAIResponse(
                text='{"skills": [{"skill": "SQL", "years_experience": null, "evidence": ["SQL queries"]}]}'
            )

        runtime = CareerAgentRuntime(
            ai=AIClient(client=FakeGenAIClient(handler), sleep_fn=sleep_fn),
            search=WebSearchTool(force_mock=True),
        )
        res = runtime.analyze_cv("Used SQL queries daily.")
        assert res[0]["skill"] == "SQL"
        assert calls["n"] == 2
        assert sleeps == []

    def test_find_opportunities_empty_results_short_circuits_without_llm(self):
        empty_session = FakeHTTPSession(
            lambda u, j, t: FakeHTTPResponse(status_code=200, json_data={"results": []})
        )
        ai_spy = FakeGenAIClient(
            lambda m, c, cfg: (_ for _ in ()).throw(AssertionError("LLM must not be called on empty results"))
        )
        runtime = CareerAgentRuntime(
            ai=AIClient(client=ai_spy),
            search=WebSearchTool(api_key="tvly-live", session=empty_session),
        )
        out = runtime.find_opportunities("Quantum Cobol Architect")
        assert out["status"] == "empty"
        assert out["opportunities"] == []
        assert len(ai_spy.models.calls) == 0

    def test_verify_certification_cost_unverified_when_no_price_in_snippets(self):
        session = FakeHTTPSession(
            lambda u, j, t: FakeHTTPResponse(
                status_code=200,
                json_data={
                    "results": [
                        {
                            "title": "Cert Overview",
                            "url": "https://vendor.org/overview",
                            "content": "Learn cloud architecture and take the proctored exam online.",
                        }
                    ]
                },
            )
        )
        runtime = CareerAgentRuntime(
            ai=AIClient(force_mock=True),
            search=WebSearchTool(api_key="tvly-live", session=session),
        )
        out = runtime.verify_certification_cost("Cloud Pro", budget_usd=100)
        assert out["status"] == "unverified"
        assert out["official_price_found"] is False
        assert out["within_budget"] is None


@pytest.mark.middle_case
class TestPipelineAndEntrypointsMiddleCase:
    def test_cv_deduplication_and_role_deduplication_and_free_cert(self):
        def handler(model, contents, config):
            if "[ROLE: cv_analysis]" in contents:
                return FakeGenAIResponse(
                    text=json.dumps(
                        {
                            "skills": [
                                {"skill": "Python", "years_experience": None, "evidence": ["Python scripts"]},
                                {"skill": "python", "years_experience": 2.0, "evidence": ["2 ans de Python backend"]},
                            ]
                        }
                    )
                )
            return FakeGenAIResponse(
                text=json.dumps(
                    {
                        "roles": [
                            {
                                "role": "Data Analyst",
                                "seniority_estimate": "junior",
                                "required_skills": ["SQL"],
                                "gap_analysis": "Good match.",
                                "confidence": 0.7,
                            },
                            {
                                "role": "data analyst",
                                "seniority_estimate": "mid",
                                "required_skills": ["SQL"],
                                "gap_analysis": "Duplicate role title.",
                                "confidence": 0.6,
                            },
                            {
                                "role": "BI Analyst",
                                "seniority_estimate": "junior",
                                "required_skills": ["Power BI"],
                                "gap_analysis": "Strong BI alignment.",
                                "confidence": 0.65,
                            },
                        ]
                    }
                )
            )

        free_session = FakeHTTPSession(
            lambda u, j, t: FakeHTTPResponse(
                status_code=200,
                json_data={
                    "results": [
                        {
                            "title": "FreeCodeCamp Cert",
                            "url": "https://www.freecodecamp.org/learn",
                            "content": "This certification is 100% free for all learners.",
                        }
                    ]
                },
            )
        )
        runtime = CareerAgentRuntime(
            ai=AIClient(client=FakeGenAIClient(handler)),
            search=WebSearchTool(api_key="tvly-live", session=free_session),
        )
        skills = runtime.analyze_cv("2 ans de Python backend et Python scripts.")
        assert len(skills) == 1
        assert skills[0]["years_experience"] == 2.0
        assert len(skills[0]["evidence"]) == 2

        roles = runtime.suggest_roles({"learner_id": "u1", "name": "Samir"}, num_roles=2)
        assert [r["role"] for r in roles] == ["Data Analyst", "BI Analyst"]

        cert = runtime.verify_certification_cost("FreeCodeCamp Data Cert", budget_usd=0)
        assert cert["status"] == "verified"
        assert cert["billing_model"] == "free"
        assert cert["price_amount"] == 0.0
        assert cert["within_budget"] is True

    def test_genai_provider_initialization_branches(self, monkeypatch):
        init_calls = []

        class FakeGenAIMod:
            @staticmethod
            def Client(**kwargs):
                init_calls.append(kwargs)
                if kwargs.get("project") == "broken-project":
                    raise RuntimeError("ADC credentials missing")
                return FakeGenAIClient(lambda m, c, cfg: FakeGenAIResponse(text="{}"))

        monkeypatch.setattr(ai_mod, "GENAI_AVAILABLE", True)
        monkeypatch.setattr(ai_mod, "genai", FakeGenAIMod)

        api_client = AIClient(api_key="gem-key-123")
        assert api_client.provider == "gemini_api"
        assert api_client.is_mock is False

        vertex_client = AIClient(project="my-gcp-proj", location="europe-west1")
        assert vertex_client.provider == "vertex_ai"
        assert vertex_client.is_mock is False

        broken_client = AIClient(project="broken-project")
        assert broken_client.is_mock is True
        assert "ADC credentials missing" in (broken_client.init_error or "")

        assert init_calls == [
            {"api_key": "gem-key-123"},
            {"vertexai": True, "project": "my-gcp-proj", "location": "europe-west1"},
            {"vertexai": True, "project": "broken-project", "location": "global"},
        ]


@pytest.mark.best_case
class TestPipelineAndEntrypointsBestCase:
    def test_interactive_main_saves_and_reloads_profile_in_isolated_dir(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.chdir(tmp_path)
        cv_file = tmp_path / "my_cv.txt"
        cv_file.write_text("Camille - 2024 Stage SQL et Python", encoding="utf-8")

        # Run 1: full interactive survey + CV file + diagnostic + write CV + save JSON
        run1_answers = iter(
            [
                "Support Data",      # [1/10] job_title
                "Python, Excel",     # [2/10] skills
                "Data",              # [3/10] interests
                "Technique",         # [4/10] work_style
                "8",                 # [5/10] hours_per_week
                "100",               # [6/10] budget
                "Projets",           # [7/10] learning_format
                "Data Analyst",      # [8/10] career_goal
                "Remote",            # [9/10] location
                "Stable",            # [10/10] risk
                "Camille Test",      # name
                "B2",                # english_level
                "o",                 # has_cv
                str(cv_file),        # cv_path
                "2",                 # rate Python (enriched includes SQL too)
                "1",                 # rate Excel
                "1",                 # rate SQL
                "Manque de pratique",# diag Q1
                "Projet dashboard",  # diag Q2
                "CDI junior",        # diag Q3
                "Aucune",            # diag Q4
                "o",                 # want_cv
                "o",                 # save_choice
            ]
        )
        monkeypatch.setattr(builtins, "input", lambda prompt="": next(run1_answers))
        app_main.main()

        profile_file = tmp_path / "outputs" / "profile.json"
        plan_file = tmp_path / "outputs" / "career_plan.json"
        assert profile_file.is_file()
        assert plan_file.is_file()

        saved_profile = json.loads(profile_file.read_text(encoding="utf-8"))
        assert "SQL" in saved_profile["skills"]
        assert saved_profile["english_level"] == "B2"

        saved_plan = json.loads(plan_file.read_text(encoding="utf-8"))
        assert saved_plan["generated_cv"] is not None
        assert saved_plan["chosen_role"]

        # Run 2: reload saved profile from outputs/profile.json
        run2_answers = iter(
            [
                "o",       # reload profile
                "n",       # skip CV re-analysis
                "2",       # rate Python
                "1",       # rate Excel
                "2",       # rate SQL
                "R1",
                "R2",
                "R3",
                "R4",
                "n",       # skip CV write
                "n",       # skip save
            ]
        )
        monkeypatch.setattr(builtins, "input", lambda prompt="": next(run2_answers))
        app_main.main()
        out = capsys.readouterr().out
        assert "Plan de carrière terminé." in out
