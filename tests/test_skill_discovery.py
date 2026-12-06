"""Isolated worst/middle/best case tests for guided skill discovery without a CV."""
from __future__ import annotations

import json

import pytest

from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.simple_cli import main


@pytest.mark.worst_case
def test_skill_discovery_rejects_empty_answers_and_bad_question_count():
    runtime = CareerAgentRuntime(ai=AIClient(force_mock=True))
    profile = {
        "learner_id": "u1",
        "name": "Sam",
        "skills": [],
        "availability_hours_per_week": 6,
    }
    with pytest.raises(ValueError, match="between 1 and 8"):
        runtime.generate_skill_discovery_questions(profile, num_questions=0)

    with pytest.raises(ValueError, match="qa_pairs cannot be empty"):
        runtime.discover_skills_from_answers(profile, [])


@pytest.mark.middle_case
def test_skill_discovery_merges_new_skills_without_duplicates():
    runtime = CareerAgentRuntime(ai=AIClient(force_mock=True))
    profile = {
        "learner_id": "u2",
        "name": "Camille",
        "skills": ["Excel"],
        "availability_hours_per_week": 8,
        "career_goal": "Data Analyst",
    }
    questions = runtime.generate_skill_discovery_questions(profile, target_career="Data Analyst", num_questions=3)
    assert len(questions) == 3

    enriched, extracted = runtime.discover_skills_from_answers(
        profile,
        [
            {"question": questions[0]["question"], "answer": "J'utilise Excel et SQL tous les jours."},
            {"question": questions[1]["question"], "answer": "J'ai automatisé des rapports avec Python."},
        ],
    )
    assert any(item["skill"] == "SQL" for item in extracted)
    assert any(item["skill"] == "Python" for item in extracted)
    assert enriched["skills"].count("Excel") == 1
    assert "SQL" in enriched["skills"]
    assert "Python" in enriched["skills"]


@pytest.mark.best_case
def test_simple_cli_discover_subcommand_end_to_end(capsys):
    answers = json.dumps([
        "J'utilise Excel et Power BI au quotidien",
        "J'ai écrit des requêtes SQL et un script Python",
    ])
    rc = main(["discover", "Data Analyst", "--answers", answers, "--mock"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["questions"]) == 4
    assert "SQL" in out["profile"]["skills"]
    assert "Python" in out["profile"]["skills"]
    assert "Power BI" in out["profile"]["skills"]
