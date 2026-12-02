"""Independent unit tests for Pydantic profile models and LLM output schemas."""
from __future__ import annotations

import math
import pytest
from pydantic import ValidationError

from career_agent.models.profile import PostProfile, UpdateProfile
from career_agent.schemas import (
    CVOutput,
    DiagnosticQuestion,
    DiagnosticQuestionSet,
    ExtractedSkill,
    JobOpportunity,
    LearningResource,
    OpportunitiesSummary,
    Roadmap,
    RoleSuggestion,
    RoleSuggestionList,
)


@pytest.mark.worst_case
class TestProfileAndSchemasWorstCase:
    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"learner_id": "   ", "name": "Alice"},
            {"learner_id": "u1", "name": "   "},
            {"learner_id": "u1", "name": "Alice", "availability_hours_per_week": -1},
            {"learner_id": "u1", "name": "Alice", "availability_hours_per_week": 169},
            {"learner_id": "u1", "name": "Alice", "certification_budget_usd": -50},
            {"learner_id": "u1", "name": "Alice", "email": "not-an-email"},
            {"learner_id": "u1", "name": "Alice", "skills": [123]},
            {"learner_id": "u1", "name": "Alice", "potential_career_fields": ["A", "B", "C", "D"]},
            {"learner_id": "u1", "name": "Alice", "skill_levels": {"   ": "débutant"}},
            {"learner_id": "u1", "name": "Alice", "skill_levels": {"Python": "   "}},
        ],
    )
    def test_post_profile_rejects_invalid_and_boundary_inputs(self, bad_payload):
        with pytest.raises(ValidationError):
            PostProfile.model_validate(bad_payload)

    @pytest.mark.parametrize(
        "bad_update",
        [
            {"name": "   "},
            {"availability_hours_per_week": -5},
            {"availability_hours_per_week": 300},
            {"certification_budget_usd": -1},
            {"potential_career_fields": ["1", "2", "3", "4"]},
            {"skill_levels": {"SQL": "  "}},
        ],
    )
    def test_update_profile_cannot_bypass_bounds(self, bad_update):
        with pytest.raises(ValidationError):
            UpdateProfile.model_validate(bad_update)

    @pytest.mark.parametrize(
        "bad_role",
        [
            {"role": "  ", "seniority_estimate": "entry", "required_skills": ["SQL"], "gap_analysis": "ok", "confidence": 0.5},
            {"role": "Analyst", "seniority_estimate": "wizard", "required_skills": ["SQL"], "gap_analysis": "ok", "confidence": 0.5},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": [], "gap_analysis": "ok", "confidence": 0.5},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": ["  "], "gap_analysis": "ok", "confidence": 0.5},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": ["SQL"], "gap_analysis": "  ", "confidence": 0.5},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": ["SQL"], "gap_analysis": "ok", "confidence": 1.2},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": ["SQL"], "gap_analysis": "ok", "confidence": -0.1},
            {"role": "Analyst", "seniority_estimate": "entry", "required_skills": ["SQL"], "gap_analysis": "ok", "confidence": math.nan},
        ],
    )
    def test_role_suggestion_rejects_degenerate_llm_outputs(self, bad_role):
        with pytest.raises(ValidationError):
            RoleSuggestion.model_validate(bad_role)

    def test_role_suggestion_list_rejects_empty_roles(self):
        with pytest.raises(ValidationError):
            RoleSuggestionList.model_validate({"roles": []})

    @pytest.mark.parametrize(
        "bad_question",
        [
            {"question": "   ", "purpose": "clarify_goal"},
            {"question": "Quoi ?", "purpose": "clarify_goal"},
            {"question": "Quel est ton blocage principal ?", "purpose": "unknown_purpose"},
            {"question": "Quel est ton blocage principal ?", "purpose": ""},
        ],
    )
    def test_diagnostic_question_enforces_purpose_and_length(self, bad_question):
        with pytest.raises(ValidationError):
            DiagnosticQuestion.model_validate(bad_question)

    def test_diagnostic_set_rejects_empty_list(self):
        with pytest.raises(ValidationError):
            DiagnosticQuestionSet.model_validate({"questions": []})

    @pytest.mark.parametrize(
        "bad_skill",
        [
            {"skill": "Python", "years_experience": 2, "evidence": []},
            {"skill": "Python", "years_experience": -1.0, "evidence": ["Worked with Python"]},
            {"skill": "Python", "years_experience": 99.0, "evidence": ["Worked with Python"]},
            {"skill": "Python", "years_experience": math.inf, "evidence": ["Worked with Python"]},
            {"skill": "   ", "years_experience": None, "evidence": ["Something"]},
        ],
    )
    def test_extracted_skill_rejects_ungrounded_or_impossible_experience(self, bad_skill):
        with pytest.raises(ValidationError):
            ExtractedSkill.model_validate(bad_skill)

    @pytest.mark.parametrize("bad_url", ["javascript:alert(1)", "ftp://files.local/a", "not-a-url", "https://bad url.com", ""])
    def test_url_validators_reject_non_http_and_malformed_urls(self, bad_url):
        with pytest.raises(ValidationError):
            LearningResource.model_validate({"title": "Doc", "url": bad_url, "source": "Org"})
        with pytest.raises(ValidationError):
            JobOpportunity.model_validate({"title": "Job", "url": bad_url})

    def test_roadmap_rejects_temporally_impossible_schedule(self):
        with pytest.raises(ValidationError, match="duration|horizon"):
            Roadmap.model_validate(
                {
                    "role": "Data Engineer",
                    "horizon_months": 3,
                    "total_hours_per_week": 6,
                    "milestones": [
                        {
                            "name": "Overlong phase",
                            "duration_weeks": 40,
                            "objectives": ["Everything"],
                            "deliverable": "Repo",
                            "estimated_hours": 100,
                        }
                    ],
                }
            )

        with pytest.raises(ValidationError, match="capacity|estimated_hours"):
            Roadmap.model_validate(
                {
                    "role": "Data Engineer",
                    "horizon_months": 3,
                    "total_hours_per_week": 4,
                    "milestones": [
                        {
                            "name": "Impossible workload",
                            "duration_weeks": 8,
                            "objectives": ["Study 24/7"],
                            "deliverable": "Repo",
                            "estimated_hours": 500,
                        }
                    ],
                }
            )

    def test_cv_output_rejects_trivial_empty_cv(self):
        with pytest.raises(ValidationError):
            CVOutput.model_validate({"cv_text": "short", "sections": [{"heading": "Skills", "items": ["SQL"]}]})
        with pytest.raises(ValidationError):
            CVOutput.model_validate({"cv_text": "Valid CV body text here", "sections": []})


@pytest.mark.middle_case
class TestProfileAndSchemasMiddleCase:
    def test_profile_normalizes_messy_skills_and_applies_partial_update(self, middle_case_profile):
        profile = PostProfile.model_validate(
            {**middle_case_profile, "skills": ["  Excel ", "", "excel", "  SQL basique  ", "   "]}
        )
        assert profile.skills == ["Excel", "SQL basique"]

        update = UpdateProfile(availability_hours_per_week=12, english_level="B2")
        updated = update.apply_to(profile)
        assert updated.availability_hours_per_week == 12
        assert updated.english_level == "B2"
        assert updated.name == profile.name
        assert updated.skills == ["Excel", "SQL basique"]

    def test_merge_cv_skills_deduplicates_case_insensitively_without_mutating(self, middle_case_profile):
        original = PostProfile.model_validate(middle_case_profile)
        enriched = original.merge_cv_skills(
            [
                {"skill": "excel", "years_experience": 2.0, "evidence": ["2 ans macros Excel"]},
                {"skill": "Python", "years_experience": None, "evidence": ["Scripts automatisation"]},
            ]
        )
        assert original.cv_verified_skills == []
        assert "Python" not in original.skills
        assert enriched.skills == ["Excel", "Support client", "SQL basique", "Python"]
        assert len(enriched.cv_verified_skills) == 2

    def test_case_normalization_on_seniority_and_diagnostic_purpose(self):
        role = RoleSuggestion.model_validate(
            {
                "role": "  Data Analyst  ",
                "seniority_estimate": "  Junior ",
                "required_skills": ["SQL", "sql", "Python"],
                "gap_analysis": "Solid baseline, improve Python.",
                "confidence": 0.68,
            }
        )
        assert role.role == "Data Analyst"
        assert role.seniority_estimate == "junior"
        assert role.required_skills == ["SQL", "Python"]

        q = DiagnosticQuestion.model_validate(
            {"question": "Quel projet concret as-tu déjà livré ?", "purpose": "CHECK_SKILL_LEVEL"}
        )
        assert q.purpose == "check_skill_level"


@pytest.mark.best_case
class TestProfileAndSchemasBestCase:
    def test_full_profile_and_schemas_validate_cleanly(self, best_case_profile):
        profile = PostProfile.model_validate(best_case_profile)
        assert profile.learner_id == "learner_best_01"
        assert len(profile.experiences) == 1
        assert profile.potential_career_fields == ["Analytics Engineering", "Data Analysis"]

        opp = OpportunitiesSummary.model_validate(
            {
                "opportunities_summary": "2 offres correspondantes trouvées.",
                "opportunities": [
                    {"title": "Analytics Engineer", "url": "https://www.linkedin.com/jobs/view/123", "note": "Remote"}
                ],
                "sources_used": ["https://www.linkedin.com/jobs/view/123"],
            }
        )
        assert len(opp.opportunities) == 1
