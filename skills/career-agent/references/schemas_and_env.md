# CareerAgent Schemas, Environment & Verification Reference

## Profile Schema (`PostProfile`)

Required fields:
- `learner_id` (non-empty string)
- `name` (non-empty string)

Key optional fields used across agents:
- `skills` (`list[str]`), `skill_levels` (`dict[str, str]`), `cv_verified_skills` (`list[dict]`)
- `experiences` (`list[{title, employer, start_date, end_date, achievements}]`)
- `experience_summary` (`str`), `career_goal` (`str`), `diagnostic_notes` (`str`)
- `availability_hours_per_week` (`0..168`), `certification_budget_usd` (`>= 0`)
- `location_preference`, `english_level`, `risk_tolerance`, `work_style_preference`, `learning_format_preference`
- `potential_career_fields` (`<= 3` items), `privacy_consent` (`bool`)

## Environment Variables

- `GEMINI_API_KEY` or `GOOGLE_API_KEY`: enables Gemini Developer API
- `GOOGLE_CLOUD_PROJECT` + `GOOGLE_CLOUD_LOCATION`: enables Vertex AI fallback
- `ENABLE_PUBLIC_JOB_APIS`: `"true"` enables scraping-free zero-key JSON job feeds (Remotive + Arbeitnow)
- `ATS_GREENHOUSE_TOKENS` / `ATS_LEVER_SLUGS`: comma-separated company board identifiers for direct ATS JSON feeds (prefix Lever EU slugs with `eu:`)
- `FRANCE_TRAVAIL_CLIENT_ID` + `FRANCE_TRAVAIL_CLIENT_SECRET`: enables France Travail Offres d'emploi v2 Open Data API
- `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` (+ `ADZUNA_COUNTRY`): enables Adzuna multi-country job search API
- `TAVILY_API_KEY`: enables live certification price verification & web fallback for job offers
- Model overrides: `LLM_MODEL_DEFAULT`, `LLM_MODEL_ROLE_SUGGEST`, `LLM_MODEL_ROADMAP`, `LLM_MODEL_DIAGNOSTIC`, `LLM_MODEL_CV`, `LLM_MODEL_MARKET`

## Grounding & Trust Flags in Outputs

- **`meta.ai_is_mock` / `meta.search_is_mock`**: `true` when running without live keys or with `--mock`. Never report `[MOCK]` items as verified market data.
- **`opportunities.status`**: `"ok"` | `"empty"` | `"error"` | `"mock"`.
- **`opportunities._dropped_ungrounded_urls`**: any URL emitted by the LLM that was NOT present verbatim in Tavily search results is stripped automatically and listed here.
- **`certification_check.status`**: `"verified"` | `"unverified"` | `"error"` | `"mock"`. `within_budget` is computed only when USD pricing or `"free"` is confirmed (never by guessing FX rates).
- **`generated_cv`**: unconfirmed facts or metrics are explicitly marked `(verify)`.
