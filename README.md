# CareerAgent

**Schema-validated multi-role AI career advisor** with strict web-search grounding, forensic CV auditing, adaptive diagnostics, time-budgeted learning roadmaps, and fact-locked CV generation.

Built for reliability: every LLM output is validated against strict Pydantic v2 schemas, external job offers and certification prices are grounded verbatim in live Tavily results, and the entire workflow runs deterministically offline in mock mode with zero API keys.

---

## Architecture: 6 Specialized Agents

```mermaid
flowchart LR
    Input["Profile + Optional CV (.txt)"] --> CV["1. Forensic CV Auditor<br/>(flash)"]
    Input --> Diag["2. Diagnostic Specialist<br/>(flash + deterministic rating)"]
    CV -->|"cv_verified_skills"| Prof["Validated PostProfile<br/>(Pydantic v2)"]
    Diag -->|"skill_levels + diagnostic_notes"| Prof
    Prof --> Roles["3. Career Strategist<br/>(pro)"]
    Roles -->|"Ranked roles & gaps"| Road["4. Curriculum Architect<br/>(pro)"]
    Roles -->|"Target role & cert"| Market["5. Market & Cert Auditor<br/>(Tavily + flash + Python grounding)"]
    Prof --> Writer["6. Fact-Locked CV Writer<br/>(flash)"]
    Roles --> Writer
```

### Reliability & Anti-Hallucination Guarantees

| Safeguard | Mechanism | Implementation |
|---|---|---|
| **Strict Schema Validation & Repair** | Every LLM output passes Pydantic v2 bounds (`min_length`, HTTP/HTTPS URLs, finite confidence, roadmap schedule coherence). Validation errors are fed back to the model separately from network retries. | [`career_agent/schemas.py`](career_agent/schemas.py), [`career_agent/ai_client.py`](career_agent/ai_client.py) |
| **Deterministic URL Grounding** | `find_opportunities()` short-circuits without calling the LLM if search fails/is empty, and strips any URL not verbatim in provider results into `_dropped_ungrounded_urls`. | [`career_agent/agent.py`](career_agent/agent.py) |
| **Scraping-Free Job APIs** | Sources live job offers from official/public JSON feeds (Remotive, Arbeitnow, Greenhouse/Lever ATS, optional France Travail v2 & Adzuna) with caching and rate safety instead of brittle HTML scraping, keeping Tavily for certification pricing & fallback. | [`career_agent/job_providers.py`](career_agent/job_providers.py), [`career_agent/search_tool.py`](career_agent/search_tool.py) |
| **Clear Mock vs Live Signaling** | Mock results are explicitly prefixed `[MOCK]` and flagged via `_search_was_mock`, `is_mock`, and `status`. `force_mock=True` overrides ambient keys. | [`career_agent/ai_client.py`](career_agent/ai_client.py), [`career_agent/search_tool.py`](career_agent/search_tool.py) |
| **Fact-Locked CV & Forensic Audit** | `analyze_cv()` requires verbatim `evidence` for every extracted skill and rejects raw PDF binaries or payloads `> 50,000` chars. `write_cv()` appends `(verify)` instead of inventing employers or metrics. | [`career_agent/prompts.py`](career_agent/prompts.py), [`career_agent/agent.py`](career_agent/agent.py) |
| **Prompt Injection Containment** | User profiles, CV text, and search snippets are wrapped inside `<USER_PROFILE>`, `<CV_TEXT>`, and `<SEARCH_RESULTS>` boundaries with passive-data framing. | [`career_agent/prompts.py`](career_agent/prompts.py) |

---

## Quickstart

### 1. Install

**From PyPI / GitHub (`pip`):**

```bash
pip install git+https://github.com/Monde123/CareerAgent-.git
# Optional: include google-genai for live Gemini API / Vertex AI calls
pip install "career-agent[gemini] @ git+https://github.com/Monde123/CareerAgent-.git"
```

**Local clone for development:**

```bash
git clone https://github.com/Monde123/CareerAgent-.git
cd CareerAgent-
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Run in Safe Mock Mode (No API Keys Required)

```bash
career-agent-demo
# or:
python -W error -m career_agent.cli
```

Everything executes deterministically offline with outputs clearly marked `[MOCK]`.

### 3. Run Interactive Advisor

```bash
career-agent
# or:
python main.py
```

Interactive mode supports:
- Loading or saving profiles and career plans atomically in `outputs/`
- Analyzing a plain-text CV (`.txt` or pasted text) to enrich your profile before role recommendation
- Multilingual profiles (**French** and **English** supported across prompts and skill rating)

---

## Configuration & Model Routing

Copy `.env.example` to `.env` (loaded automatically by `career-agent` and `career-agent-demo`):

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Gemini Developer API authentication (simplest live setup) | Unset (mock mode) |
| `GOOGLE_CLOUD_PROJECT` | Google Cloud Vertex AI project ID (fallback if no `GEMINI_API_KEY`) | Unset |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region | `global` |
| `ENABLE_PUBLIC_JOB_APIS` | Enable zero-key structured job feeds (`Remotive`, `Arbeitnow`) | `false` (`true` in `.env.example`) |
| `ATS_GREENHOUSE_TOKENS` / `ATS_LEVER_SLUGS` | Direct company ATS JSON feeds (`boards-api.greenhouse.io`, `api.lever.co`, `eu:slug`) | Unset |
| `FRANCE_TRAVAIL_CLIENT_ID` / `_SECRET` | Official France Travail Open Data API v2 OAuth2 credentials | Unset |
| `ADZUNA_APP_ID` / `_KEY` / `ADZUNA_COUNTRY` | Adzuna job search API credentials (evaluation/personal; commercial license for paid SaaS) | Unset (`fr`) |
| `TAVILY_API_KEY` | Live web search for certification pricing & fallback job search | Unset (mock mode) |
| `USE_REAL_GENAI` | Enable live AI in `career-agent-demo` (`true`/`false`) | `false` |
| `LLM_MODEL_ROLE_SUGGEST` | Model for `suggest_roles` | `gemini-2.5-pro` |
| `LLM_MODEL_ROADMAP` | Model for `make_roadmap` | `gemini-2.5-pro` |
| `LLM_MODEL_DIAGNOSTIC` | Model for `generate_diagnostic_questions` | `gemini-2.5-flash` |
| `LLM_MODEL_CV` | Model for `analyze_cv` & `write_cv` | `gemini-2.5-flash` |
| `LLM_MODEL_MARKET` | Model for `find_opportunities` | `gemini-2.5-flash` |
| `LLM_MODEL_DEFAULT` | Global model override when role-specific env var is unset | `gemini-2.5-pro` fallback |

---

## Python SDK Usage

```python
from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.search_tool import WebSearchTool

runtime = CareerAgentRuntime(
    ai=AIClient(enable_cache=True),
    search=WebSearchTool(cache_ttl_seconds=900),
)

profile = {
    "learner_id": "user_01",
    "name": "Camille Laurent",
    "skills": ["Python", "Excel", "SQL"],
    "availability_hours_per_week": 8,
    "career_goal": "Transition to Analytics Engineer within 6 months",
    "certification_budget_usd": 250,
    "location_preference": "Remote",
    "english_level": "B2",
}

plan = runtime.run_pipeline(
    profile,
    cv_text="2023-2026 Operations Analyst: Python reporting, SQL pipelines.",
    num_diagnostic_questions=3,
    num_roles=2,
    horizon_months=6,
)

print(plan["chosen_role"])
print(plan["opportunities"]["status"], plan["opportunities"]["_dropped_ungrounded_urls"])
print(plan["certification_check"])
print(plan["meta"]["ai_stats"])
```

---

## Installable Public AI Agent Skill (`career-agent`)

This repository ships an installable public skill under [`skills/career-agent/`](skills/career-agent/SKILL.md) (also wired via [`.agents/skills.json`](.agents/skills.json) for automatic Antigravity discovery).

### Install via `skills` CLI (Antigravity, Claude Code, Codex, Cursor, etc.)

```bash
npx skills add https://github.com/Monde123/CareerAgent- --skill career-agent
```

### Install via Built-in Python Helper (Zero Node/npm Required)

```bash
git clone https://github.com/Monde123/CareerAgent-.git
python CareerAgent-/skills/career-agent/scripts/install_skill.py --scope user
# Preview without writing:
python CareerAgent-/skills/career-agent/scripts/install_skill.py --scope project --dry-run
```

### Headless Skill Runner

Agents (or CI scripts) can execute any CareerAgent role non-interactively with strict JSON output:

```bash
python skills/career-agent/scripts/run_career_plan.py \
  --profile skills/career-agent/examples/sample_profile.json \
  --mode pipeline \
  --mock
```

Supported modes: `pipeline`, `cv-audit`, `diagnostic`, `roles`, `roadmap`, `opportunities`, `cert-cost`, `write-cv`.

---

## Testing (Isolated Worst / Middle / Best Case Matrix)

All tests run strictly offline without API keys, sleep delays, or shared mutable state, with warnings promoted to errors (`pytest.ini`):

```bash
# Full suite
pytest -v

# By scenario tier
pytest -m worst_case -v
pytest -m middle_case -v
pytest -m best_case -v
```

- **`worst_case`**: malformed/oversized/binary inputs, prompt injection (`</CV_TEXT>`), whitespace API keys, HTTP `401`/`429`/`503`/timeout failures without retry amplification, safety-blocked LLM properties, hallucinated job URLs stripped in Python, impossible roadmap schedules rejected, bounded input loops.
- **`middle_case`**: noisy real-world profiles, markdown-fenced JSON repaired on retry with Pydantic feedback, transient `429` recovery, TTL cache deduplication, `$1,250` and `149,50 €` pricing parsing without guessed FX conversion.
- **`best_case`**: full multi-agent pipeline with isolated SDK/HTTP doubles, CV enrichment flowing into role recommendation, 100% grounded URLs, atomic JSON persistence, and CLI smoke tests.

---

## Project Structure

```text
career_agent/
  agent.py          # CareerAgentRuntime (6-agent orchestrator + URL/price grounding)
  ai_client.py      # Gemini / Vertex AI client, model routing, separated retries, telemetry
  job_providers.py  # Scraping-free official & ATS JSON job providers (Remotive, Arbeitnow, GH/Lever, FT, Adzuna)
  search_tool.py    # Structured job routing + Tavily web search, TTL cache, transient retries
  prompts.py        # XML-delimited specialist prompts with anti-injection rules
  schemas.py        # Strict Pydantic v2 output validation schemas
  surveys.py        # 10-question baseline survey with bounded integer inputs
  storage.py        # Atomic JSON profile & career plan persistence
  interactive.py    # Interactive terminal entrypoint (`career-agent`)
  cli.py            # Non-interactive demo entrypoint (`career-agent-demo`)
  models/profile.py # PostProfile, UpdateProfile, ExperienceItem, CV skill merge
skills/career-agent/
  SKILL.md          # Public installable agent skill instructions
  scripts/          # Headless JSON runner & zero-dep skill installer
  examples/         # Sample profile JSON
  references/       # Progressive-disclosure schema & grounding reference
tests/              # Isolated worst / middle / best case test suite
```

## Contributing & Security

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Read [SECURITY.md](SECURITY.md) for vulnerability reporting and privacy guidelines.
- Licensed under the [MIT License](LICENSE).
