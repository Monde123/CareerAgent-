---
name: career-agent
description: >-
  Use this skill when the user wants structured career transition advice, forensic CV skill auditing,
  adaptive diagnostic career interviews, realistic time- and budget-constrained learning roadmaps,
  verified real job opportunity searches, certification pricing checks, or a fact-locked tailored CV
  using the CareerAgent runtime.
---

# CareerAgent Public Skill

Run or orchestrate the 6-role **CareerAgent** pipeline deterministically without fabricating job URLs, certification prices, or resume credentials.

## When to Activate

- Auditing an existing CV/resume to extract strictly evidenced technical skills (`cv-audit`)
- Generating adaptive career diagnostic questions (`diagnostic`)
- Recommending realistic target roles calibrated to experience, budget, hours/week, and language level (`roles`)
- Building a mathematically coherent learning roadmap (`roadmap`)
- Searching and verifying real job openings (`opportunities`) or official certification fees (`cert-cost`)
- Drafting a fact-locked ATS CV that flags unverified claims with `(verify)` (`write-cv`)
- Running the full end-to-end headless pipeline (`pipeline`)

## Mandatory Integrity & Privacy Rules

1. **Never present mock data as real**: if `_search_was_mock` or `is_mock` is `true`, or text contains `[MOCK]`, explicitly inform the user that live `GEMINI_API_KEY`/`GOOGLE_CLOUD_PROJECT` or `TAVILY_API_KEY` credentials were not active.
2. **Never fabricate external URLs or prices**: report only URLs verified in `opportunities[].url` / `sources_used` / `source_urls`, and surface `status == "error"` or `"unverified"` honestly.
3. **Never invent CV facts**: preserve `(verify)` markers on unconfirmed claims in `write_cv` outputs.
4. **Minimize PII**: omit unnecessary personal fields (`email`) from profile JSON when invoking external LLM providers unless needed for local CV export.

## Workflow

### Step 1: Prepare Inputs

Build or validate a JSON profile (see [examples/sample_profile.json](./examples/sample_profile.json) and [references/schemas_and_env.md](./references/schemas_and_env.md)) plus an optional plain-text `.txt` CV file.

### Step 2: Execute Headless Runner

Run [scripts/run_career_plan.py](./scripts/run_career_plan.py):

```bash
# Safe offline dry-run (no API quota spent)
python skills/career-agent/scripts/run_career_plan.py \
  --profile skills/career-agent/examples/sample_profile.json \
  --mode pipeline \
  --mock

# Live job opportunities via scraping-free public JSON APIs (no Tavily key required)
python skills/career-agent/scripts/run_career_plan.py \
  --profile skills/career-agent/examples/sample_profile.json \
  --mode opportunities \
  --role "Data Analyst" \
  --location "Remote" \
  --live-jobs

# Full live run (uses GEMINI_API_KEY / GOOGLE_CLOUD_PROJECT, public job APIs, and TAVILY_API_KEY)
python skills/career-agent/scripts/run_career_plan.py \
  --profile path/to/profile.json \
  --cv path/to/cv.txt \
  --mode pipeline \
  --live-jobs \
  --output outputs/career_plan.json
```

Targeted single-role examples:

```bash
# Audit CV skills only
python skills/career-agent/scripts/run_career_plan.py --mode cv-audit --cv path/to/cv.txt

# Check certification price vs USD budget
python skills/career-agent/scripts/run_career_plan.py --mode cert-cost --cert "dbt Analytics Engineering Certification" --budget 250
```

If `career_agent` is not installed in the active Python environment yet:

```bash
pip install git+https://github.com/Monde123/CareerAgent-.git
# Optional for live Gemini calls:
pip install "career-agent[gemini] @ git+https://github.com/Monde123/CareerAgent-.git"
```

### Step 3: Verify Output Quality Before Presenting

Inspect the returned JSON before summarizing results to the user:
- Confirm `meta.ai_is_mock` / `meta.search_is_mock` (or `is_mock` / `_search_was_mock`).
- Check `opportunities.status` (`"ok"`, `"empty"`, `"error"`, or `"mock"`) and inspect `_dropped_ungrounded_urls`.
- Check `certification_check.status` (`"verified"`, `"unverified"`, `"error"`, `"mock"`) and `within_budget`.
- Confirm roadmap milestone durations and hours fit the user's weekly budget.

## Installing This Skill Elsewhere

Users can install this skill into their own workspace or global `~/.agents/skills/` directory via [scripts/install_skill.py](./scripts/install_skill.py):

```bash
python skills/career-agent/scripts/install_skill.py --scope user
```
