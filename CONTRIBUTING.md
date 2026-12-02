# Contributing to CareerAgent

Thank you for contributing to **CareerAgent**! This repository prioritizes reliability, zero hallucination on external facts, and strict test isolation.

## Development Setup

```bash
git clone https://github.com/Monde123/CareerAgent-.git
cd CareerAgent-
python -m venv .venv
# Activate your venv, then:
pip install -e ".[dev]"
```

If you also want live Gemini API testing (optional):

```bash
pip install -e ".[gemini,dev]"
cp .env.example .env
```

## Core Engineering Rules

1. **Zero network or host env dependencies in tests**: every unit/integration test must run completely offline with `isolate_environment` and injected test doubles (`FakeGenAIClient`, `FakeHTTPSession`, `noop_sleep`, `tmp_path`).
2. **No mock-echo complacency**: tests should verify real validation bounds, schema repairs, retry mechanics, grounding filters, and error propagation—not tautological mock echoes.
3. **Zero warnings policy**: `pytest.ini` sets `filterwarnings = error`. Fix deprecation or runtime warnings immediately.
4. **Strict schema & grounding discipline**:
   - Every new LLM task must have a strict Pydantic v2 output model in `career_agent/schemas.py`.
   - External URLs, job postings, and prices must come verbatim from `WebSearchTool` results and never be fabricated.
   - Untrusted text (profiles, CVs, search snippets) must remain wrapped in explicit XML delimiters inside `career_agent/prompts.py`.

## Running the Test Suite

```bash
# Full suite (warnings treated as errors)
pytest -v

# Individual categories
pytest -m worst_case -v
pytest -m middle_case -v
pytest -m best_case -v

# Strict mock CLI smoke check
python -W error -m career_agent.cli
```

## Submitting Changes

1. Keep commits small, focused, and atomic (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`).
2. Add tests covering **worst case**, **middle case**, and **best case** for any behavioral change.
3. Never commit `.env`, API keys, `__pycache__/`, `.pytest_cache/`, or generated `outputs/` files.
