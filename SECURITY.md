# Security & Privacy Policy

## Supported Versions

Security fixes are applied to the active `main` branch (`0.3.x`).

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities or exposed API keys in public GitHub issues.
Report issues privately via GitHub Security Advisories on `https://github.com/Monde123/CareerAgent-` (or contact the maintainer directly) with:
- A concise description of the issue and potential impact
- Minimal reproduction steps (without live credentials)

## Built-in Security & Reliability Safeguards

1. **Credential Hygiene**:
   - Never hardcode keys; use `.env` locally (ignored via `.gitignore`) or environment variables.
   - Empty or whitespace-only API keys (`TAVILY_API_KEY=""`, `GEMINI_API_KEY="   "`) never trigger live API requests; `force_mock=True` overrides ambient environment keys during safe demo runs.
2. **Prompt Injection Containment**:
   - User profiles, CV content, and external web snippets are wrapped in `<USER_PROFILE>`, `<CV_TEXT>`, and `<SEARCH_RESULTS>` delimiters with explicit passive-data framing rules in `career_agent/prompts.py`.
   - `CareerAgentRuntime.analyze_cv()` rejects empty inputs, raw binary/PDF bytes (`%PDF-`, `\x00`), and oversized payloads (`> 50,000` characters) before any LLM call.
3. **Deterministic Grounding Verification**:
   - `find_opportunities()` verifies in Python that every returned URL matches a verbatim URL returned by `WebSearchTool`, dropping any hallucinated links into `_dropped_ungrounded_urls`.
   - `verify_certification_cost()` extracts prices strictly from search snippets without guessing FX conversion rates.
4. **PII & Local Storage Notice**:
   - Avoid sending unnecessary personally identifiable information (`email`, full address) when invoking external LLM providers in shared environments.
   - `career_agent/storage.py` writes JSON files atomically using UTF-8 and validates loaded profiles against `PostProfile`.
