"""Isolated Worst / Middle / Best case tests for scraping-free job providers and hybrid routing."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import pytest
import requests

from career_agent.agent import CareerAgentRuntime
from career_agent.ai_client import AIClient
from career_agent.job_providers import (
    ATSBoardJobProvider,
    AdzunaJobProvider,
    ArbeitnowJobProvider,
    CompositeJobProvider,
    FranceTravailJobProvider,
    RemotiveJobProvider,
    sanitize_html_snippet,
)
from career_agent.search_tool import WebSearchTool
from tests.conftest import FakeGenAIClient, FakeGenAIResponse, FakeHTTPResponse


class MultiMethodFakeSession:
    """Isolated HTTP session double supporting GET and POST without real network access."""

    def __init__(self, handler: Callable[[str, str, Dict[str, Any]], Any]):
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def get(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 15,
    ) -> Any:
        req = {"params": params or {}, "headers": headers or {}, "timeout": timeout}
        self.calls.append({"method": "GET", "url": url, **req})
        return self._handler("GET", url, req)

    def post(
        self,
        url: str,
        *,
        json: Any = None,
        data: Any = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: int = 15,
    ) -> Any:
        req = {"json": json, "data": data, "headers": headers or {}, "timeout": timeout}
        self.calls.append({"method": "POST", "url": url, **req})
        return self._handler("POST", url, req)


@pytest.mark.worst_case
class TestJobProvidersWorstCase:
    def test_force_mock_blocks_all_public_apis_even_when_env_enabled(self, monkeypatch):
        monkeypatch.setenv("ENABLE_PUBLIC_JOB_APIS", "true")
        monkeypatch.setenv("FRANCE_TRAVAIL_CLIENT_ID", "ft-id")
        monkeypatch.setenv("FRANCE_TRAVAIL_CLIENT_SECRET", "ft-secret")
        monkeypatch.setenv("ATS_GREENHOUSE_TOKENS", "stripe")

        session = MultiMethodFakeSession(
            lambda m, u, r: (_ for _ in ()).throw(AssertionError("Network call forbidden when force_mock=True"))
        )
        tool = WebSearchTool(force_mock=True, session=session)
        resp = tool.search_job_offers_with_meta("Data Analyst", location="Remote")
        assert resp.is_mock is True
        assert resp.providers_used == ["mock"]
        assert session.calls == []

    def test_remotive_enforces_throttle_when_cache_disabled(self):
        fake_clock = {"t": 100.0}
        session = MultiMethodFakeSession(
            lambda m, u, r: FakeHTTPResponse(status_code=200, json_data={"jobs": []})
        )
        provider = RemotiveJobProvider(
            session=session,
            cache_ttl_seconds=0,
            min_request_interval_seconds=31.0,
            clock_fn=lambda: fake_clock["t"],
        )
        provider.search("Data Analyst")
        fake_clock["t"] = 105.0  # Only 5 seconds elapsed -> violates 2 req/min policy
        with pytest.raises(RuntimeError, match="throttle"):
            provider.search("Python Engineer")
        assert len(session.calls) == 1

    def test_all_providers_failing_without_tavily_returns_explicit_error_status(self):
        session = MultiMethodFakeSession(
            lambda m, u, r: (_ for _ in ()).throw(requests.Timeout("Connection timed out"))
        )
        tool = WebSearchTool(session=session, enable_public_apis=True)
        runtime = CareerAgentRuntime(ai=AIClient(force_mock=True), search=tool)

        out = runtime.find_opportunities("Data Analyst")
        assert out["status"] == "error"
        assert out["opportunities"] == []
        assert out["_search_was_mock"] is False
        assert out["search_error"] is not None
        assert len(out["provider_warnings"]) == 2

    def test_malformed_provider_payload_and_bad_urls_filtered_and_html_stripped(self):
        cleaned = sanitize_html_snippet("<p>Build &amp; scale <b>SQL</b> pipelines</p><script>alert(1)</script>")
        assert "<" not in cleaned
        assert "Build & scale SQL pipelines" in cleaned

        def handler(method, url, req):
            if "remotive" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "jobs": [
                            {
                                "title": "Data Analyst",
                                "url": "javascript:alert(1)",  # Bad scheme must be rejected
                                "company_name": "EvilCorp",
                                "candidate_required_location": "Worldwide",
                                "description": "<p>SQL Python</p>",
                            }
                        ]
                    },
                )
            return FakeHTTPResponse(status_code=200, json_data={"unexpected": "shape"})

        session = MultiMethodFakeSession(handler)
        composite = CompositeJobProvider(session=session, enable_free_boards=True)
        batch = composite.search_jobs("Data Analyst")
        assert batch.results == []
        assert any("Arbeitnow" in err for err in batch.errors)

    def test_france_travail_oauth_failure_surfaces_cleanly(self):
        session = MultiMethodFakeSession(
            lambda m, u, r: FakeHTTPResponse(status_code=401, json_data={"error": "invalid_client"})
        )
        ft = FranceTravailJobProvider(client_id="bad", client_secret="bad", session=session)
        with pytest.raises(requests.HTTPError):
            ft.search("Data Analyst")


@pytest.mark.middle_case
class TestJobProvidersMiddleCase:
    def test_partial_provider_failure_still_returns_healthy_provider_results_and_warns(self):
        def handler(method, url, req):
            if "remotive" in url:
                return FakeHTTPResponse(status_code=503, json_data={})
            if "arbeitnow" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "data": [
                            {
                                "title": "Junior Data Analyst",
                                "url": "https://arbeitnow.com/jobs/101",
                                "company_name": "EuroData",
                                "location": "Berlin",
                                "remote": True,
                                "tags": ["SQL", "Python"],
                                "description": "<p>Build <strong>SQL</strong> dashboards.</p>",
                            },
                            {
                                "title": "Senior Chef",
                                "url": "https://arbeitnow.com/jobs/102",
                                "company_name": "Bistro",
                                "location": "Paris",
                                "remote": False,
                                "tags": ["Cooking"],
                                "description": "Kitchen management",
                            },
                        ]
                    },
                )
            if "greenhouse" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "jobs": [
                            {
                                "title": "Analytics Engineer (Data Analyst track)",
                                "absolute_url": "https://boards.greenhouse.io/acme/jobs/55",
                                "location": {"name": "Remote - Europe"},
                                "content": "<div>dbt, SQL, Python</div>",
                            }
                        ]
                    },
                )
            raise AssertionError(f"Unexpected request: {method} {url}")

        session = MultiMethodFakeSession(handler)
        composite = CompositeJobProvider(
            session=session,
            enable_free_boards=True,
            ats=ATSBoardJobProvider(greenhouse_tokens=["acme"], session=session),
        )
        tool = WebSearchTool(session=session, job_provider=composite)

        # Fake AI summarizes & attempts an invented URL; Python grounding must drop the fake URL!
        fake_ai = FakeGenAIClient(
            lambda m, c, cfg: FakeGenAIResponse(
                text=json.dumps(
                    {
                        "opportunities_summary": "2 offres réelles trouvées via Arbeitnow et Greenhouse.",
                        "opportunities": [
                            {"title": "Junior Data Analyst", "url": "https://arbeitnow.com/jobs/101", "note": "Remote EU"},
                            {"title": "Fake Link", "url": "https://fake-board.example/0", "note": "Hallucinated"},
                        ],
                        "sources_used": ["https://arbeitnow.com/jobs/101", "https://fake-board.example/0"],
                    }
                )
            )
        )
        runtime = CareerAgentRuntime(ai=AIClient(client=fake_ai), search=tool)
        out = runtime.find_opportunities("Data Analyst", location="Remote")

        assert out["status"] == "ok"
        assert out["_search_was_mock"] is False
        assert "Arbeitnow" in out["providers_used"]
        assert "ATS" in out["providers_used"]
        assert any("Remotive" in w for w in out["provider_warnings"])
        assert [o["url"] for o in out["opportunities"]] == ["https://arbeitnow.com/jobs/101"]
        assert out["_dropped_ungrounded_urls"] == ["https://fake-board.example/0"]

    def test_empty_structured_results_falls_back_to_tavily_when_key_configured(self):
        def handler(method, url, req):
            if method == "GET":
                return FakeHTTPResponse(status_code=200, json_data={"jobs": [], "data": []})
            if "tavily" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "results": [
                            {"title": "Tavily Job", "url": "https://indeed.com/view/9", "content": "SQL role"}
                        ]
                    },
                )
            raise AssertionError(f"Unexpected call: {method} {url}")

        session = MultiMethodFakeSession(handler)
        tool = WebSearchTool(api_key="tvly-live", session=session, enable_public_apis=True)
        resp = tool.search_job_offers_with_meta("Niche Quantum Role")

        assert resp.error is None
        assert resp.providers_used == ["Tavily"]
        assert resp.results[0]["url"] == "https://indeed.com/view/9"

    def test_lever_eu_and_adzuna_and_france_travail_oauth_token_reuse(self):
        fake_clock = {"t": 1000.0}

        def handler(method, url, req):
            if "francetravail.fr/connexion/oauth2" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={"access_token": "ft-token-abc", "expires_in": 1500},
                )
            if "api.francetravail.io" in url:
                assert req["headers"]["Authorization"] == "Bearer ft-token-abc"
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "resultats": [
                            {
                                "id": "175ABCD",
                                "intitule": "Data Analyst H/F",
                                "entreprise": {"nom": "DataCo"},
                                "lieuTravail": {"libelle": "69 - Lyon"},
                                "description": "SQL Python Power BI",
                            }
                        ]
                    },
                )
            if "api.eu.lever.co" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data=[
                        {
                            "text": "Analytics Engineer",
                            "hostedUrl": "https://jobs.eu.lever.co/alan/123",
                            "categories": {"location": "Paris"},
                            "workplaceType": "remote",
                            "descriptionPlain": "dbt SQL Python",
                        }
                    ],
                )
            if "api.adzuna.com" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "results": [
                            {
                                "title": "BI Data Analyst",
                                "redirect_url": "https://www.adzuna.fr/land/ad/456",
                                "company": {"display_name": "RetailSA"},
                                "location": {"display_name": "Lyon"},
                                "description": "SQL reporting",
                            }
                        ]
                    },
                )
            raise AssertionError(f"Unexpected {method} {url}")

        session = MultiMethodFakeSession(handler)
        ft = FranceTravailJobProvider(
            client_id="id", client_secret="sec", session=session, clock_fn=lambda: fake_clock["t"]
        )
        res_ft1, _ = ft.search("Data Analyst", location="Lyon")
        res_ft2, _ = ft.search("Data Engineer", location="Paris")
        assert res_ft1[0]["url"] == "https://candidat.francetravail.fr/offres/recherche/detail/175ABCD"
        assert len(res_ft2) == 1
        oauth_calls = [c for c in session.calls if "oauth2" in c["url"]]
        assert len(oauth_calls) == 1  # OAuth2 token cached across distinct queries!

        ats = ATSBoardJobProvider(lever_slugs=["eu:alan"], session=session)
        res_ats, _, errs = ats.search("Analytics Engineer", location="Paris")
        assert errs == []
        assert res_ats[0]["url"] == "https://jobs.eu.lever.co/alan/123"

        adzuna = AdzunaJobProvider(app_id="aid", app_key="akey", session=session)
        res_adz, _ = adzuna.search("Data Analyst", location="Lyon")
        assert res_adz[0]["url"] == "https://www.adzuna.fr/land/ad/456"


@pytest.mark.best_case
class TestJobProvidersBestCase:
    def test_remotive_caches_feed_and_serves_multiple_roles_with_zero_tavily_calls(self):
        fake_clock = {"t": 500.0}

        def handler(method, url, req):
            if "remotive" in url:
                return FakeHTTPResponse(
                    status_code=200,
                    json_data={
                        "jobs": [
                            {
                                "title": "Data Analyst",
                                "url": "https://remotive.com/remote-jobs/data/da-1",
                                "company_name": "CloudMetrics",
                                "candidate_required_location": "Worldwide",
                                "tags": ["SQL", "Python"],
                                "description": "<p>Remote Data Analyst using SQL and Python.</p>",
                                "publication_date": "2026-12-01",
                            },
                            {
                                "title": "Analytics Engineer",
                                "url": "https://remotive.com/remote-jobs/data/ae-2",
                                "company_name": "ScaleDB",
                                "candidate_required_location": "Europe",
                                "tags": ["dbt", "SQL"],
                                "description": "<p>Build dbt models.</p>",
                                "publication_date": "2026-12-01",
                            },
                        ]
                    },
                )
            if "arbeitnow" in url:
                return FakeHTTPResponse(status_code=200, json_data={"data": []})
            raise AssertionError(f"Tavily or unexpected endpoint must not be called: {method} {url}")

        session = MultiMethodFakeSession(handler)
        tool = WebSearchTool(
            api_key="tvly-present-but-unused",
            session=session,
            enable_public_apis=True,
            job_provider=CompositeJobProvider(
                session=session,
                enable_free_boards=True,
                remotive=RemotiveJobProvider(session=session, clock_fn=lambda: fake_clock["t"]),
                arbeitnow=ArbeitnowJobProvider(session=session, clock_fn=lambda: fake_clock["t"]),
            ),
        )

        r1 = tool.search_job_offers_with_meta("Data Analyst", location="Remote France")
        fake_clock["t"] = 510.0  # 10s later -> served from 6h feed cache, zero extra Remotive hits!
        r2 = tool.search_job_offers_with_meta("Analytics Engineer", location="Europe")

        assert r1.error is None
        assert r1.results[0]["url"] == "https://remotive.com/remote-jobs/data/da-1"
        assert "Source: Remotive" in r1.results[0]["snippet"]
        assert r2.cached is True
        assert r2.results[0]["url"] == "https://remotive.com/remote-jobs/data/ae-2"
        assert tool.stats.api_calls == 0  # Zero Tavily API calls consumed!
