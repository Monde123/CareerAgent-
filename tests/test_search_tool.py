"""Isolated tests for WebSearchTool (caching, transient retries, error reporting, mocks)."""
from __future__ import annotations

import pytest
import requests

from career_agent.search_tool import WebSearchTool
from tests.conftest import FakeHTTPResponse, FakeHTTPSession


@pytest.mark.worst_case
class TestWebSearchToolWorstCase:
    def test_whitespace_key_and_force_mock_stay_mock(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "   ")
        tool = WebSearchTool()
        assert tool.is_mock is True

        monkeypatch.setenv("TAVILY_API_KEY", "tvly-real-looking")
        forced = WebSearchTool(force_mock=True)
        assert forced.is_mock is True

    @pytest.mark.parametrize("bad_query", ["", "   \t\n  "])
    def test_blank_query_raises_value_error(self, bad_query):
        tool = WebSearchTool(force_mock=True)
        with pytest.raises(ValueError):
            tool.search_with_meta(bad_query)

    def test_non_transient_http_401_does_not_retry_and_is_not_cached(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep
        session = FakeHTTPSession(lambda u, j, t: FakeHTTPResponse(status_code=401, json_data={"error": "bad key"}))
        tool = WebSearchTool(api_key="tvly-bad", session=session, sleep_fn=sleep_fn, max_retries=3)

        resp1 = tool.search_with_meta("data analyst jobs")
        resp2 = tool.search_with_meta("data analyst jobs")

        assert resp1.error is not None
        assert "401" in resp1.error
        assert resp1.results == []
        assert resp1.is_mock is False
        assert len(session.calls) == 2  # Never cached errors, never retried 401
        assert sleeps == []
        assert tool.stats.errors == 2

    def test_timeout_exhausts_retries_and_backward_compat_search_returns_error_notice(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep

        def timeout_handler(url, json_body, timeout):
            raise requests.Timeout("Read timed out")

        session = FakeHTTPSession(timeout_handler)
        tool = WebSearchTool(api_key="tvly-test", session=session, sleep_fn=sleep_fn, max_retries=2)

        results = tool.search("python jobs")
        assert len(session.calls) == 2
        assert len(sleeps) == 1  # No sleep after final attempt
        assert results[0]["title"] == "Erreur de recherche"
        assert results[0]["url"] == ""
        assert tool.last_error is not None

    def test_malformed_json_payload_sets_explicit_error(self):
        session = FakeHTTPSession(lambda u, j, t: FakeHTTPResponse(status_code=200, json_data=["not", "a", "dict"]))
        tool = WebSearchTool(api_key="tvly-test", session=session)
        resp = tool.search_with_meta("sql price")
        assert resp.error is not None
        assert resp.results == []


@pytest.mark.middle_case
class TestWebSearchToolMiddleCase:
    def test_transient_429_recovers_on_retry_and_filters_empty_urls(self, noop_sleep):
        sleep_fn, sleeps = noop_sleep
        attempts = {"n": 0}

        def handler(url, json_body, timeout):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return FakeHTTPResponse(status_code=429, json_data={})
            return FakeHTTPResponse(
                status_code=200,
                json_data={
                    "results": [
                        {"title": "Missing URL", "url": "", "content": "ignore me"},
                        {"title": "Valid Job", "url": "https://linkedin.com/jobs/1", "content": "Remote SQL"},
                    ]
                },
            )

        session = FakeHTTPSession(handler)
        tool = WebSearchTool(api_key="tvly-test", session=session, sleep_fn=sleep_fn, max_retries=2)
        resp = tool.search_with_meta("  data   analyst  ")

        assert resp.error is None
        assert len(resp.results) == 1
        assert resp.results[0]["url"] == "https://linkedin.com/jobs/1"
        assert len(sleeps) == 1
        assert tool.stats.retries == 1

    def test_ttl_cache_deduplicates_normalized_queries(self):
        session = FakeHTTPSession(
            lambda u, j, t: FakeHTTPResponse(
                status_code=200,
                json_data={"results": [{"title": "Job", "url": "https://indeed.com/1", "content": "ok"}]},
            )
        )
        tool = WebSearchTool(api_key="tvly-test", session=session, cache_ttl_seconds=600)

        r1 = tool.search_with_meta("Data Analyst Paris", max_results=5)
        r2 = tool.search_with_meta("  data   analyst paris ", max_results=5)

        assert r1.cached is False
        assert r2.cached is True
        assert len(session.calls) == 1
        assert tool.stats.cache_hits == 1


@pytest.mark.best_case
class TestWebSearchToolBestCase:
    def test_job_and_certification_queries_and_mock_behavior(self):
        mock_tool = WebSearchTool(force_mock=True)
        resp = mock_tool.search_job_offers_with_meta("Analytics Engineer", location="Remote")
        assert resp.is_mock is True
        assert resp.error is None
        assert "[MOCK]" in resp.results[0]["title"]
        assert "Analytics Engineer" in resp.query
        assert "Remote" in resp.query
