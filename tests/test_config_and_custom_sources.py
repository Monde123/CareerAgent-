"""Isolated worst/middle/best case tests for CareerAgentConfig and CustomJsonJobProvider."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from career_agent.config import CareerAgentConfig, CustomJsonSourceConfig, DataSourcesConfig
from career_agent.job_providers import CompositeJobProvider, CustomJsonJobProvider


class _DummyResponse:
    def __init__(self, payload: Any, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


class _DummySession:
    def __init__(self, payload: Any = None, status_code: int = 200, exc: Optional[Exception] = None):
        self.payload = payload
        self.status_code = status_code
        self.exc = exc
        self.calls: list[Dict[str, Any]] = []

    def get(self, url: str, params: Any = None, headers: Any = None, timeout: int = 15) -> _DummyResponse:
        self.calls.append({"method": "GET", "url": url, "params": params, "headers": headers})
        if self.exc:
            raise self.exc
        return _DummyResponse(self.payload, status_code=self.status_code)

    def post(self, url: str, json: Any = None, headers: Any = None, timeout: int = 15) -> _DummyResponse:
        self.calls.append({"method": "POST", "url": url, "json": json, "headers": headers})
        if self.exc:
            raise self.exc
        return _DummyResponse(self.payload, status_code=self.status_code)


@pytest.mark.worst_case
def test_config_rejects_non_http_urls_and_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        CareerAgentConfig.from_file(tmp_path / "does_not_exist.json")

    with pytest.raises(ValueError, match="http:// or https://"):
        DataSourcesConfig(remotive_url="ftp://invalid.example/jobs")

    with pytest.raises(ValueError, match="http:// or https://"):
        CustomJsonSourceConfig(name="bad", url="file:///etc/passwd")


@pytest.mark.worst_case
def test_custom_json_provider_rejects_non_http_job_urls_and_handles_errors():
    src = CustomJsonSourceConfig(
        name="custom_feed",
        url="https://jobs.example.org/feed.json",
        items_path="data.items",
    )
    session = _DummySession(
        payload={
            "data": {
                "items": [
                    {
                        "title": "Data Analyst",
                        "url": "javascript:alert(1)",
                        "company": "BadCo",
                        "location": "Remote",
                        "description": "Python SQL",
                    }
                ]
            }
        }
    )
    provider = CustomJsonJobProvider(src, session=session)
    items, was_cached = provider.search("Data Analyst", max_results=5)
    assert items == []
    assert was_cached is False

    err_session = _DummySession(status_code=503)
    composite = CompositeJobProvider(
        session=err_session,
        enable_free_boards=False,
        data_sources=DataSourcesConfig(custom_sources=[src]),
    )
    batch = composite.search_jobs("Data Analyst")
    assert batch.results == []
    assert any("custom_feed" in err for err in batch.errors)


@pytest.mark.middle_case
def test_custom_json_provider_resolves_env_headers_and_nested_fields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CUSTOM_FEED_TOKEN", "secret-123")
    src = CustomJsonSourceConfig(
        name="partner_board",
        url="https://partner.example.org/api/v2/jobs",
        method="POST",
        headers={"Authorization": "Bearer ${CUSTOM_FEED_TOKEN}"},
        query_param="q",
        items_path="results.jobs",
        field_map={
            "title": "job_title",
            "url": "apply_link",
            "company": "org.name",
            "location": "place",
            "description": "summary",
            "published_at": "posted_on",
        },
    )
    session = _DummySession(
        payload={
            "results": {
                "jobs": [
                    {
                        "job_title": "Junior Data Analyst",
                        "apply_link": "https://partner.example.org/jobs/42",
                        "org": {"name": "DataCorp"},
                        "place": "Paris / Remote",
                        "summary": "<p>Python, SQL and Excel</p>",
                        "posted_on": "2026-12-01",
                    },
                    {
                        "job_title": "Pastry Chef",
                        "apply_link": "https://partner.example.org/jobs/99",
                        "org": {"name": "Bakery"},
                        "place": "Lyon",
                        "summary": "Croissants",
                    },
                ]
            }
        }
    )
    provider = CustomJsonJobProvider(src, session=session)
    items, was_cached = provider.search("Data Analyst", location="Remote", max_results=5)

    assert was_cached is False
    assert len(items) == 1
    assert items[0]["title"] == "Junior Data Analyst"
    assert items[0]["company"] == "DataCorp"
    assert items[0]["url"] == "https://partner.example.org/jobs/42"
    assert session.calls[0]["headers"]["Authorization"] == "Bearer secret-123"
    assert session.calls[0]["method"] == "POST"

    # Second call hits cache
    items_cached, was_cached_2 = provider.search("Data Analyst", location="Remote", max_results=5)
    assert was_cached_2 is True
    assert items_cached == items


@pytest.mark.best_case
def test_example_config_file_loads_cleanly():
    example_path = Path(__file__).resolve().parents[1] / "examples" / "career_agent.config.example.json"
    cfg = CareerAgentConfig.from_file(example_path)
    assert cfg.data_sources.remotive_enabled is True
    assert "professional" in cfg.audits.allowed_cv_tones
    assert cfg.audits.max_cv_chars == 50_000
