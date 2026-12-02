"""Web search tool (Tavily API) with explicit mock fallback, TTL cache, transient retry,
and structured error reporting so failed searches never masquerade as verified results.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

TAVILY_URL = "https://api.tavily.com/search"
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _clean_key(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_query(query: str) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    cleaned = " ".join(query.split())
    if not cleaned:
        raise ValueError("query cannot be empty or whitespace")
    return cleaned


@dataclass
class SearchStats:
    queries: int = 0
    cache_hits: int = 0
    api_calls: int = 0
    retries: int = 0
    errors: int = 0


@dataclass
class SearchResponse:
    results: List[Dict[str, Any]] = field(default_factory=list)
    is_mock: bool = False
    error: Optional[str] = None
    cached: bool = False
    query: str = ""


class WebSearchTool:
    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        timeout: int = 15,
        max_retries: int = 2,
        cache_ttl_seconds: int = 900,
        session: Optional[Any] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        force_mock: bool = False,
    ):
        self.api_key = None if force_mock else (_clean_key(api_key) or _clean_key(os.getenv("TAVILY_API_KEY")))
        self.is_mock = self.api_key is None
        self.timeout = max(1, int(timeout))
        self.max_retries = max(1, int(max_retries))
        self.cache_ttl_seconds = max(0, int(cache_ttl_seconds))
        self.session = session or requests.Session()
        self._sleep = sleep_fn or time.sleep
        self._cache: Dict[Tuple[str, int], Tuple[float, List[Dict[str, Any]]]] = {}
        self.last_error: Optional[str] = None
        self.stats = SearchStats()

    def clear_cache(self) -> None:
        self._cache.clear()

    def _mock_results(self, query: str) -> List[Dict[str, Any]]:
        return [
            {
                "title": f"[MOCK] Résultat fictif pour : {query}",
                "url": "https://example.com/mock-result",
                "snippet": (
                    "Ceci est un résultat simulé car TAVILY_API_KEY n'est pas configurée. "
                    "Configure la clé pour obtenir de vraies données vérifiables."
                ),
            }
        ]

    def search_with_meta(self, query: str, max_results: int = 5) -> SearchResponse:
        """Execute a web search and return structured metadata including error/cache state."""
        cleaned_query = _clean_query(query)
        bounded_max = max(1, min(int(max_results), 20))
        self.stats.queries += 1
        self.last_error = None

        if self.is_mock:
            return SearchResponse(
                results=self._mock_results(cleaned_query),
                is_mock=True,
                error=None,
                cached=False,
                query=cleaned_query,
            )

        cache_key = (cleaned_query.lower(), bounded_max)
        if self.cache_ttl_seconds > 0 and cache_key in self._cache:
            ts, cached_results = self._cache[cache_key]
            if time.monotonic() - ts <= self.cache_ttl_seconds:
                self.stats.cache_hits += 1
                return SearchResponse(
                    results=[dict(item) for item in cached_results],
                    is_mock=False,
                    error=None,
                    cached=True,
                    query=cleaned_query,
                )
            del self._cache[cache_key]

        last_exc: Optional[str] = None
        for attempt in range(1, self.max_retries + 1):
            self.stats.api_calls += 1
            try:
                resp = self.session.post(
                    TAVILY_URL,
                    json={
                        "api_key": self.api_key,
                        "query": cleaned_query,
                        "max_results": bounded_max,
                        "search_depth": "basic",
                    },
                    timeout=self.timeout,
                )
                status_code = getattr(resp, "status_code", 200)
                if status_code in _TRANSIENT_STATUS_CODES and attempt < self.max_retries:
                    self.stats.retries += 1
                    last_exc = f"HTTP {status_code}"
                    self._sleep(1.5 * attempt)
                    continue

                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict) or not isinstance(data.get("results", []), list):
                    raise ValueError("Unexpected Tavily payload structure")

                results: List[Dict[str, Any]] = []
                for item in data.get("results", [])[:bounded_max]:
                    if not isinstance(item, dict):
                        continue
                    url = str(item.get("url", "") or "").strip()
                    if not url:
                        continue
                    results.append(
                        {
                            "title": str(item.get("title", "") or "").strip() or url,
                            "url": url,
                            "snippet": str(item.get("content", "") or "").strip(),
                        }
                    )

                if self.cache_ttl_seconds > 0:
                    self._cache[cache_key] = (time.monotonic(), [dict(r) for r in results])
                return SearchResponse(
                    results=results,
                    is_mock=False,
                    error=None,
                    cached=False,
                    query=cleaned_query,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = str(exc)
                if attempt < self.max_retries:
                    self.stats.retries += 1
                    self._sleep(1.5 * attempt)
                    continue
            except Exception as exc:
                last_exc = str(exc)
                break

        self.stats.errors += 1
        self.last_error = last_exc or "Unknown search failure"
        return SearchResponse(
            results=[],
            is_mock=False,
            error=self.last_error,
            cached=False,
            query=cleaned_query,
        )

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Backward-compatible search returning [{title, url, snippet}]."""
        resp = self.search_with_meta(query, max_results=max_results)
        if resp.error:
            return [
                {
                    "title": "Erreur de recherche",
                    "url": "",
                    "snippet": (
                        f"La recherche web a échoué : {resp.error}. "
                        "Vérifie TAVILY_API_KEY et ta connexion réseau."
                    ),
                }
            ]
        return resp.results

    def build_job_query(self, role: str, location: Optional[str] = None) -> str:
        clean_role = _clean_query(role)
        parts = [f'"{clean_role}"', "(jobs OR emploi OR hiring)"]
        if location and location.strip():
            parts.append(" ".join(location.split()))
        parts.append("(site:linkedin.com/jobs OR site:indeed.com OR site:welcometothejungle.com)")
        return " ".join(parts)

    def search_job_offers_with_meta(
        self, role: str, location: Optional[str] = None, max_results: int = 5
    ) -> SearchResponse:
        return self.search_with_meta(self.build_job_query(role, location=location), max_results=max_results)

    def search_job_offers(
        self, role: str, location: Optional[str] = None, max_results: int = 5
    ) -> List[Dict[str, Any]]:
        return self.search(self.build_job_query(role, location=location), max_results=max_results)

    def build_certification_query(self, certification_name: str) -> str:
        clean_cert = _clean_query(certification_name)
        return f'"{clean_cert}" official certification exam price fee cost'

    def search_certification_price_with_meta(
        self, certification_name: str, max_results: int = 3
    ) -> SearchResponse:
        return self.search_with_meta(
            self.build_certification_query(certification_name), max_results=max_results
        )

    def search_certification_price(
        self, certification_name: str, max_results: int = 3
    ) -> List[Dict[str, Any]]:
        return self.search(self.build_certification_query(certification_name), max_results=max_results)
