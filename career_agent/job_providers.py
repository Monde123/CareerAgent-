"""Official, scraping-free structured job providers (Remotive, Arbeitnow, Greenhouse/Lever ATS,
and optional France Travail v2 & Adzuna APIs) with caching, HTML sanitization, and rate safety.
"""
from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9+#.]{2,}", re.IGNORECASE)
_STOP_WORDS = {
    "and", "the", "for", "with", "des", "les", "une", "pour", "avec",
    "senior", "junior", "mid", "entry", "remote", "h/f", "f/h", "cdi", "cdd",
}
_REMOTE_HINTS = {"remote", "télétravail", "teletravail", "anywhere", "worldwide", "full remote"}

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
GREENHOUSE_BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
LEVER_POSTINGS_URL = "https://api.lever.co/v0/postings/{slug}"
LEVER_EU_POSTINGS_URL = "https://api.eu.lever.co/v0/postings/{slug}"
FRANCE_TRAVAIL_TOKEN_URL = (
    "https://entreprise.francetravail.fr/connexion/oauth2/access_token?realm=%2Fpartenaire"
)
FRANCE_TRAVAIL_SEARCH_URL = "https://api.francetravail.io/partenaire/offresdemploi/v2/offres/search"
ADZUNA_SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"


def _clean_env(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _parse_csv_env(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def sanitize_html_snippet(raw: Optional[str], max_len: int = 320) -> str:
    """Convert HTML job descriptions into compact plain text without raw tags."""
    if not raw:
        return ""
    unescaped = html.unescape(str(raw))
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    collapsed = " ".join(no_tags.split())
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3].rstrip() + "..."
    return collapsed


def _extract_tokens(text: str) -> List[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    return [t for t in tokens if t not in _STOP_WORDS]


def _score_and_match_job(
    *,
    title: str,
    description: str,
    job_location: str,
    is_remote: bool,
    role: str,
    location: Optional[str],
) -> int:
    """Return a positive relevance score if the posting matches role/location, else 0."""
    role_tokens = _extract_tokens(role) or [role.strip().lower()]
    haystack_title = title.lower()
    haystack_full = f"{title} {description}".lower()

    title_hits = sum(1 for tok in role_tokens if tok in haystack_title)
    full_hits = sum(1 for tok in role_tokens if tok in haystack_full)

    if len(role_tokens) == 1:
        if full_hits == 0:
            return 0
    else:
        required_hits = max(1, (len(role_tokens) + 1) // 2)
        if full_hits < required_hits and title_hits == 0:
            return 0

    if location and location.strip():
        loc_clean = location.strip().lower()
        loc_tokens = [tok for tok in _extract_tokens(loc_clean) if tok not in _REMOTE_HINTS]
        wants_remote = any(hint in loc_clean for hint in _REMOTE_HINTS)
        job_loc_low = job_location.lower()

        if wants_remote and not (is_remote or any(h in job_loc_low for h in _REMOTE_HINTS)):
            return 0
        is_global_remote = is_remote and any(g in job_loc_low for g in ("worldwide", "anywhere", "global"))
        if loc_tokens and not any(tok in job_loc_low for tok in loc_tokens):
            if not (wants_remote and is_remote) and not is_global_remote:
                return 0

    return title_hits * 3 + full_hits


def _build_job_entry(
    *,
    title: str,
    url: str,
    company: str,
    location: str,
    source: str,
    description: str,
    published_at: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    clean_url = str(url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        return None
    clean_title = " ".join(str(title or "").split()) or clean_url
    clean_company = " ".join(str(company or "").split())
    clean_location = " ".join(str(location or "").split())
    clean_desc = sanitize_html_snippet(description, max_len=240)

    meta_parts = [p for p in (clean_company, clean_location, f"Source: {source}") if p]
    prefix = " | ".join(meta_parts)
    snippet = f"{prefix} — {clean_desc}" if clean_desc else prefix

    return {
        "title": clean_title,
        "url": clean_url,
        "snippet": snippet,
        "company": clean_company or None,
        "location": clean_location or None,
        "source": source,
        "published_at": published_at,
    }


@dataclass
class JobSearchBatch:
    results: List[Dict[str, Any]] = field(default_factory=list)
    providers_used: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    cached: bool = False


class _FeedCacheMixin:
    def __init__(
        self,
        *,
        session: Optional[Any] = None,
        timeout: int = 15,
        cache_ttl_seconds: int = 3600,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        self.session = session or requests.Session()
        self.timeout = max(1, int(timeout))
        self.cache_ttl_seconds = max(0, int(cache_ttl_seconds))
        self._clock = clock_fn or time.monotonic
        self._feed_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

    def _get_cached_feed(self, key: str) -> Optional[List[Dict[str, Any]]]:
        if self.cache_ttl_seconds <= 0 or key not in self._feed_cache:
            return None
        ts, data = self._feed_cache[key]
        if self._clock() - ts <= self.cache_ttl_seconds:
            return data
        del self._feed_cache[key]
        return None

    def _set_cached_feed(self, key: str, data: List[Dict[str, Any]]) -> None:
        if self.cache_ttl_seconds > 0:
            self._feed_cache[key] = (self._clock(), data)


class RemotiveJobProvider(_FeedCacheMixin):
    """Official Remotive Remote Jobs JSON API (no key; throttled <= 2 req/min + 6h cache)."""

    name = "Remotive"

    def __init__(
        self,
        *,
        session: Optional[Any] = None,
        timeout: int = 15,
        cache_ttl_seconds: int = 21_600,
        min_request_interval_seconds: float = 31.0,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(
            session=session,
            timeout=timeout,
            cache_ttl_seconds=cache_ttl_seconds,
            clock_fn=clock_fn,
        )
        self.min_request_interval_seconds = max(0.0, float(min_request_interval_seconds))
        self._last_fetch_ts: Optional[float] = None

    def search(self, role: str, location: Optional[str] = None, max_results: int = 5) -> Tuple[List[Dict[str, Any]], bool]:
        cached_jobs = self._get_cached_feed("remotive_all")
        was_cached = cached_jobs is not None
        jobs = cached_jobs

        if jobs is None:
            now = self._clock()
            if (
                self._last_fetch_ts is not None
                and (now - self._last_fetch_ts) < self.min_request_interval_seconds
            ):
                raise RuntimeError("Remotive client-side throttle active (max 2 req/min)")
            self._last_fetch_ts = now
            resp = self.session.get(REMOTIVE_API_URL, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
                raise ValueError("Unexpected Remotive JSON payload")
            jobs = [j for j in payload["jobs"] if isinstance(j, dict)]
            self._set_cached_feed("remotive_all", jobs)

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for item in jobs:
            title = str(item.get("title") or "")
            desc = str(item.get("description") or "")
            tags = " ".join(str(t) for t in (item.get("tags") or []))
            loc = str(item.get("candidate_required_location") or "Remote")
            score = _score_and_match_job(
                title=title,
                description=f"{tags} {desc}",
                job_location=f"Remote {loc}",
                is_remote=True,
                role=role,
                location=location,
            )
            if score <= 0:
                continue
            entry = _build_job_entry(
                title=title,
                url=str(item.get("url") or ""),
                company=str(item.get("company_name") or ""),
                location=loc,
                source=self.name,
                description=desc,
                published_at=item.get("publication_date"),
            )
            if entry:
                scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:max_results]], was_cached


class ArbeitnowJobProvider(_FeedCacheMixin):
    """Official Arbeitnow public JSON API (Europe/Global ATS listings; no key required)."""

    name = "Arbeitnow"

    def __init__(
        self,
        *,
        session: Optional[Any] = None,
        timeout: int = 15,
        cache_ttl_seconds: int = 3600,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(
            session=session,
            timeout=timeout,
            cache_ttl_seconds=cache_ttl_seconds,
            clock_fn=clock_fn,
        )

    def search(self, role: str, location: Optional[str] = None, max_results: int = 5) -> Tuple[List[Dict[str, Any]], bool]:
        cached_jobs = self._get_cached_feed("arbeitnow_p1")
        was_cached = cached_jobs is not None
        jobs = cached_jobs

        if jobs is None:
            resp = self.session.get(ARBEITNOW_API_URL, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise ValueError("Unexpected Arbeitnow JSON payload")
            jobs = [j for j in payload["data"] if isinstance(j, dict)]
            self._set_cached_feed("arbeitnow_p1", jobs)

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for item in jobs:
            title = str(item.get("title") or "")
            desc = str(item.get("description") or "")
            tags = " ".join(str(t) for t in (item.get("tags") or []))
            loc = str(item.get("location") or "")
            is_remote = bool(item.get("remote"))
            score = _score_and_match_job(
                title=title,
                description=f"{tags} {desc}",
                job_location=f"{loc} {'Remote' if is_remote else ''}",
                is_remote=is_remote,
                role=role,
                location=location,
            )
            if score <= 0:
                continue
            entry = _build_job_entry(
                title=title,
                url=str(item.get("url") or ""),
                company=str(item.get("company_name") or ""),
                location=f"{loc}{' (Remote)' if is_remote and 'remote' not in loc.lower() else ''}".strip() or "Europe",
                source=self.name,
                description=desc,
                published_at=str(item.get("created_at")) if item.get("created_at") is not None else None,
            )
            if entry:
                scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:max_results]], was_cached


class ATSBoardJobProvider(_FeedCacheMixin):
    """Official unauthenticated company ATS feeds (Greenhouse & Lever JSON endpoints)."""

    name = "ATS"

    def __init__(
        self,
        *,
        greenhouse_tokens: Optional[List[str]] = None,
        lever_slugs: Optional[List[str]] = None,
        session: Optional[Any] = None,
        timeout: int = 15,
        cache_ttl_seconds: int = 1800,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(
            session=session,
            timeout=timeout,
            cache_ttl_seconds=cache_ttl_seconds,
            clock_fn=clock_fn,
        )
        self.greenhouse_tokens = (
            greenhouse_tokens
            if greenhouse_tokens is not None
            else _parse_csv_env(os.getenv("ATS_GREENHOUSE_TOKENS"))
        )
        self.lever_slugs = (
            lever_slugs
            if lever_slugs is not None
            else _parse_csv_env(os.getenv("ATS_LEVER_SLUGS"))
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.greenhouse_tokens or self.lever_slugs)

    def _fetch_greenhouse_board(self, token: str) -> Tuple[List[Dict[str, Any]], bool]:
        cache_key = f"gh:{token.lower()}"
        cached = self._get_cached_feed(cache_key)
        if cached is not None:
            return cached, True
        url = GREENHOUSE_BOARD_URL.format(token=quote(token, safe=""))
        resp = self.session.get(url, params={"content": "true"}, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("jobs"), list):
            raise ValueError(f"Unexpected Greenhouse payload for {token!r}")
        normalized: List[Dict[str, Any]] = []
        for item in payload["jobs"]:
            if not isinstance(item, dict):
                continue
            loc_obj = item.get("location")
            loc_name = loc_obj.get("name", "") if isinstance(loc_obj, dict) else str(loc_obj or "")
            normalized.append(
                {
                    "title": str(item.get("title") or ""),
                    "url": str(item.get("absolute_url") or ""),
                    "company": token,
                    "location": str(loc_name),
                    "description": str(item.get("content") or ""),
                    "source": "Greenhouse",
                    "published_at": item.get("updated_at"),
                }
            )
        self._set_cached_feed(cache_key, normalized)
        return normalized, False

    def _fetch_lever_board(self, slug_spec: str) -> Tuple[List[Dict[str, Any]], bool]:
        is_eu = slug_spec.lower().startswith("eu:")
        slug = slug_spec[3:].strip() if is_eu else slug_spec.strip()
        cache_key = f"lever:{'eu:' if is_eu else ''}{slug.lower()}"
        cached = self._get_cached_feed(cache_key)
        if cached is not None:
            return cached, True
        template = LEVER_EU_POSTINGS_URL if is_eu else LEVER_POSTINGS_URL
        url = template.format(slug=quote(slug, safe=""))
        resp = self.session.get(url, params={"mode": "json"}, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected Lever payload for {slug!r}")
        normalized: List[Dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            cats = item.get("categories") if isinstance(item.get("categories"), dict) else {}
            loc_name = str(cats.get("location") or "")
            workplace = str(item.get("workplaceType") or "")
            if workplace and workplace.lower() not in loc_name.lower():
                loc_name = f"{loc_name} ({workplace})".strip()
            normalized.append(
                {
                    "title": str(item.get("text") or ""),
                    "url": str(item.get("hostedUrl") or item.get("applyUrl") or ""),
                    "company": slug,
                    "location": loc_name,
                    "description": str(item.get("descriptionPlain") or item.get("description") or ""),
                    "source": "Lever",
                    "published_at": str(item.get("createdAt")) if item.get("createdAt") is not None else None,
                }
            )
        self._set_cached_feed(cache_key, normalized)
        return normalized, False

    def search(
        self, role: str, location: Optional[str] = None, max_results: int = 5
    ) -> Tuple[List[Dict[str, Any]], bool, List[str]]:
        if not self.is_configured:
            return [], False, []

        all_items: List[Dict[str, Any]] = []
        board_errors: List[str] = []
        any_cached = False

        for token in self.greenhouse_tokens:
            try:
                items, was_cached = self._fetch_greenhouse_board(token)
                all_items.extend(items)
                any_cached = any_cached or was_cached
            except Exception as exc:
                board_errors.append(f"Greenhouse[{token}]: {exc}")

        for slug in self.lever_slugs:
            try:
                items, was_cached = self._fetch_lever_board(slug)
                all_items.extend(items)
                any_cached = any_cached or was_cached
            except Exception as exc:
                board_errors.append(f"Lever[{slug}]: {exc}")

        scored: List[Tuple[int, Dict[str, Any]]] = []
        for item in all_items:
            loc = item["location"]
            is_remote = "remote" in loc.lower()
            score = _score_and_match_job(
                title=item["title"],
                description=item["description"],
                job_location=loc,
                is_remote=is_remote,
                role=role,
                location=location,
            )
            if score <= 0:
                continue
            entry = _build_job_entry(
                title=item["title"],
                url=item["url"],
                company=item["company"],
                location=loc or "Unspecified",
                source=item["source"],
                description=item["description"],
                published_at=item.get("published_at"),
            )
            if entry:
                scored.append((score, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:max_results]], any_cached, board_errors


class FranceTravailJobProvider(_FeedCacheMixin):
    """Official France Travail API Offres d'emploi v2 (OAuth2 Open Data)."""

    name = "France Travail"

    def __init__(
        self,
        *,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        session: Optional[Any] = None,
        timeout: int = 15,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(session=session, timeout=timeout, cache_ttl_seconds=600, clock_fn=clock_fn)
        self.client_id = _clean_env(client_id) or _clean_env(os.getenv("FRANCE_TRAVAIL_CLIENT_ID"))
        self.client_secret = _clean_env(client_secret) or _clean_env(os.getenv("FRANCE_TRAVAIL_CLIENT_SECRET"))
        self._access_token: Optional[str] = None
        self._token_expiry: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def _get_token(self) -> str:
        now = self._clock()
        if self._access_token and now < self._token_expiry:
            return self._access_token

        resp = self.session.post(
            FRANCE_TRAVAIL_TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "scope": "api_offresdemploiv2 o2dsoffre",
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        token = str(payload.get("access_token") or "").strip()
        if not token:
            raise ValueError("France Travail OAuth2 response missing access_token")
        expires_in = int(payload.get("expires_in") or 1400)
        self._access_token = token
        self._token_expiry = now + max(60, expires_in - 30)
        return token

    def search(self, role: str, location: Optional[str] = None, max_results: int = 5) -> Tuple[List[Dict[str, Any]], bool]:
        if not self.is_configured:
            return [], False

        query_text = f"{role} {location}".strip() if location else role.strip()
        cache_key = f"ft:{query_text.lower()}:{max_results}"
        cached = self._get_cached_feed(cache_key)
        if cached is not None:
            return cached, True

        token = self._get_token()
        params = {
            "motsCles": query_text,
            "range": f"0-{max(0, max_results - 1)}",
        }
        resp = self.session.get(
            FRANCE_TRAVAIL_SEARCH_URL,
            params=params,
            headers={"Authorization": f"Bearer {token}"},
            timeout=self.timeout,
        )
        if getattr(resp, "status_code", 200) == 204:
            self._set_cached_feed(cache_key, [])
            return [], False
        resp.raise_for_status()
        payload = resp.json()
        offers = payload.get("resultats", []) if isinstance(payload, dict) else []
        if not isinstance(offers, list):
            raise ValueError("Unexpected France Travail search payload")

        results: List[Dict[str, Any]] = []
        for item in offers[:max_results]:
            if not isinstance(item, dict):
                continue
            offer_id = str(item.get("id") or "").strip()
            origin = item.get("origineOffre") if isinstance(item.get("origineOffre"), dict) else {}
            url = str(origin.get("urlOrigine") or "").strip()
            if not url and offer_id:
                url = f"https://candidat.francetravail.fr/offres/recherche/detail/{offer_id}"
            company_obj = item.get("entreprise") if isinstance(item.get("entreprise"), dict) else {}
            loc_obj = item.get("lieuTravail") if isinstance(item.get("lieuTravail"), dict) else {}
            entry = _build_job_entry(
                title=str(item.get("intitule") or ""),
                url=url,
                company=str(company_obj.get("nom") or ""),
                location=str(loc_obj.get("libelle") or "France"),
                source=self.name,
                description=str(item.get("description") or ""),
                published_at=item.get("dateCreation"),
            )
            if entry:
                results.append(entry)

        self._set_cached_feed(cache_key, results)
        return results, False


class AdzunaJobProvider(_FeedCacheMixin):
    """Official Adzuna Job Search API (optional via ADZUNA_APP_ID / ADZUNA_APP_KEY)."""

    name = "Adzuna"

    def __init__(
        self,
        *,
        app_id: Optional[str] = None,
        app_key: Optional[str] = None,
        country: Optional[str] = None,
        session: Optional[Any] = None,
        timeout: int = 15,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(session=session, timeout=timeout, cache_ttl_seconds=900, clock_fn=clock_fn)
        self.app_id = _clean_env(app_id) or _clean_env(os.getenv("ADZUNA_APP_ID"))
        self.app_key = _clean_env(app_key) or _clean_env(os.getenv("ADZUNA_APP_KEY"))
        self.default_country = (_clean_env(country) or _clean_env(os.getenv("ADZUNA_COUNTRY")) or "fr").lower()

    @property
    def is_configured(self) -> bool:
        return bool(self.app_id and self.app_key)

    def _resolve_country(self, location: Optional[str]) -> str:
        if not location:
            return self.default_country
        low = location.lower()
        if any(tok in low for tok in ("uk", "london", "manchester", "united kingdom")):
            return "gb"
        if any(tok in low for tok in ("usa", "united states", "new york", "san francisco")):
            return "us"
        if any(tok in low for tok in ("germany", "berlin", "munich", "deutschland")):
            return "de"
        if any(tok in low for tok in ("canada", "toronto", "montreal")):
            return "ca"
        return self.default_country

    def search(self, role: str, location: Optional[str] = None, max_results: int = 5) -> Tuple[List[Dict[str, Any]], bool]:
        if not self.is_configured:
            return [], False

        country = self._resolve_country(location)
        cache_key = f"adzuna:{country}:{role.lower()}:{(location or '').lower()}:{max_results}"
        cached = self._get_cached_feed(cache_key)
        if cached is not None:
            return cached, True

        params: Dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": role.strip(),
            "results_per_page": max_results,
        }
        if location and location.strip() and not any(h in location.lower() for h in _REMOTE_HINTS):
            params["where"] = location.strip()

        url = ADZUNA_SEARCH_URL.format(country=country)
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        raw_results = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(raw_results, list):
            raise ValueError("Unexpected Adzuna JSON payload")

        results: List[Dict[str, Any]] = []
        for item in raw_results[:max_results]:
            if not isinstance(item, dict):
                continue
            comp = item.get("company") if isinstance(item.get("company"), dict) else {}
            loc = item.get("location") if isinstance(item.get("location"), dict) else {}
            entry = _build_job_entry(
                title=str(item.get("title") or ""),
                url=str(item.get("redirect_url") or ""),
                company=str(comp.get("display_name") or ""),
                location=str(loc.get("display_name") or country.upper()),
                source=self.name,
                description=str(item.get("description") or ""),
                published_at=item.get("created"),
            )
            if entry:
                results.append(entry)

        self._set_cached_feed(cache_key, results)
        return results, False


class CompositeJobProvider:
    """Aggregates configured scraping-free official & ATS job providers with deduplication."""

    def __init__(
        self,
        *,
        session: Optional[Any] = None,
        timeout: int = 15,
        enable_free_boards: bool = True,
        remotive: Optional[RemotiveJobProvider] = None,
        arbeitnow: Optional[ArbeitnowJobProvider] = None,
        ats: Optional[ATSBoardJobProvider] = None,
        france_travail: Optional[FranceTravailJobProvider] = None,
        adzuna: Optional[AdzunaJobProvider] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ):
        shared_session = session or requests.Session()
        self.enable_free_boards = enable_free_boards
        self.remotive = remotive or RemotiveJobProvider(
            session=shared_session, timeout=timeout, clock_fn=clock_fn
        )
        self.arbeitnow = arbeitnow or ArbeitnowJobProvider(
            session=shared_session, timeout=timeout, clock_fn=clock_fn
        )
        self.ats = ats or ATSBoardJobProvider(
            session=shared_session, timeout=timeout, clock_fn=clock_fn
        )
        self.france_travail = france_travail or FranceTravailJobProvider(
            session=shared_session, timeout=timeout, clock_fn=clock_fn
        )
        self.adzuna = adzuna or AdzunaJobProvider(
            session=shared_session, timeout=timeout, clock_fn=clock_fn
        )

    @property
    def has_configured_sources(self) -> bool:
        return bool(
            self.enable_free_boards
            or self.ats.is_configured
            or self.france_travail.is_configured
            or self.adzuna.is_configured
        )

    def search_jobs(
        self, role: str, location: Optional[str] = None, max_results: int = 5
    ) -> JobSearchBatch:
        results: List[Dict[str, Any]] = []
        providers_used: List[str] = []
        errors: List[str] = []
        seen_urls = set()
        any_cached = False

        def _collect(provider_name: str, items: List[Dict[str, Any]], was_cached: bool) -> None:
            nonlocal any_cached
            any_cached = any_cached or was_cached
            if provider_name not in providers_used:
                providers_used.append(provider_name)
            for item in items:
                norm_url = item["url"].rstrip("/")
                if norm_url in seen_urls:
                    continue
                seen_urls.add(norm_url)
                results.append(item)

        if self.france_travail.is_configured:
            try:
                items, was_cached = self.france_travail.search(role, location=location, max_results=max_results)
                _collect(self.france_travail.name, items, was_cached)
            except Exception as exc:
                errors.append(f"{self.france_travail.name}: {exc}")

        if self.adzuna.is_configured:
            try:
                items, was_cached = self.adzuna.search(role, location=location, max_results=max_results)
                _collect(self.adzuna.name, items, was_cached)
            except Exception as exc:
                errors.append(f"{self.adzuna.name}: {exc}")

        if self.ats.is_configured:
            items, was_cached, board_errs = self.ats.search(role, location=location, max_results=max_results)
            if items or not board_errs:
                _collect(self.ats.name, items, was_cached)
            errors.extend(board_errs)

        if self.enable_free_boards:
            for provider in (self.remotive, self.arbeitnow):
                try:
                    items, was_cached = provider.search(role, location=location, max_results=max_results)
                    _collect(provider.name, items, was_cached)
                except Exception as exc:
                    errors.append(f"{provider.name}: {exc}")

        return JobSearchBatch(
            results=results[:max_results],
            providers_used=providers_used,
            errors=errors,
            cached=any_cached,
        )
