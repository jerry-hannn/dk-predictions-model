"""Market odds normalization, Shin/Power de-vigging, and live/quota-safe The Odds API client."""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import requests
from requests.adapters import HTTPAdapter

from src.config import get_settings, parse_odds_api_keys
from src.engine.dk_math import american_to_implied_prob, clamp_prob, normalize_player_name
from src.storage.db import Database


# --- Shared, pooled HTTP transport -------------------------------------------------------
# Creating a new httpx.Client per request forces a fresh TCP + TLS handshake every call
# (the dominant cost of a cold slate build). A single module-level client is thread-safe
# and keeps connections alive across ESPN / Odds API requests.
_HTTP_LIMITS = httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=30.0)
_RETRY_STATUSES = frozenset({502, 503, 504})
_RETRY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,  # server closed a pooled keep-alive connection
    httpx.PoolTimeout,
)
_http_lock = threading.Lock()
_httpx_client: httpx.Client | None = None
_requests_session: requests.Session | None = None
_use_requests_fallback = False


def _get_httpx_client() -> httpx.Client:
    global _httpx_client
    if _httpx_client is None:
        with _http_lock:
            if _httpx_client is None:
                _httpx_client = httpx.Client(limits=_HTTP_LIMITS, timeout=10.0)
    return _httpx_client


def _get_requests_session() -> requests.Session:
    global _requests_session
    if _requests_session is None:
        with _http_lock:
            if _requests_session is None:
                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=16, pool_maxsize=64)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                _requests_session = sess
    return _requests_session


def _close_http_clients() -> None:
    if _httpx_client is not None:
        _httpx_client.close()
    if _requests_session is not None:
        _requests_session.close()


atexit.register(_close_http_clients)


def _redact_api_key(text: str) -> str:
    """Strip `apiKey=...` query values from exception text before it is surfaced to the UI."""
    return re.sub(r"(apiKey=)[^&\s'\"]+", r"\1***", str(text))


def http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
    raise_for_status: bool = True,
) -> Any:
    """
    Execute an HTTP GET via a shared, connection-pooled httpx client (one retry with short
    backoff on connect failures / dropped keep-alive connections / 502-504), gracefully
    falling back to a pooled requests.Session when container NO_PROXY contains unbracketed
    IPv6 literals (e.g. `::1`) that trigger httpx.InvalidURL.
    """
    global _use_requests_fallback
    if "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("ALLOW_PYTEST_NETWORK") != "1":
        raise RuntimeError("Live network disabled during pytest")

    # Fail fast on unreachable hosts instead of burning the full read timeout on connect
    req_timeout = httpx.Timeout(timeout, connect=min(float(timeout), 5.0))
    attempts = 2
    resp: Any = None
    for attempt in range(attempts):
        try:
            if _use_requests_fallback:
                resp = _get_requests_session().get(
                    url, params=params, headers=headers, timeout=(min(float(timeout), 5.0), timeout)
                )
            else:
                try:
                    resp = _get_httpx_client().get(
                        url, params=params, headers=headers, timeout=req_timeout
                    )
                except httpx.InvalidURL:
                    _use_requests_fallback = True
                    resp = _get_requests_session().get(
                        url, params=params, headers=headers, timeout=(min(float(timeout), 5.0), timeout)
                    )
        except _RETRY_EXCEPTIONS + (requests.ConnectionError,):
            if attempt + 1 >= attempts:
                raise
            time.sleep(0.25 * (attempt + 1))
            continue
        if resp.status_code in _RETRY_STATUSES and attempt + 1 < attempts:
            time.sleep(0.25 * (attempt + 1))
            continue
        break
    if raise_for_status:
        resp.raise_for_status()
    return resp


# Sharpness weights when aggregating multi-book consensus
BOOK_SHARPNESS_WEIGHTS: dict[str, float] = {
    "pinnacle": 3.2,
    "circa": 2.6,
    "bookmaker": 2.3,
    "lowvig": 2.2,
    "betfair_ex_eu": 2.1,
    "matchbook": 2.0,
    "betonlineag": 1.85,
    "fanduel": 1.45,
    "draftkings": 1.35,
    "bovada": 1.1,
    "betrivers": 1.05,
    "betmgm": 1.0,
    "caesars": 1.0,
    "espnbet": 1.0,
}

# Explicit allowlist of genuine sharp market-makers and low-margin exchanges.
# Soft US retail books (BetMGM, Caesars, Bovada, BetRivers, ESPN Bet) are excluded from
# true sharp-only consensus whenever at least one book in this set is present.
SHARP_BOOK_KEYS: frozenset[str] = frozenset(
    {
        "pinnacle",
        "circa",
        "bookmaker",
        "lowvig",
        "betfair_ex_eu",
        "matchbook",
        "betonlineag",
    }
)

LOPSIDED_MARKET_THRESHOLD: float = 0.65

PROP_MARKET_MAP_NBA = {
    "player_points": "points",
    "player_rebounds": "rebounds",
    "player_assists": "assists",
    "player_threes": "fg3m",
    "player_points_rebounds_assists": "pra",
}

PROP_MARKET_MAP_NFL = {
    "player_pass_yds": "passing_yards",
    "player_pass_tds": "passing_tds",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
}


def devig_multiplicative(raw_prob_a: float, raw_prob_b: float) -> tuple[float, float]:
    total = raw_prob_a + raw_prob_b
    if total <= 0:
        return 0.5, 0.5
    return raw_prob_a / total, raw_prob_b / total


def devig_power(raw_prob_a: float, raw_prob_b: float) -> tuple[float, float]:
    """
    Power method de-vigging: finds exponent k >= 1 such that q_a^k + q_b^k = 1.
    Properly accounts for favorite-longshot bias (longshots carry more vig than favorites).
    """
    qa = clamp_prob(raw_prob_a, 1e-6)
    qb = clamp_prob(raw_prob_b, 1e-6)
    if abs((qa + qb) - 1.0) < 1e-6:
        return qa, qb
    if qa + qb < 1.0:
        return devig_multiplicative(qa, qb)

    lo, hi = 1.0, 10.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        val = (qa**mid) + (qb**mid)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    pa = qa**k
    pb = 1.0 - pa
    return clamp_prob(pa), clamp_prob(pb)


def devig_shin(raw_prob_a: float, raw_prob_b: float) -> tuple[float, float]:
    """
    Exact two-outcome Shin (1993) de-vigging formula solving for insider trading proportion z.
    """
    qa = clamp_prob(raw_prob_a, 1e-6)
    qb = clamp_prob(raw_prob_b, 1e-6)
    s = qa + qb
    if s <= 1.0 + 1e-6:
        return devig_multiplicative(qa, qb)

    lo, hi = 0.0, min(0.99, s - 1.0 + 1e-6)
    for _ in range(60):
        z = 0.5 * (lo + hi)
        lhs = math.sqrt(z * z + 4.0 * (1.0 - z) * (qa * qa) / s) + math.sqrt(
            z * z + 4.0 * (1.0 - z) * (qb * qb) / s
        )
        if lhs > 2.0:
            lo = z
        else:
            hi = z
    z = 0.5 * (lo + hi)
    pa = (math.sqrt(z * z + 4.0 * (1.0 - z) * (qa * qa) / s) - z) / (2.0 * (1.0 - z))
    pb = 1.0 - pa
    return clamp_prob(pa), clamp_prob(pb)


def devig_pair_diagnostics(
    raw_prob_a: float,
    raw_prob_b: float,
    *,
    lopsided_threshold: float = LOPSIDED_MARKET_THRESHOLD,
) -> dict[str, float | bool]:
    """
    Compare Proportional, Power, and Shin de-vigging for a two-way market.
    On lopsided markets (max implied prob > lopsided_threshold), Shin and Power diverge;
    the conservative estimate for each side takes min(shin, power) so de-vig model error
    never inflates apparent edge.
    """
    qa = clamp_prob(raw_prob_a, 1e-6)
    qb = clamp_prob(raw_prob_b, 1e-6)
    shin_a, shin_b = devig_shin(qa, qb)
    power_a, power_b = devig_power(qa, qb)
    mult_a, mult_b = devig_multiplicative(qa, qb)
    spread = abs(shin_a - power_a)
    is_lopsided = max(qa, qb) > lopsided_threshold
    cons_a = min(shin_a, power_a) if is_lopsided else shin_a
    cons_b = min(shin_b, power_b) if is_lopsided else shin_b
    return {
        "shin_a": shin_a,
        "shin_b": shin_b,
        "power_a": power_a,
        "power_b": power_b,
        "multiplicative_a": mult_a,
        "multiplicative_b": mult_b,
        "conservative_a": cons_a,
        "conservative_b": cons_b,
        "method_spread": spread,
        "overround": max(0.0, (qa + qb) - 1.0),
        "is_lopsided": is_lopsided,
    }


def devig_american_pair_conservative(
    odds_a: float,
    odds_b: float,
    *,
    lopsided_threshold: float = LOPSIDED_MARKET_THRESHOLD,
) -> tuple[float, float, float]:
    """
    Return (conservative_prob_a, conservative_prob_b, method_spread) for an American odds pair.
    On lopsided markets (> 65% favorite), each side takes min(Shin, Power) to guard against
    favorite-longshot de-vig divergence.
    """
    qa = american_to_implied_prob(odds_a)
    qb = american_to_implied_prob(odds_b)
    diag = devig_pair_diagnostics(qa, qb, lopsided_threshold=lopsided_threshold)
    return (
        float(diag["conservative_a"]),
        float(diag["conservative_b"]),
        float(diag["method_spread"]),
    )


def devig_american_pair(
    odds_a: float, odds_b: float, method: str = "shin"
) -> tuple[float, float]:
    """Convert a two-way American odds pair (e.g., -115 / -105 or -165 / +140) to true probs."""
    qa = american_to_implied_prob(odds_a)
    qb = american_to_implied_prob(odds_b)
    if method == "power":
        return devig_power(qa, qb)
    if method == "multiplicative":
        return devig_multiplicative(qa, qb)
    if method == "conservative":
        ca, cb, _ = devig_american_pair_conservative(odds_a, odds_b)
        return ca, cb
    return devig_shin(qa, qb)


def _parse_utc_dt(iso_str: str | None) -> datetime | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _iso_age_seconds(iso_str: str | None) -> float | None:
    dt = _parse_utc_dt(iso_str)
    if dt is None:
        return None
    return max(0.0, round((datetime.now(timezone.utc) - dt).total_seconds(), 1))


def _safe_american(val: Any) -> float | None:
    """Parse an American price, rejecting missing / NaN / impossible (|odds| < 100) values."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f) or abs(f) < 100.0:
        return None
    return f


def _safe_point(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _normalize_team_tokens(name: str) -> str:
    s = str(name or "").lower().strip()
    replacements = {
        "la clippers": "los angeles clippers",
        "ny knicks": "new york knicks",
        "ny giants": "new york giants",
        "ny jets": "new york jets",
    }
    return replacements.get(s, s)


def _teams_match(a: str, b: str) -> bool:
    na = _normalize_team_tokens(a)
    nb = _normalize_team_tokens(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    # Mascot match (last word, e.g. "clippers", "timberwolves", "commanders")
    ta = na.split()[-1]
    tb = nb.split()[-1]
    return len(ta) >= 4 and ta == tb


def odds_api_key_fingerprint(raw: str) -> str:
    """Return a stable, non-reversible 12-char identifier for an Odds API key."""
    return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:12]


def mask_odds_api_key(raw: str) -> str:
    """Return a safe display mask for an Odds API key (last 4 chars only)."""
    if not raw:
        return ""
    if len(raw) <= 4:
        return "••••"
    return f"••••{raw[-4:]}"


def _header_get(headers: Any, name: str) -> Any:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return val
        lower_name = name.lower()
        val = headers.get(lower_name)
        if val is not None:
            return val
        for k, v in headers.items():
            if str(k).lower() == lower_name:
                return v
    return None


def _safe_int_opt(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


# Thread-safe in-process pool state for distributing concurrent requests across multiple keys.
_KEY_POOL_LOCK = threading.Lock()
_KEY_LAST_REQ_TS: dict[str, float] = {}
_KEY_IN_FLIGHT: dict[str, int] = {}
_RR_COUNTER: int = 0


def _reset_key_pool_state() -> None:
    """Reset in-memory key pool pacing/round-robin counters (for tests)."""
    global _RR_COUNTER
    with _KEY_POOL_LOCK:
        _KEY_LAST_REQ_TS.clear()
        _KEY_IN_FLIGHT.clear()
        _RR_COUNTER = 0


class OddsClient:
    """Multi-book sharp consensus & DraftKings live line client via The Odds API v4 (multi-key pool)."""

    BASE_URL = "https://api.the-odds-api.com/v4"
    SPORT_KEYS = {
        "NFL": "americanfootball_nfl",
        "NBA": "basketball_nba",
    }
    QUOTA_CACHE_KEY = "odds_api:quota"
    # Alternate key used by tooling/tests (`odds_api:meta:quota`). Both are read and the most
    # recently updated snapshot wins, so the low-quota guard cannot be silently bypassed.
    QUOTA_CACHE_KEY_ALIASES: tuple[str, ...] = ("odds_api:meta:quota",)
    KEY_QUOTA_CACHE_PREFIX = "odds_api:quota:key:"
    LOW_QUOTA_THRESHOLD = 15
    EXHAUSTED_COOLDOWN_SECONDS = 3600.0
    INVALID_COOLDOWN_SECONDS = 1800.0
    RATE_LIMIT_COOLDOWN_SECONDS = 25.0

    def __init__(
        self,
        api_key: str | Sequence[str] | None = None,
        db: Database | None = None,
        *,
        api_keys: str | Sequence[str] | None = None,
        include_sharp_eu_books: bool | None = None,
    ) -> None:
        settings = get_settings()
        if api_key is None and api_keys is None:
            self.api_keys: tuple[str, ...] = settings.the_odds_api_keys
        else:
            self.api_keys = parse_odds_api_keys(api_key, api_keys)
        self.api_key: str = self.api_keys[0] if self.api_keys else ""
        self.include_sharp_eu_books: bool = (
            settings.include_sharp_eu_books
            if include_sharp_eu_books is None
            else bool(include_sharp_eu_books)
        )
        self.db = db or Database()
        self._prop_diag_lock = threading.Lock()
        self._event_prop_diag: dict[str, dict[str, Any]] = {}
        self._last_prop_diag: dict[str, Any] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.api_keys)

    @classmethod
    def _key_quota_cache_key(cls, key: str) -> str:
        return f"{cls.KEY_QUOTA_CACHE_PREFIX}{odds_api_key_fingerprint(key)}"

    def _read_legacy_quota(self) -> dict[str, Any]:
        q: dict[str, Any] = {}
        for key in (self.QUOTA_CACHE_KEY, *self.QUOTA_CACHE_KEY_ALIASES):
            cand = self.db.get_cache(key)
            if not isinstance(cand, dict):
                continue
            if not q or float(cand.get("updated_at") or 0.0) > float(q.get("updated_at") or 0.0):
                q = cand
        return q

    def _read_key_quota(self, key: str) -> dict[str, Any]:
        per_key = self.db.get_cache(self._key_quota_cache_key(key))
        per_key_dict = per_key if isinstance(per_key, dict) else {}
        if len(self.api_keys) == 1:
            legacy = self._read_legacy_quota()
            if legacy:
                if not per_key_dict:
                    return legacy
                if float(legacy.get("updated_at") or 0.0) > float(
                    per_key_dict.get("updated_at") or 0.0
                ):
                    return legacy
        return per_key_dict

    def _classify_key_state(
        self, key: str, idx: int, now: float | None = None
    ) -> dict[str, Any]:
        now_ts = time.time() if now is None else now
        q = self._read_key_quota(key)
        rem = _safe_int_opt(q.get("requests_remaining"))
        used = _safe_int_opt(q.get("requests_used"))
        updated_at = q.get("updated_at")
        raw_status = str(q.get("status") or "").lower()
        try:
            cooldown_until = float(q.get("cooldown_until") or 0.0)
        except (TypeError, ValueError):
            cooldown_until = 0.0
        cooldown_sec = max(0.0, round(cooldown_until - now_ts, 1)) if cooldown_until > now_ts else 0.0
        is_cooling_down = cooldown_sec > 0.0

        key_low_guard = rem is not None and rem <= self.LOW_QUOTA_THRESHOLD
        if is_cooling_down and raw_status in ("exhausted", "invalid", "rate_limited"):
            eff_status = raw_status
        elif rem is not None and rem <= 0:
            eff_status = "exhausted"
        elif key_low_guard:
            eff_status = "low_quota"
        elif rem is not None:
            eff_status = "active"
        else:
            eff_status = "ready"

        eligible_normal = (
            not is_cooling_down
            and not key_low_guard
            and eff_status not in ("exhausted", "invalid", "rate_limited")
        )
        return {
            "index": idx + 1,
            "key": key,
            "key_id": odds_api_key_fingerprint(key),
            "key_masked": mask_odds_api_key(key),
            "requests_remaining": rem,
            "requests_used": used,
            "low_quota_guard": key_low_guard or eff_status in ("exhausted", "invalid"),
            "cooldown_seconds": cooldown_sec,
            "status": eff_status,
            "eligible_normal": eligible_normal,
            "updated_at": updated_at,
        }

    def get_quota_status(self) -> dict[str, Any]:
        if not self.api_keys:
            q = self._read_legacy_quota()
            rem = _safe_int_opt(q.get("requests_remaining"))
            used = _safe_int_opt(q.get("requests_used"))
            low_guard = rem is not None and rem <= self.LOW_QUOTA_THRESHOLD
            return {
                "requests_remaining": rem,
                "requests_used": used,
                "low_quota_guard": low_guard,
                "updated_at": q.get("updated_at"),
                "keys_total": 0,
                "keys_active": 0,
                "keys": [],
            }

        now_ts = time.time()
        key_states = [
            self._classify_key_state(k, idx, now=now_ts)
            for idx, k in enumerate(self.api_keys)
        ]
        known_rem = [st["requests_remaining"] for st in key_states if st["requests_remaining"] is not None]
        known_used = [st["requests_used"] for st in key_states if st["requests_used"] is not None]
        updated_vals = [float(st["updated_at"]) for st in key_states if st["updated_at"] is not None]

        total_rem = sum(known_rem) if known_rem else None
        total_used = sum(known_used) if known_used else None
        keys_active = sum(1 for st in key_states if st["eligible_normal"])
        # Engage pool-level low-quota guard only when NO key is available for normal requests
        # AND every configured key is low/exhausted/invalid (not merely in a brief 429 cooldown).
        has_rate_limited = any(st["status"] == "rate_limited" for st in key_states)
        low_quota_guard = (
            keys_active == 0
            and not has_rate_limited
            and all(st["low_quota_guard"] for st in key_states)
        )
        return {
            "requests_remaining": total_rem,
            "requests_used": total_used,
            "low_quota_guard": low_quota_guard,
            "updated_at": max(updated_vals) if updated_vals else None,
            "keys_total": len(self.api_keys),
            "keys_active": keys_active,
            "keys": [
                {
                    "index": st["index"],
                    "key_id": st["key_id"],
                    "key_masked": st["key_masked"],
                    "requests_remaining": st["requests_remaining"],
                    "requests_used": st["requests_used"],
                    "low_quota_guard": st["low_quota_guard"],
                    "cooldown_seconds": st["cooldown_seconds"],
                    "status": st["status"],
                    "updated_at": st["updated_at"],
                }
                for st in key_states
            ],
        }

    def _record_key_quota(
        self,
        key: str,
        headers: Any,
        *,
        status: str | None = None,
        cooldown_seconds: float = 0.0,
        force_remaining: int | None = None,
        last_error: str | None = None,
    ) -> None:
        rem = _safe_int_opt(_header_get(headers, "x-requests-remaining"))
        used = _safe_int_opt(_header_get(headers, "x-requests-used"))
        if force_remaining is not None:
            rem = force_remaining
        if rem is None and used is None and status is None and cooldown_seconds <= 0.0:
            return

        now_ts = round(time.time(), 1)
        prev = self.db.get_cache(self._key_quota_cache_key(key))
        prev_dict = prev if isinstance(prev, dict) else {}

        eff_rem = rem if rem is not None else _safe_int_opt(prev_dict.get("requests_remaining"))
        eff_used = used if used is not None else _safe_int_opt(prev_dict.get("requests_used"))
        eff_status = status if status is not None else str(prev_dict.get("status") or "ok")
        if status == "ok":
            cooldown_until = 0.0
            eff_err = None
        elif cooldown_seconds > 0.0:
            cooldown_until = round(now_ts + cooldown_seconds, 1)
            eff_err = last_error
        else:
            try:
                cooldown_until = float(prev_dict.get("cooldown_until") or 0.0)
            except (TypeError, ValueError):
                cooldown_until = 0.0
            eff_err = last_error if last_error is not None else prev_dict.get("last_error")

        payload = {
            "key_id": odds_api_key_fingerprint(key),
            "key_masked": mask_odds_api_key(key),
            "requests_remaining": eff_rem,
            "requests_used": eff_used,
            "status": eff_status,
            "cooldown_until": cooldown_until,
            "last_error": eff_err,
            "updated_at": now_ts,
        }
        self.db.set_cache(self._key_quota_cache_key(key), payload, ttl_seconds=86400 * 14)

        # Keep legacy aggregate snapshot updated for backwards compatibility with tooling/tests
        agg = self.get_quota_status()
        self.db.set_cache(
            self.QUOTA_CACHE_KEY,
            {
                "requests_remaining": agg.get("requests_remaining"),
                "requests_used": agg.get("requests_used"),
                "keys_total": agg.get("keys_total"),
                "keys_active": agg.get("keys_active"),
                "updated_at": now_ts,
            },
            ttl_seconds=86400 * 14,
        )

    def _record_quota_headers(self, headers: Any, key: str | None = None) -> None:
        target_key = key or self.api_key
        if target_key:
            self._record_key_quota(target_key, headers)
            return
        rem = _safe_int_opt(_header_get(headers, "x-requests-remaining"))
        used = _safe_int_opt(_header_get(headers, "x-requests-used"))
        if rem is None and used is None:
            return
        self.db.set_cache(
            self.QUOTA_CACHE_KEY,
            {
                "requests_remaining": rem,
                "requests_used": used,
                "updated_at": round(time.time(), 1),
            },
            ttl_seconds=86400 * 14,
        )

    def _select_candidate_keys(self, force_refresh: bool = False) -> list[str]:
        """
        Return configured keys ordered for simultaneous load distribution and failover:
          1. Healthy keys (not low-quota, not cooling down), preferring least in-flight + round-robin.
          2. Low-quota reserve keys (>0 credits) when force_refresh=True, highest remaining first.
          3. Briefly rate-limited keys (soonest cooldown expiry first) if healthy pool is empty/exhausted.
          4. Exhausted/invalid keys as last resort only when force_refresh=True and no other key exists.
        """
        if not self.api_keys:
            return []

        global _RR_COUNTER
        now_ts = time.time()
        n = len(self.api_keys)
        states = [
            self._classify_key_state(k, idx, now=now_ts)
            for idx, k in enumerate(self.api_keys)
        ]

        with _KEY_POOL_LOCK:
            rr_start = _RR_COUNTER % n
            _RR_COUNTER += 1
            in_flight_snap = {
                st["key_id"]: _KEY_IN_FLIGHT.get(st["key_id"], 0)
                for st in states
            }

        tier1_healthy: list[tuple[int, int, str]] = []
        tier2_low_reserve: list[tuple[int, int, int, str]] = []
        tier3_rate_limited: list[tuple[float, int, str]] = []
        tier4_last_resort: list[tuple[int, str]] = []

        for idx, st in enumerate(states):
            fp = st["key_id"]
            in_flight = in_flight_snap.get(fp, 0)
            rot = (idx - rr_start) % n
            status = st["status"]
            rem = st["requests_remaining"]

            if st["eligible_normal"]:
                tier1_healthy.append((in_flight, rot, st["key"]))
            elif status == "low_quota" and (rem is None or rem > 0):
                if force_refresh:
                    tier2_low_reserve.append((-(rem or 0), in_flight, rot, st["key"]))
            elif status == "rate_limited":
                tier3_rate_limited.append((st["cooldown_seconds"], rot, st["key"]))
            elif force_refresh:
                tier4_last_resort.append((rot, st["key"]))

        tier1_healthy.sort(key=lambda t: (t[0], t[1]))
        tier2_low_reserve.sort(key=lambda t: (t[0], t[1], t[2]))
        tier3_rate_limited.sort(key=lambda t: (t[0], t[1]))
        tier4_last_resort.sort(key=lambda t: t[0])

        ordered: list[str] = [k for _, _, k in tier1_healthy]
        ordered.extend(k for _, _, _, k in tier2_low_reserve)
        if tier3_rate_limited and (force_refresh or not ordered):
            ordered.extend(k for _, _, k in tier3_rate_limited)
        if force_refresh and not ordered:
            ordered.extend(k for _, k in tier4_last_resort)
        return ordered

    @staticmethod
    def _acquire_key_pace(key: str, pace_seconds: float) -> None:
        """Apply per-key request pacing so distinct keys can execute in parallel without blocking each other."""
        if pace_seconds <= 0.0:
            return
        fp = odds_api_key_fingerprint(key)
        with _KEY_POOL_LOCK:
            now_ts = time.time()
            last_ts = _KEY_LAST_REQ_TS.get(fp, 0.0)
            next_allowed = last_ts + pace_seconds
            if next_allowed > now_ts:
                wait = next_allowed - now_ts
                _KEY_LAST_REQ_TS[fp] = next_allowed
            else:
                wait = 0.0
                _KEY_LAST_REQ_TS[fp] = now_ts
        if wait > 0.0:
            time.sleep(wait)

    @staticmethod
    def _is_quota_exhausted_response(status_code: int, resp: Any, headers: Any) -> bool:
        rem = _safe_int_opt(_header_get(headers, "x-requests-remaining"))
        if rem is not None and rem <= 0:
            return True
        if status_code == 402:
            return True
        body_text = ""
        try:
            raw_text = getattr(resp, "text", None)
            if isinstance(raw_text, str):
                body_text = raw_text.lower()
        except Exception:
            body_text = ""
        if not body_text:
            try:
                body_text = str(resp.json()).lower()
            except Exception:
                body_text = ""
        return any(
            tok in body_text
            for tok in (
                "out_of_usage_credits",
                "usage_quota",
                "usage quota",
                "out of credits",
                "quota exceeded",
                "no remaining",
            )
        )

    def _request_json_with_failover(
        self,
        url: str,
        base_params: dict[str, Any],
        *,
        expected_type: type,
        force_refresh: bool = False,
        pace_seconds: float = 0.0,
    ) -> tuple[Any | None, int | None, str | None, str | None]:
        """
        Execute an Odds API GET across the configured key pool with per-key pacing,
        concurrent key spreading, and automatic failover on 401/402/403/429 responses.
        """
        candidates = self._select_candidate_keys(force_refresh=force_refresh)
        if not candidates:
            return None, None, "quota_guard", None

        last_status: int | None = None
        last_err: str | None = None

        for pos, key in enumerate(candidates):
            fp = odds_api_key_fingerprint(key)
            is_last_key = pos == len(candidates) - 1
            max_attempts = 2 if is_last_key else 1

            with _KEY_POOL_LOCK:
                _KEY_IN_FLIGHT[fp] = _KEY_IN_FLIGHT.get(fp, 0) + 1
            try:
                should_stop_pool = False
                for attempt in range(max_attempts):
                    try:
                        self._acquire_key_pace(key, pace_seconds)
                        params = {**base_params, "apiKey": key}
                        resp = http_get(url, params=params, timeout=10.0, raise_for_status=False)
                        status_code = getattr(resp, "status_code", None)
                        last_status = status_code
                        headers = getattr(resp, "headers", None) or {}

                        if status_code == 429:
                            self._record_key_quota(
                                key,
                                headers,
                                status="rate_limited",
                                cooldown_seconds=self.RATE_LIMIT_COOLDOWN_SECONDS,
                                last_error="HTTP 429 Rate Limited",
                            )
                            last_err = "HTTP 429 Rate Limited"
                            if is_last_key and attempt == 0:
                                time.sleep(0.9)
                                continue
                            break

                        if status_code in (401, 402, 403):
                            exhausted = self._is_quota_exhausted_response(status_code, resp, headers)
                            if exhausted:
                                self._record_key_quota(
                                    key,
                                    headers,
                                    status="exhausted",
                                    cooldown_seconds=self.EXHAUSTED_COOLDOWN_SECONDS,
                                    force_remaining=0,
                                    last_error=f"HTTP {status_code} Quota Exhausted",
                                )
                                last_err = f"HTTP {status_code} Quota Exhausted"
                            else:
                                self._record_key_quota(
                                    key,
                                    headers,
                                    status="invalid",
                                    cooldown_seconds=self.INVALID_COOLDOWN_SECONDS,
                                    last_error=f"HTTP {status_code} Invalid Key",
                                )
                                last_err = f"HTTP {status_code} Invalid Key"
                            break

                        self._record_key_quota(key, headers, status="ok")
                        resp.raise_for_status()
                        payload = resp.json()
                        if not isinstance(payload, expected_type):
                            raise ValueError("Unexpected Odds API payload shape")
                        return payload, status_code or 200, None, mask_odds_api_key(key)
                    except Exception as exc:
                        # httpx error strings embed the full request URL, including the apiKey param
                        last_err = _redact_api_key(str(exc))
                        if last_status == 429 and is_last_key and attempt == 0:
                            time.sleep(0.9)
                            continue
                        if last_status in (401, 402, 403, 429):
                            break
                        should_stop_pool = True
                        break
                if should_stop_pool:
                    break
            finally:
                with _KEY_POOL_LOCK:
                    remaining_in_flight = _KEY_IN_FLIGHT.get(fp, 1) - 1
                    if remaining_in_flight <= 0:
                        _KEY_IN_FLIGHT.pop(fp, None)
                    else:
                        _KEY_IN_FLIGHT[fp] = remaining_in_flight

        return None, last_status, last_err, None

    def fetch_game_odds(
        self,
        sport: str,
        force_refresh: bool = False,
        live_mode: bool = False,
        include_sharp_eu: bool | None = None,
    ) -> list[dict[str, Any]]:
        """
        Fetch multi-book h2h, spreads, and totals if one or more Odds API keys are configured.
        Uses `regions=us` by default (3 credits) or `regions=us,eu` when `include_sharp_eu_books`
        is enabled (includes Pinnacle, Betfair Exchange, Matchbook) with dynamic TTL (90s in-play
        vs 600s pre-game) and automatic odds-history archiving for CLV tracking.
        """
        if not self.enabled:
            return []

        sport_u = sport.upper()
        sport_key = self.SPORT_KEYS.get(sport_u)
        if not sport_key:
            return []

        cache_key = f"odds_api:{sport_u}:game_odds"
        max_fresh_age = 90.0 if live_mode else 600.0

        if not force_refresh:
            cached, age = self.db.get_cache_with_age(cache_key)
            if cached is not None and (age is None or age <= max_fresh_age):
                return cached

        quota = self.get_quota_status()
        if quota["low_quota_guard"] and not force_refresh:
            stale, _ = self.db.get_cache_with_age(cache_key, allow_stale=True)
            return stale or []

        use_eu = (
            self.include_sharp_eu_books
            if include_sharp_eu is None
            else bool(include_sharp_eu)
        )
        url = f"{self.BASE_URL}/sports/{sport_key}/odds"
        base_params = {
            "regions": "us,eu" if use_eu else "us",
            "markets": "h2h,spreads,totals",
            "oddsFormat": "american",
        }
        payload, _status, _err, _key_masked = self._request_json_with_failover(
            url,
            base_params,
            expected_type=list,
            force_refresh=force_refresh,
            pace_seconds=0.0,
        )
        if isinstance(payload, list):
            ttl = 90 if live_mode else 600
            self.db.set_cache(cache_key, payload, ttl_seconds=ttl)
            if hasattr(self.db, "record_odds_snapshot"):
                try:
                    self.db.record_odds_snapshot(sport_u, payload)
                except Exception:
                    pass
            return payload

        stale, _ = self.db.get_cache_with_age(cache_key, allow_stale=True)
        return stale or []

    def _set_prop_diag(self, odds_event_id: str, diag: dict[str, Any]) -> None:
        with self._prop_diag_lock:
            self._event_prop_diag[str(odds_event_id)] = diag
            self._last_prop_diag = diag

    def get_event_prop_diag(self, odds_event_id: str) -> dict[str, Any] | None:
        with self._prop_diag_lock:
            return self._event_prop_diag.get(str(odds_event_id))

    def fetch_event_player_props(
        self,
        sport: str,
        odds_event_id: str,
        force_refresh: bool = False,
        live_mode: bool = False,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """
        Opt-in fetch of live DraftKings / US sportsbook player prop lines & implied contract prices
        for a specific event ID. Automatically rotates & fails over across configured API keys.
        """
        if not self.enabled or not odds_event_id:
            return {}

        sport_u = sport.upper()
        sport_key = self.SPORT_KEYS.get(sport_u)
        if not sport_key:
            return {}

        cache_key = f"odds_api:v4:{sport_u}:props:{odds_event_id}"
        if not force_refresh:
            cached = self.db.get_cache(cache_key)
            if cached is not None:
                out_cached: dict[tuple[str, str], dict[str, Any]] = {}
                for k, v in cached.items():
                    if "::" not in k:
                        continue
                    p_low, col = k.split("::", 1)
                    out_cached[(p_low, col)] = v
                    norm_p = normalize_player_name(p_low)
                    if norm_p:
                        out_cached.setdefault((norm_p, col), v)
                return out_cached

        quota = self.get_quota_status()
        rem = quota.get("requests_remaining")
        if quota["low_quota_guard"] and not force_refresh:
            self._set_prop_diag(
                odds_event_id,
                {
                    "status": "quota_guard",
                    "requests_remaining": rem,
                    "http_status": None,
                    "error": f"Low Odds API quota ({rem} cr remaining <= {self.LOW_QUOTA_THRESHOLD} across {quota.get('keys_total', 1)} key(s))",
                },
            )
            return {}

        prop_map = PROP_MARKET_MAP_NBA if sport_u == "NBA" else PROP_MARKET_MAP_NFL
        url = f"{self.BASE_URL}/sports/{sport_key}/events/{odds_event_id}/odds"
        prop_books = (
            "pinnacle,betonlineag,draftkings,fanduel,betmgm"
            if self.include_sharp_eu_books
            else "draftkings,fanduel,betmgm,betonlineag"
        )
        base_params = {
            "regions": "us,eu" if self.include_sharp_eu_books else "us",
            "markets": ",".join(prop_map.keys()),
            "bookmakers": prop_books,
            "oddsFormat": "american",
        }

        payload, last_status, last_err, used_key_masked = self._request_json_with_failover(
            url,
            base_params,
            expected_type=dict,
            force_refresh=force_refresh,
            pace_seconds=0.22,
        )

        if not isinstance(payload, dict):
            if last_err == "quota_guard":
                self._set_prop_diag(
                    odds_event_id,
                    {
                        "status": "quota_guard",
                        "requests_remaining": self.get_quota_status().get("requests_remaining"),
                        "http_status": None,
                        "error": f"Low Odds API quota ({rem} cr remaining <= {self.LOW_QUOTA_THRESHOLD})",
                    },
                )
            else:
                self._set_prop_diag(
                    odds_event_id,
                    {
                        "status": "http_error",
                        "http_status": last_status,
                        "error": last_err or f"HTTP {last_status}",
                    },
                )
            return {}

        raw_books = [
            str(b.get("key", "")).lower() for b in (payload.get("bookmakers") or [])
        ]
        parsed = self.extract_player_prop_lines(sport_u, payload)
        self._set_prop_diag(
            odds_event_id,
            {
                "status": "ok",
                "http_status": last_status or 200,
                "key_masked": used_key_masked,
                "bookmakers_seen": sorted(set(raw_books)),
                "props_extracted": len(parsed),
                "error": None,
            },
        )
        serializable = {f"{p_low}::{col}": val for (p_low, col), val in parsed.items()}
        ttl = (120 if live_mode else 900) if serializable else 120
        self.db.set_cache(cache_key, serializable, ttl_seconds=ttl)
        return parsed

    def fetch_events_player_props(
        self,
        sport: str,
        event_specs: Sequence[tuple[str, bool]],
        force_refresh: bool = False,
    ) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
        """
        Fetch player props for multiple events, running concurrently across distinct Odds API keys
        when more than one key is configured.
        """
        if not self.enabled or not event_specs:
            return {}

        deduped: list[tuple[str, bool]] = []
        seen_ids: set[str] = set()
        for eid_raw, is_live in event_specs:
            eid = str(eid_raw or "").strip()
            if not eid or eid in seen_ids:
                continue
            seen_ids.add(eid)
            deduped.append((eid, bool(is_live)))

        if not deduped:
            return {}

        # Single key or single event: keep sequential to avoid bursting one key's rate limit
        if len(self.api_keys) <= 1 or len(deduped) <= 1:
            return {
                eid: self.fetch_event_player_props(
                    sport, eid, force_refresh=force_refresh, live_mode=is_live
                )
                for eid, is_live in deduped
            }

        max_workers = min(len(self.api_keys), len(deduped), 8)
        results: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

        def _fetch_one(spec: tuple[str, bool]) -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
            eid, is_live = spec
            return eid, self.fetch_event_player_props(
                sport, eid, force_refresh=force_refresh, live_mode=is_live
            )

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for eid, props in pool.map(_fetch_one, deduped):
                results[eid] = props
        return results

    @staticmethod
    def extract_player_prop_lines(
        sport: str, event_payload: dict[str, Any]
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Extract DraftKings, FanDuel, and consensus player prop lines, American odds, & de-vigged probabilities."""
        prop_map = (
            PROP_MARKET_MAP_NBA if sport.upper() == "NBA" else PROP_MARKET_MAP_NFL
        )
        # Sort bookmakers so DraftKings is processed last (anchoring default line)
        books = list(event_payload.get("bookmakers") or [])
        books.sort(key=lambda b: 1 if str(b.get("key", "")).lower() == "draftkings" else 0)

        accum: dict[tuple[str, str], list[tuple[str, float, float, int, int]]] = {}
        for book in books:
            bkey = str(book.get("key", "")).lower()
            for mkt in book.get("markets") or []:
                col = prop_map.get(str(mkt.get("key", "")))
                if not col:
                    continue
                # Group strictly by (player, exact point) so multi-line / alt-line props never cross-pair
                by_player_pt: dict[tuple[str, float], dict[str, Any]] = {}
                for out in mkt.get("outcomes") or []:
                    pname = str(out.get("description") or "").strip().lower()
                    side_nm = str(out.get("name") or "").strip().lower()
                    if not pname or side_nm not in ("over", "under"):
                        continue
                    pt_raw = _safe_point(out.get("point"))
                    if pt_raw is None or _safe_american(out.get("price")) is None:
                        continue
                    pt_val = round(pt_raw, 2)
                    by_player_pt.setdefault((pname, pt_val), {})[side_nm] = out

                # Pick the main line per player on this book (closest to 50/50 de-vigged probability)
                best_for_player: dict[str, tuple[float, float, float, int, int]] = {}
                for (pname, pt_val), pair in by_player_pt.items():
                    if "over" not in pair or "under" not in pair:
                        continue
                    o_px = float(_safe_american(pair["over"].get("price")))  # validated above
                    u_px = float(_safe_american(pair["under"].get("price")))
                    po, _ = devig_american_pair(o_px, u_px)
                    imbalance = abs(po - 0.50)
                    prev = best_for_player.get(pname)
                    if prev is None or imbalance < prev[0]:
                        best_for_player[pname] = (
                            imbalance,
                            pt_val,
                            po,
                            int(round(o_px)),
                            int(round(u_px)),
                        )

                for pname, (_, ln, po, o_int, u_int) in best_for_player.items():
                    accum.setdefault((pname, col), []).append(
                        (bkey, ln, po, o_int, u_int)
                    )

        out_props: dict[tuple[str, str], dict[str, Any]] = {}
        for key, entries in accum.items():
            dk_entry = next((e for e in entries if e[0] == "draftkings"), None)
            fd_entry = next((e for e in entries if e[0] == "fanduel"), None)
            anchor_entry = dk_entry or fd_entry or entries[-1]
            target_line = anchor_entry[1]
            same_line_probs = [p for _, ln, p, _, _ in entries if abs(ln - target_line) < 0.01]
            mkt_over_p = sum(same_line_probs) / len(same_line_probs)

            book_lines: dict[str, dict[str, Any]] = {}
            for bkey, ln, po, o_px, u_px in entries:
                book_lines[bkey] = {
                    "line": ln,
                    "over_odds": o_px,
                    "under_odds": u_px,
                    "over_prob": round(po, 4),
                }

            src_lbl = (
                "DraftKings"
                if anchor_entry[0] == "draftkings"
                else ("FanDuel" if anchor_entry[0] == "fanduel" else anchor_entry[0].title())
            )

            val_obj: dict[str, Any] = {
                "line": target_line,
                "over_prob": round(mkt_over_p, 4),
                "dk_over_prob": round(anchor_entry[2], 4),
                "source": src_lbl,
                "books": book_lines,
            }
            if dk_entry is not None:
                val_obj["dk_line"] = dk_entry[1]
                val_obj["dk_over_odds"] = dk_entry[3]
                val_obj["dk_under_odds"] = dk_entry[4]
            if fd_entry is not None:
                val_obj["fd_line"] = fd_entry[1]
                val_obj["fd_over_odds"] = fd_entry[3]
                val_obj["fd_under_odds"] = fd_entry[4]
                val_obj["fd_over_prob"] = round(fd_entry[2], 4)

            out_props[key] = val_obj
            norm_p = normalize_player_name(key[0])
            if norm_p:
                out_props.setdefault((norm_p, key[1]), val_obj)
        return out_props

    @staticmethod
    def find_matching_event(
        odds_events: list[dict[str, Any]],
        home_team: str,
        away_team: str,
        start_time: str | None = None,
    ) -> dict[str, Any] | None:
        team_matches = [
            ev
            for ev in odds_events
            if _teams_match(home_team, str(ev.get("home_team", "")))
            and _teams_match(away_team, str(ev.get("away_team", "")))
        ]
        if not team_matches:
            return None

        target_dt = _parse_utc_dt(start_time)
        if target_dt is None:
            return team_matches[0]

        max_diff_sec = 18.0 * 3600.0
        best_timed: tuple[float, dict[str, Any]] | None = None
        untimed_fallback: dict[str, Any] | None = None
        for ev in team_matches:
            ev_dt = _parse_utc_dt(ev.get("commence_time"))
            if ev_dt is None:
                if untimed_fallback is None:
                    untimed_fallback = ev
                continue
            diff = abs((ev_dt - target_dt).total_seconds())
            if diff <= max_diff_sec and (best_timed is None or diff < best_timed[0]):
                best_timed = (diff, ev)

        if best_timed is not None:
            return best_timed[1]
        return untimed_fallback

    @classmethod
    def extract_consensus(
        cls,
        odds_events: list[dict[str, Any]],
        home_team: str,
        away_team: str,
        start_time: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Compute sharpness-weighted de-vigged h2h, spread, and total consensus AND extract
        exact DraftKings & FanDuel lines/prices, true sharp-only consensus (SHARP_BOOK_KEYS),
        conservative Shin/Power bounds on lopsided markets, book dispersion, and freshness.
        """
        matched = cls.find_matching_event(
            odds_events, home_team, away_team, start_time=start_time
        )
        if matched is None:
            return None

        h2h_num, h2h_den = 0.0, 0.0
        h2h_cons_h_num, h2h_cons_a_num, h2h_spread_num = 0.0, 0.0, 0.0
        h2h_probs_list: list[float] = []

        # Strict true-sharp pool (SHARP_BOOK_KEYS) vs fallback non-DK/FD pool
        true_sharp_h2h_num, true_sharp_h2h_den = 0.0, 0.0
        true_sharp_h2h_cons_h_num, true_sharp_h2h_cons_a_num = 0.0, 0.0
        true_sharp_h2h_spread_num = 0.0
        non_dkfd_h2h_num, non_dkfd_h2h_den = 0.0, 0.0
        non_dkfd_h2h_cons_h_num, non_dkfd_h2h_cons_a_num = 0.0, 0.0

        spread_lines: list[tuple[str, float, float, float]] = []  # (bkey, weight, home_line, home_prob)
        true_sharp_spread_lines: list[tuple[str, float, float, float]] = []
        non_dkfd_spread_lines: list[tuple[str, float, float, float]] = []

        total_lines: list[tuple[str, float, float, float]] = []   # (bkey, weight, total_pts, over_prob)
        true_sharp_total_lines: list[tuple[str, float, float, float]] = []
        non_dkfd_total_lines: list[tuple[str, float, float, float]] = []

        dk_data: dict[str, Any] = {}
        fd_data: dict[str, Any] = {}
        freshest_age: float | None = None
        books_seen = 0
        non_dkfd_books_seen = 0
        true_sharp_books_seen: list[str] = []

        for book in (matched.get("bookmakers") or []):
            bkey = str(book.get("key", "")).lower()
            w = BOOK_SHARPNESS_WEIGHTS.get(bkey, 1.0)
            books_seen += 1
            is_non_dk_fd = bkey not in ("draftkings", "fanduel")
            is_true_sharp = bkey in SHARP_BOOK_KEYS
            if is_non_dk_fd:
                non_dkfd_books_seen += 1
            if is_true_sharp and bkey not in true_sharp_books_seen:
                true_sharp_books_seen.append(bkey)

            b_age = _iso_age_seconds(book.get("last_update"))
            if b_age is not None:
                freshest_age = b_age if freshest_age is None else min(freshest_age, b_age)

            for mkt in (book.get("markets") or []):
                mkey = mkt.get("key")
                outcomes = mkt.get("outcomes") or []
                if len(outcomes) != 2:
                    continue
                m_age = _iso_age_seconds(mkt.get("last_update"))
                if m_age is not None:
                    freshest_age = m_age if freshest_age is None else min(freshest_age, m_age)

                if mkey == "h2h":
                    home_out = next(
                        (o for o in outcomes if _teams_match(str(o.get("name", "")), matched["home_team"])),
                        None,
                    )
                    away_out = next((o for o in outcomes if o is not home_out), None)
                    h_px_opt = _safe_american(home_out.get("price")) if home_out else None
                    a_px_opt = _safe_american(away_out.get("price")) if away_out else None
                    if h_px_opt is not None and a_px_opt is not None:
                        h_px, a_px = h_px_opt, a_px_opt
                        qa = american_to_implied_prob(h_px)
                        qb = american_to_implied_prob(a_px)
                        diag = devig_pair_diagnostics(qa, qb)
                        ph = float(diag["shin_a"])
                        cons_h = float(diag["conservative_a"])
                        cons_a = float(diag["conservative_b"])
                        m_spread = float(diag["method_spread"])

                        h2h_num += w * ph
                        h2h_den += w
                        h2h_cons_h_num += w * cons_h
                        h2h_cons_a_num += w * cons_a
                        h2h_spread_num += w * m_spread
                        h2h_probs_list.append(ph)

                        if is_true_sharp:
                            true_sharp_h2h_num += w * ph
                            true_sharp_h2h_den += w
                            true_sharp_h2h_cons_h_num += w * cons_h
                            true_sharp_h2h_cons_a_num += w * cons_a
                            true_sharp_h2h_spread_num += w * m_spread
                        if is_non_dk_fd:
                            non_dkfd_h2h_num += w * ph
                            non_dkfd_h2h_den += w
                            non_dkfd_h2h_cons_h_num += w * cons_h
                            non_dkfd_h2h_cons_a_num += w * cons_a

                        if bkey == "draftkings":
                            dk_data["dk_home_ml"] = int(round(h_px))
                            dk_data["dk_away_ml"] = int(round(a_px))
                            dk_data["dk_home_win_prob"] = round(ph, 4)
                            dk_data["dk_age_seconds"] = m_age if m_age is not None else b_age
                        elif bkey == "fanduel":
                            fd_data["fd_home_ml"] = int(round(h_px))
                            fd_data["fd_away_ml"] = int(round(a_px))
                            fd_data["fd_home_win_prob"] = round(ph, 4)
                            fd_data["fd_age_seconds"] = m_age if m_age is not None else b_age

                elif mkey == "spreads":
                    home_out = next(
                        (o for o in outcomes if _teams_match(str(o.get("name", "")), matched["home_team"])),
                        None,
                    )
                    away_out = next((o for o in outcomes if o is not home_out), None)
                    h_pt_opt = _safe_point(home_out.get("point")) if home_out else None
                    h_px_opt = _safe_american(home_out.get("price")) if home_out else None
                    a_px_opt = _safe_american(away_out.get("price")) if away_out else None
                    if h_pt_opt is not None and h_px_opt is not None and a_px_opt is not None:
                        h_pt, h_px, a_px = h_pt_opt, h_px_opt, a_px_opt
                        ph, _ = devig_american_pair(h_px, a_px)
                        spread_lines.append((bkey, w, h_pt, ph))
                        if is_true_sharp:
                            true_sharp_spread_lines.append((bkey, w, h_pt, ph))
                        if is_non_dk_fd:
                            non_dkfd_spread_lines.append((bkey, w, h_pt, ph))
                        if bkey == "draftkings":
                            dk_data["dk_home_spread"] = h_pt
                            dk_data["dk_home_spread_odds"] = int(round(h_px))
                            dk_data["dk_away_spread_odds"] = int(round(a_px))
                            dk_data["dk_home_cover_prob"] = round(ph, 4)
                            dk_data["dk_age_seconds"] = m_age if m_age is not None else b_age
                        elif bkey == "fanduel":
                            fd_data["fd_home_spread"] = h_pt
                            fd_data["fd_home_spread_odds"] = int(round(h_px))
                            fd_data["fd_away_spread_odds"] = int(round(a_px))
                            fd_data["fd_home_cover_prob"] = round(ph, 4)
                            fd_data["fd_age_seconds"] = m_age if m_age is not None else b_age

                elif mkey == "totals":
                    over_out = next(
                        (o for o in outcomes if str(o.get("name", "")).lower() == "over"),
                        None,
                    )
                    under_out = next(
                        (o for o in outcomes if str(o.get("name", "")).lower() == "under"),
                        None,
                    )
                    t_pt_opt = _safe_point(over_out.get("point")) if over_out else None
                    o_px_opt = _safe_american(over_out.get("price")) if over_out else None
                    u_px_opt = _safe_american(under_out.get("price")) if under_out else None
                    if t_pt_opt is not None and o_px_opt is not None and u_px_opt is not None:
                        t_pt, o_px, u_px = t_pt_opt, o_px_opt, u_px_opt
                        po, _ = devig_american_pair(o_px, u_px)
                        total_lines.append((bkey, w, t_pt, po))
                        if is_true_sharp:
                            true_sharp_total_lines.append((bkey, w, t_pt, po))
                        if is_non_dk_fd:
                            non_dkfd_total_lines.append((bkey, w, t_pt, po))
                        if bkey == "draftkings":
                            dk_data["dk_total_line"] = t_pt
                            dk_data["dk_over_odds"] = int(round(o_px))
                            dk_data["dk_under_odds"] = int(round(u_px))
                            dk_data["dk_over_prob"] = round(po, 4)
                            dk_data["dk_age_seconds"] = m_age if m_age is not None else b_age
                        elif bkey == "fanduel":
                            fd_data["fd_total_line"] = t_pt
                            fd_data["fd_over_odds"] = int(round(o_px))
                            fd_data["fd_under_odds"] = int(round(u_px))
                            fd_data["fd_over_prob"] = round(po, 4)
                            fd_data["fd_age_seconds"] = m_age if m_age is not None else b_age

        true_sharp_books_sorted = sorted(true_sharp_books_seen)
        has_true_sharp = len(true_sharp_books_sorted) > 0
        sharp_ref_tier = (
            "SHARP"
            if has_true_sharp
            else ("RETAIL_EX_DKFD" if non_dkfd_books_seen > 0 else "DK_FD_ONLY")
        )
        effective_sharp_count = len(true_sharp_books_sorted) if has_true_sharp else non_dkfd_books_seen

        if dk_data and fd_data:
            src_label = (
                f"DK + FD + {len(true_sharp_books_sorted)} Sharp"
                if has_true_sharp
                else f"DK + FD + {books_seen}-Book Consensus"
            )
        elif dk_data:
            src_label = (
                f"DraftKings + {len(true_sharp_books_sorted)} Sharp"
                if has_true_sharp
                else f"DraftKings + {books_seen}-Book Consensus"
            )
        elif fd_data:
            src_label = (
                f"FanDuel + {len(true_sharp_books_sorted)} Sharp"
                if has_true_sharp
                else f"FanDuel + {books_seen}-Book Consensus"
            )
        else:
            src_label = (
                f"{len(true_sharp_books_sorted)}-Book Sharp Consensus"
                if has_true_sharp
                else f"{books_seen}-Book Consensus"
            )

        result: dict[str, Any] = {
            "odds_event_id": str(matched.get("id", "")),
            "books_count": books_seen,
            "sharp_books_count": effective_sharp_count,
            "true_sharp_books_count": len(true_sharp_books_sorted),
            "sharp_books_list": true_sharp_books_sorted,
            "sharp_reference_tier": sharp_ref_tier,
            "has_draftkings": bool(dk_data),
            "has_fanduel": bool(fd_data),
            "odds_age_seconds": dk_data.get("dk_age_seconds", fd_data.get("fd_age_seconds", freshest_age)),
            "line_source": src_label,
            "books_detail": {
                "draftkings": dict(dk_data),
                "fanduel": dict(fd_data),
            },
        }
        result.update(dk_data)
        result.update(fd_data)

        if h2h_den > 0:
            sharp_ml_p = round(h2h_num / h2h_den, 4)
            result["home_win_prob"] = sharp_ml_p
            result["sharp_home_win_prob"] = sharp_ml_p
            result["home_win_prob_conservative"] = round(h2h_cons_h_num / h2h_den, 4)
            result["away_win_prob_conservative"] = round(h2h_cons_a_num / h2h_den, 4)
            result["h2h_devig_spread"] = round(h2h_spread_num / h2h_den, 5)
            if len(h2h_probs_list) >= 2:
                mean_p = sum(h2h_probs_list) / len(h2h_probs_list)
                var_p = sum((p - mean_p) ** 2 for p in h2h_probs_list) / len(h2h_probs_list)
                result["h2h_prob_dispersion"] = round(math.sqrt(var_p), 5)
            else:
                result["h2h_prob_dispersion"] = 0.0

        # Prefer strict SHARP_BOOK_KEYS consensus for sharp_only_home_win_prob;
        # fall back to non-DK/FD books only if zero true sharp books are present.
        if true_sharp_h2h_den > 0:
            result["sharp_only_home_win_prob"] = round(true_sharp_h2h_num / true_sharp_h2h_den, 4)
            result["sharp_only_home_win_prob_conservative"] = round(
                true_sharp_h2h_cons_h_num / true_sharp_h2h_den, 4
            )
            result["sharp_only_away_win_prob_conservative"] = round(
                true_sharp_h2h_cons_a_num / true_sharp_h2h_den, 4
            )
            result["sharp_only_devig_spread"] = round(
                true_sharp_h2h_spread_num / true_sharp_h2h_den, 5
            )
        elif non_dkfd_h2h_den > 0:
            result["sharp_only_home_win_prob"] = round(non_dkfd_h2h_num / non_dkfd_h2h_den, 4)
            result["sharp_only_home_win_prob_conservative"] = round(
                non_dkfd_h2h_cons_h_num / non_dkfd_h2h_den, 4
            )
            result["sharp_only_away_win_prob_conservative"] = round(
                non_dkfd_h2h_cons_a_num / non_dkfd_h2h_den, 4
            )

        if spread_lines:
            modal_line = max(
                {ln for _, _, ln, _ in spread_lines},
                key=lambda x: sum(w for _, w, ln, _ in spread_lines if abs(ln - x) < 0.01),
            )
            result["sharp_home_spread"] = modal_line
            all_pts = [ln for _, _, ln, _ in spread_lines]
            result["spread_dispersion"] = round(max(all_pts) - min(all_pts), 2)

            sharp_sp_pool = true_sharp_spread_lines if true_sharp_spread_lines else non_dkfd_spread_lines
            if sharp_sp_pool:
                sharp_modal_sp = max(
                    {ln for _, _, ln, _ in sharp_sp_pool},
                    key=lambda x: sum(w for _, w, ln, _ in sharp_sp_pool if abs(ln - x) < 0.01),
                )
                result["sharp_only_home_spread"] = sharp_modal_sp
                same_sharp_sp = [
                    (w, p) for _, w, ln, p in sharp_sp_pool if abs(ln - sharp_modal_sp) < 0.01
                ]
                if same_sharp_sp:
                    result["sharp_only_home_cover_prob"] = round(
                        sum(w * p for w, p in same_sharp_sp) / sum(w for w, _ in same_sharp_sp), 4
                    )

            # Evaluate the actual DraftKings spread line when available so DKeX picks match what's tradable on DK!
            target_sp = dk_data.get("dk_home_spread", modal_line)
            result["home_spread"] = target_sp
            same_sp = [(w, p) for _, w, ln, p in spread_lines if abs(ln - target_sp) < 0.01]
            if same_sp:
                result["home_cover_prob"] = round(
                    sum(w * p for w, p in same_sp) / sum(w for w, _ in same_sp), 4
                )
            else:
                result["home_cover_prob"] = dk_data.get("dk_home_cover_prob", 0.50)

        if total_lines:
            modal_tot = max(
                {ln for _, _, ln, _ in total_lines},
                key=lambda x: sum(w for _, w, ln, _ in total_lines if abs(ln - x) < 0.01),
            )
            result["sharp_total_line"] = modal_tot
            all_tots = [ln for _, _, ln, _ in total_lines]
            result["total_dispersion"] = round(max(all_tots) - min(all_tots), 2)

            sharp_tot_pool = true_sharp_total_lines if true_sharp_total_lines else non_dkfd_total_lines
            if sharp_tot_pool:
                sharp_modal_tot = max(
                    {ln for _, _, ln, _ in sharp_tot_pool},
                    key=lambda x: sum(w for _, w, ln, _ in sharp_tot_pool if abs(ln - x) < 0.01),
                )
                result["sharp_only_total_line"] = sharp_modal_tot
                same_sharp_tot = [
                    (w, p) for _, w, ln, p in sharp_tot_pool if abs(ln - sharp_modal_tot) < 0.01
                ]
                if same_sharp_tot:
                    result["sharp_only_over_prob"] = round(
                        sum(w * p for w, p in same_sharp_tot) / sum(w for w, _ in same_sharp_tot), 4
                    )

            target_tot = dk_data.get("dk_total_line", modal_tot)
            result["total_line"] = target_tot
            same_tot = [(w, p) for _, w, ln, p in total_lines if abs(ln - target_tot) < 0.01]
            if same_tot:
                result["over_prob"] = round(
                    sum(w * p for w, p in same_tot) / sum(w for w, _ in same_tot), 4
                )
            else:
                result["over_prob"] = dk_data.get("dk_over_prob", 0.50)

        return result if (h2h_den > 0 or spread_lines or total_lines) else None
