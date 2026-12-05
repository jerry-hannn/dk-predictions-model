"""Tests for simultaneous multi-key Odds API support, per-key quota pooling, failover, and Web API config."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from fastapi.testclient import TestClient

from src.config import Settings, format_odds_api_keys, parse_odds_api_keys
from src.data import odds_client as odds_mod
from src.data.odds_client import OddsClient, _reset_key_pool_state, odds_api_key_fingerprint
from src.storage.db import Database
from src.web.app import app


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: Any,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")


def _sample_prop_payload(player: str = "Jayson Tatum", line: float = 27.5) -> dict[str, Any]:
    return {
        "id": "ev_1",
        "bookmakers": [
            {
                "key": "draftkings",
                "markets": [
                    {
                        "key": "player_points",
                        "outcomes": [
                            {"description": player, "name": "Over", "point": line, "price": -110},
                            {"description": player, "name": "Under", "point": line, "price": -110},
                        ],
                    }
                ],
            },
            {
                "key": "fanduel",
                "markets": [
                    {
                        "key": "player_points",
                        "outcomes": [
                            {"description": player, "name": "Over", "point": line, "price": -108},
                            {"description": player, "name": "Under", "point": line, "price": -112},
                        ],
                    }
                ],
            },
        ],
    }


def test_parse_and_load_multiple_odds_api_keys(tmp_path: Path, monkeypatch) -> None:
    assert parse_odds_api_keys("key_a, key_b;\nkey_c  key_a") == ("key_a", "key_b", "key_c")
    assert format_odds_api_keys(["k1", "k2", "k1"]) == "k1,k2"

    db_file = tmp_path / "cfg.sqlite3"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("THE_ODDS_API_KEY", "alpha_1111, beta_2222")
    monkeypatch.setenv("THE_ODDS_API_KEYS", "beta_2222\ngamma_3333")

    s = Settings.from_env()
    assert s.the_odds_api_keys == ("alpha_1111", "beta_2222", "gamma_3333")
    assert s.the_odds_api_key == "alpha_1111"


def test_concurrent_multi_key_prop_fetches_run_simultaneously(tmp_path: Path, monkeypatch) -> None:
    _reset_key_pool_state()
    db = Database(tmp_path / "concurrent.sqlite3")
    keys = ["key_one_1111", "key_two_2222", "key_three_3333"]
    client = OddsClient(api_keys=keys, db=db)

    barrier = threading.Barrier(3, timeout=3.0)
    used_keys: list[str] = []
    lock = threading.Lock()
    rem_by_key = {
        "key_one_1111": 490,
        "key_two_2222": 480,
        "key_three_3333": 470,
    }

    def fake_http_get(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> _FakeResponse:
        assert params is not None
        k = str(params["apiKey"])
        with lock:
            used_keys.append(k)
        # All 3 worker threads must reach this barrier simultaneously, proving concurrent multi-key execution.
        barrier.wait()
        return _FakeResponse(
            200,
            _sample_prop_payload(player="Jayson Tatum", line=27.5),
            headers={
                "x-requests-remaining": str(rem_by_key[k]),
                "x-requests-used": "10",
            },
        )

    monkeypatch.setattr(odds_mod, "http_get", fake_http_get)

    results = client.fetch_events_player_props(
        "NBA",
        [("ev_1", False), ("ev_2", False), ("ev_3", False)],
        force_refresh=True,
    )

    assert set(results.keys()) == {"ev_1", "ev_2", "ev_3"}
    assert set(used_keys) == set(keys)
    assert len(used_keys) == 3

    quota = client.get_quota_status()
    assert quota["keys_total"] == 3
    assert quota["keys_active"] == 3
    assert quota["requests_remaining"] == 490 + 480 + 470
    assert quota["requests_used"] == 30
    assert quota["low_quota_guard"] is False
    assert [k["key_masked"] for k in quota["keys"]] == ["••••1111", "••••2222", "••••3333"]


def test_failover_on_exhausted_and_rate_limited_keys(tmp_path: Path, monkeypatch) -> None:
    _reset_key_pool_state()
    db = Database(tmp_path / "failover.sqlite3")
    keys = ["exhausted_1111", "ratelimited_2222", "healthy_3333"]
    client = OddsClient(api_keys=keys, db=db)

    attempts: list[str] = []

    def fake_http_get(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> _FakeResponse:
        assert params is not None
        k = str(params["apiKey"])
        attempts.append(k)
        if k == "exhausted_1111":
            return _FakeResponse(
                401,
                {"message": "Usage quota has been reached", "error_code": "OUT_OF_USAGE_CREDITS"},
                headers={"x-requests-remaining": "0", "x-requests-used": "500"},
                text='{"error_code":"OUT_OF_USAGE_CREDITS"}',
            )
        if k == "ratelimited_2222":
            return _FakeResponse(
                429,
                {"message": "Too many requests"},
                headers={"x-requests-remaining": "250", "x-requests-used": "250"},
                text="Too many requests",
            )
        return _FakeResponse(
            200,
            [{"id": "odds_ev_1", "home_team": "Boston Celtics", "away_team": "New York Knicks", "bookmakers": []}],
            headers={"x-requests-remaining": "410", "x-requests-used": "90"},
        )

    monkeypatch.setattr(odds_mod, "http_get", fake_http_get)

    events = client.fetch_game_odds("NBA", force_refresh=True)
    assert len(events) == 1
    assert events[0]["id"] == "odds_ev_1"
    assert attempts == ["exhausted_1111", "ratelimited_2222", "healthy_3333"]

    quota = client.get_quota_status()
    assert quota["keys_total"] == 3
    assert quota["keys_active"] == 1
    assert quota["low_quota_guard"] is False
    by_mask = {k["key_masked"]: k for k in quota["keys"]}
    assert by_mask["••••1111"]["status"] == "exhausted"
    assert by_mask["••••1111"]["requests_remaining"] == 0
    assert by_mask["••••2222"]["status"] == "rate_limited"
    assert by_mask["••••3333"]["status"] == "active"
    assert by_mask["••••3333"]["requests_remaining"] == 410

    # Subsequent call skips both exhausted & rate-limited keys and goes straight to the healthy key
    attempts.clear()
    nfl_events = client.fetch_game_odds("NFL", force_refresh=False)
    assert len(nfl_events) == 1
    assert attempts == ["healthy_3333"]


def test_per_key_and_pool_low_quota_guard(tmp_path: Path, monkeypatch) -> None:
    _reset_key_pool_state()
    db = Database(tmp_path / "quota_pool.sqlite3")
    k1 = "low_key_aaaa"
    k2 = "high_key_bbbb"
    client = OddsClient(api_keys=[k1, k2], db=db)

    # Mark key 1 low (10 cr) and key 2 healthy (350 cr)
    client._record_key_quota(k1, {"x-requests-remaining": "10", "x-requests-used": "490"}, status="ok")
    client._record_key_quota(k2, {"x-requests-remaining": "350", "x-requests-used": "150"}, status="ok")

    q = client.get_quota_status()
    assert q["low_quota_guard"] is False
    assert q["keys_active"] == 1
    assert q["requests_remaining"] == 360

    called_keys: list[str] = []

    def fake_http_get(url: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> _FakeResponse:
        assert params is not None
        k = str(params["apiKey"])
        called_keys.append(k)
        return _FakeResponse(
            200,
            [{"id": "ev_ok", "home_team": "Boston Celtics", "away_team": "Miami Heat", "bookmakers": []}],
            headers={"x-requests-remaining": "347", "x-requests-used": "153"},
        )

    monkeypatch.setattr(odds_mod, "http_get", fake_http_get)

    events = client.fetch_game_odds("NBA", force_refresh=False)
    assert len(events) == 1
    assert called_keys == [k2]  # low-quota key 1 was skipped

    # Now drop key 2 below threshold as well (12 cr): pool-level guard must engage on non-forced requests
    client._record_key_quota(k2, {"x-requests-remaining": "12", "x-requests-used": "488"}, status="ok")
    db.set_cache("odds_api:NBA:game_odds", events, ttl_seconds=-5)  # stale cache

    q2 = client.get_quota_status()
    assert q2["low_quota_guard"] is True
    assert q2["keys_active"] == 0
    assert q2["requests_remaining"] == 22

    called_keys.clear()
    stale_fallback = client.fetch_game_odds("NBA", force_refresh=False)
    assert len(stale_fallback) == 1
    assert called_keys == []  # did not hit network

    # Manual force_refresh=True dips into the highest-remaining reserve key (k2 with 12 cr > k1 with 10 cr)
    forced = client.fetch_game_odds("NBA", force_refresh=True)
    assert len(forced) == 1
    assert called_keys == [k2]


def test_api_config_multi_key_add_remove_replace_clear(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "api_multi.sqlite3"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))
    monkeypatch.setenv("APP_PASSCODE", "")
    monkeypatch.setenv("THE_ODDS_API_KEY", "")
    monkeypatch.setenv("THE_ODDS_API_KEYS", "")

    client = TestClient(app)

    # 1. Save two keys via comma-separated string
    r1 = client.post("/api/config", json={"the_odds_api_key": "first_key_1111, second_key_2222"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["odds_api_connected"] is True
    assert d1["odds_api_keys_count"] == 2
    assert d1["odds_api_keys_masked"] == ["••••1111", "••••2222"]
    assert d1["odds_api_key_masked"] == "••••1111, ••••2222"
    assert "first_key" not in str(d1)
    assert "second_key" not in str(d1)
    assert d1["odds_quota"]["keys_total"] == 2

    # 2. Add a 3rd key without losing existing keys
    r2 = client.post("/api/config", json={"add_the_odds_api_keys": ["third_key_3333", "first_key_1111"]})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["odds_api_keys_count"] == 3
    assert d2["odds_api_keys_masked"] == ["••••1111", "••••2222", "••••3333"]

    # 3. Remove key 1 by fingerprint while keeping keys 2 and 3
    fp1 = odds_api_key_fingerprint("first_key_1111")
    r3 = client.post("/api/config", json={"remove_the_odds_api_key_ids": [fp1]})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["odds_api_keys_count"] == 2
    assert d3["odds_api_keys_masked"] == ["••••2222", "••••3333"]

    # 4. Replace via structured list
    r4 = client.post("/api/config", json={"the_odds_api_keys": ["fourth_4444", "fifth_5555"]})
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["odds_api_keys_count"] == 2
    assert d4["odds_api_keys_masked"] == ["••••4444", "••••5555"]

    # 5. Clear all keys
    r5 = client.post("/api/config", json={"the_odds_api_key": ""})
    assert r5.status_code == 200
    d5 = r5.json()
    assert d5["odds_api_connected"] is False
    assert d5["odds_api_keys_count"] == 0
    assert d5["odds_api_keys_masked"] == []
    assert d5["odds_api_key_masked"] == ""
