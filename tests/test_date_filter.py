"""Regression tests for Slate Date filtering across ESPN, OddsClient, ModelHub, and FastAPI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.data import espn_client as espn_mod
from src.data.espn_client import ESPNClient, sports_day_for_iso, validate_iso_date
from src.data.nba_loader import NBALoader
from src.data.nfl_loader import NFLLoader
from src.data.odds_client import OddsClient
from src.engine.recommender import ModelHub
from src.storage.db import Database
from src.web.app import app


class _FakeResp:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self._payload


def _raw_espn_event(
    ev_id: str,
    start_iso: str,
    home_abbr: str,
    away_abbr: str,
    state: str = "pre",
) -> dict[str, Any]:
    return {
        "id": ev_id,
        "date": start_iso,
        "competitions": [
            {
                "status": {
                    "period": 0,
                    "clock": 0.0,
                    "displayClock": "0:00",
                    "type": {
                        "state": state,
                        "name": "STATUS_FINAL" if state == "post" else "STATUS_SCHEDULED",
                        "shortDetail": "Final" if state == "post" else "Scheduled",
                    },
                },
                "competitors": [
                    {
                        "homeAway": "home",
                        "score": "110" if state == "post" else "0",
                        "team": {"id": "1", "abbreviation": home_abbr, "displayName": home_abbr},
                    },
                    {
                        "homeAway": "away",
                        "score": "102" if state == "post" else "0",
                        "team": {"id": "2", "abbreviation": away_abbr, "displayName": away_abbr},
                    },
                ],
                "venue": {"indoor": True},
                "odds": [],
            }
        ],
    }


def test_validate_iso_date_and_sports_day_mapping() -> None:
    assert validate_iso_date(None) is None
    assert validate_iso_date("") is None
    assert validate_iso_date("   ") is None
    assert validate_iso_date("2026-12-04") == "2026-12-04"

    for bad in ("not-a-date", "2026-12-4", "2026-02-30", "0002-12-04", "1999-01-01", "2101-01-01"):
        with pytest.raises(ValueError):
            validate_iso_date(bad)

    # Late West Coast NBA tipoff (10:30 PM ET on Dec 4 = 03:30 UTC Dec 5) stays on Dec 4
    assert sports_day_for_iso("2026-12-05T03:30:00Z") == "2026-12-04"
    # Early NFL London kickoff (9:30 AM ET on Dec 6 = 14:30 UTC Dec 6) stays on Dec 6
    assert sports_day_for_iso("2026-12-06T14:30:00Z") == "2026-12-06"
    # Sunday Night Football (8:20 PM ET on Dec 6 = 01:20 UTC Dec 7) stays on Dec 6
    assert sports_day_for_iso("2026-12-07T01:20:00Z") == "2026-12-06"
    # Thursday Night Football (8:15 PM ET on Dec 3 = 01:15 UTC Dec 4) stays on Dec 3
    assert sports_day_for_iso("2026-12-04T01:15:00Z") == "2026-12-03"


def test_espn_scoreboard_strict_date_filter_and_offline_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "espn_date.sqlite3")
    client = ESPNClient(db=db)

    # 1. NFL multi-day week bleed: ESPN returns Thu Dec 3 + Sun Dec 6 + Mon Dec 7 for dates=20261206
    nfl_week_payload = {
        "events": [
            _raw_espn_event("nfl_thu", "2026-12-04T01:15:00Z", "DET", "GB"),
            _raw_espn_event("nfl_sun", "2026-12-06T18:00:00Z", "KC", "BUF"),
            _raw_espn_event("nfl_snf", "2026-12-07T01:20:00Z", "PHI", "DAL"),
            _raw_espn_event("nfl_mon", "2026-12-08T01:15:00Z", "SF", "SEA"),
        ]
    }
    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp(nfl_week_payload))
    sun_events = client.fetch_scoreboard("NFL", target_date="2026-12-06", force_refresh=True)
    assert [e["event_id"] for e in sun_events] == ["nfl_sun", "nfl_snf"]
    assert client.last_scoreboard_offline["NFL"] is False

    # 2. NBA UTC rollover bleed: late Dec 3 game (03:30 UTC Dec 4) must NOT bleed into Dec 4
    nba_payload = {
        "events": [
            _raw_espn_event("nba_dec3_late", "2026-12-04T03:30:00Z", "LAL", "PHX"),
            _raw_espn_event("nba_dec4_east", "2026-12-05T00:30:00Z", "BOS", "NYK"),
            _raw_espn_event("nba_dec4_west", "2026-12-05T03:30:00Z", "GSW", "SAC"),
        ]
    }
    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp(nba_payload))
    dec4_events = client.fetch_scoreboard("NBA", target_date="2026-12-04", force_refresh=True)
    assert [e["event_id"] for e in dec4_events] == ["nba_dec4_east", "nba_dec4_west"]
    assert client.last_scoreboard_offline["NBA"] is False

    # 3. Online empty slate sets last_scoreboard_offline = False (distinct from network error)
    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp({"events": []}))
    empty = client.fetch_scoreboard("NFL", target_date="2026-12-04", force_refresh=True)
    assert empty == []
    assert client.last_scoreboard_offline["NFL"] is False


def test_empty_espn_slate_never_triggers_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "empty_date.sqlite3"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))

    NFLLoader().load_schedules()
    NFLLoader().load_player_logs()
    NBALoader().load_games()
    NBALoader().load_player_logs()

    hub = ModelHub()

    # Online HTTP 200 with 0 games on 2026-12-04 must NOT inject NFL archive or fake NBA games
    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp({"events": []}))
    assert hub._get_upcoming_events("NFL", target_date="2026-12-04", mode="all") == []
    assert hub._get_upcoming_events("NBA", target_date="2026-12-04", mode="all") == []

    # Even when completely offline, an explicit target_date must not fabricate NBA games or
    # return NFL games from unrelated dates.
    def _fail_http(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("offline")

    monkeypatch.setattr(espn_mod, "http_get", _fail_http)
    assert hub._get_upcoming_events("NBA", target_date="2026-12-04", mode="all", force_refresh=True) == []
    assert hub._get_upcoming_events("NFL", target_date="2026-12-04", mode="all", force_refresh=True) == []


def test_odds_client_find_matching_event_respects_game_date() -> None:
    odds_events = [
        {
            "id": "game_dec04",
            "home_team": "Boston Celtics",
            "away_team": "New York Knicks",
            "commence_time": "2026-12-05T00:30:00Z",
        },
        {
            "id": "game_dec06",
            "home_team": "Boston Celtics",
            "away_team": "New York Knicks",
            "commence_time": "2026-12-07T00:30:00Z",
        },
    ]

    m1 = OddsClient.find_matching_event(
        odds_events, "Boston Celtics", "New York Knicks", start_time="2026-12-05T00:30:00Z"
    )
    assert m1 is not None and m1["id"] == "game_dec04"

    m2 = OddsClient.find_matching_event(
        odds_events, "Boston Celtics", "New York Knicks", start_time="2026-12-07T00:30:00Z"
    )
    assert m2 is not None and m2["id"] == "game_dec06"

    # A distant date (e.g. Dec 15) must NOT borrow Dec 4/6 odds
    m_far = OddsClient.find_matching_event(
        odds_events, "Boston Celtics", "New York Knicks", start_time="2026-12-16T00:30:00Z"
    )
    assert m_far is None


def test_api_date_validation_and_completed_slate_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "api_date.sqlite3"
    models_dir = tmp_path / "models"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("MODELS_DIR", str(models_dir))

    NFLLoader().load_schedules()
    NFLLoader().load_player_logs()
    NBALoader().load_games()
    NBALoader().load_player_logs()

    client = TestClient(app)

    # Malformed or out-of-range dates return 400 (never 500)
    for url in (
        "/api/picks?date=0002-12-04",
        "/api/picks?date=not-a-date",
        "/api/sportsbook/slate?date=2026-02-30",
    ):
        resp = client.get(url)
        assert resp.status_code == 400

    assert client.post("/api/refresh-live?date=bad").status_code == 400
    assert client.post("/api/sync?date=0002-12-04").status_code == 400
    assert client.post("/api/parlay/suggest", json={"mode": "predictions", "date": "bad"}).status_code == 422

    # Completed past slate returns empty picks + completed_games_count > 0 (never offline fallback)
    past_payload = {
        "events": [
            _raw_espn_event("nba_past_1", "2026-11-20T00:30:00Z", "BOS", "NYK", state="post"),
            _raw_espn_event("nba_past_2", "2026-11-20T03:00:00Z", "LAL", "DEN", state="post"),
        ]
    }
    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp(past_payload))

    r_picks = client.get("/api/picks?sport=nba&date=2026-11-19&include_passes=true")
    assert r_picks.status_code == 200
    body = r_picks.json()
    assert body["slate_date"] == "2026-11-19"
    assert body["picks"] == []
    assert body["games_count"] == 0
    assert body["completed_games_count"] == 2

    r_sb = client.get("/api/sportsbook/slate?sport=nba&date=2026-11-19&include_passes=true&live_props=false")
    assert r_sb.status_code == 200
    sb_body = r_sb.json()
    assert sb_body["slate_date"] == "2026-11-19"
    assert sb_body["picks"] == []
    assert sb_body["games_count"] == 0
    assert sb_body["completed_games_count"] == 2
