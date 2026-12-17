"""Verify all user-facing 'why' drivers and reasons are plain-English, specific, and logically consistent."""

from __future__ import annotations

import re

from src.data.espn_client import ESPNClient
from src.data.nba_loader import NBALoader
from src.data.nfl_loader import NFLLoader
from src.engine.parlay_math import (
    ParlayLeg,
    estimate_leg_pair_correlation,
    evaluate_sportsbook_parlay,
)
from src.engine.recommender import ModelHub, _assemble_game_drivers, _assemble_prop_drivers
from src.engine.sportsbook_math import evaluate_steam_lag
from src.models.nba_game import NBAGameModel
from src.models.nfl_game import NFLGameModel
from src.models.player_props import (
    PlayerPropProjection,
    PlayerPropsEngine,
    build_prop_primary_reason,
    prop_median_for_type,
)

BANNED_JARGON = [
    r"\bEWMA\b",
    r"\bOpp-Adj\b",
    r"\bopp-adj\b",
    r"\bposs/48m\b",
    r"\bunit factor\b",
    r"\bpace factor\b",
    r"\bProj\b",
    r"\bPF\)",
    r"\bpt diff\b",
    r"\brem\b",
    r"\bm left\b",
    r"\bm old\b",
    r"\bRZ\b",
    r"\bModel proj\b",
]


def _assert_plain_sentences(items: list[str], context: str) -> None:
    assert items, f"Expected non-empty reasons for {context}"
    for text in items:
        assert text == text.strip(), f"Leading/trailing whitespace in {context}: {text!r}"
        assert text[0].isupper(), f"Expected capitalized sentence in {context}: {text!r}"
        assert text.endswith("."), f"Expected full sentence ending with period in {context}: {text!r}"
        for pattern in BANNED_JARGON:
            assert not re.search(pattern, text), (
                f"Found jargon ({pattern}) in {context}: {text!r}"
            )


def test_game_model_drivers_and_outdoor_nfl_weather() -> None:
    nfl_df = NFLLoader().load_schedules()
    nfl_model = NFLGameModel()
    nfl_model.fit(nfl_df)

    nfl_clear = nfl_model.predict_matchup(
        home_team="BUF",
        away_team="KC",
        is_indoor=False,
        wind_mph=5.0,
        temp_f=62.0,
        weather_condition="Clear",
    )
    nfl_snow = nfl_model.predict_matchup(
        home_team="BUF",
        away_team="KC",
        is_indoor=False,
        wind_mph=19.0,
        temp_f=24.0,
        weather_condition="Snow",
        injuries_by_team={"KC": [{"player_name": "Patrick Mahomes", "position": "QB", "status": "Out"}]},
    )
    _assert_plain_sentences(nfl_snow.drivers, "NFL outdoor snow")
    assert nfl_snow.expected_total < nfl_clear.expected_total - 2.0
    assert any("snow" in d.lower() for d in nfl_snow.drivers)

    nfl_rain = nfl_model.predict_matchup(
        home_team="SEA",
        away_team="SF",
        is_indoor=False,
        wind_mph=14.0,
        temp_f=44.0,
        weather_condition="Rain",
    )
    _assert_plain_sentences(nfl_rain.drivers, "NFL outdoor rain")
    assert any("rain" in d.lower() for d in nfl_rain.drivers)

    nfl_live = nfl_model.predict_matchup(
        home_team="KC",
        away_team="BUF",
        is_indoor=True,
        live_state={
            "state": "IN",
            "home_score": 17,
            "away_score": 14,
            "remaining_minutes": 18.0,
            "status_detail": "Q3 3:00",
            "possession_team": "KC",
            "is_red_zone": True,
        },
    )
    _assert_plain_sentences(nfl_live.drivers, "NFL live")

    nba_df = NBALoader().load_games()
    nba_model = NBAGameModel()
    nba_model.fit(nba_df)

    nba_pre = nba_model.predict_matchup(
        home_team="DEN",
        away_team="LAL",
        injuries_by_team={"LAL": [{"player_name": "LeBron James", "status": "Out"}]},
    )
    _assert_plain_sentences(nba_pre.drivers, "NBA pregame")

    nba_live = nba_model.predict_matchup(
        home_team="BOS",
        away_team="LAL",
        live_state={
            "state": "IN",
            "home_score": 82,
            "away_score": 76,
            "remaining_minutes": 14.0,
            "status_detail": "Q3 2:00",
        },
    )
    _assert_plain_sentences(nba_live.drivers, "NBA live")


def test_player_props_positional_defense_weather_and_skew_consistency() -> None:
    nfl_logs = NFLLoader().load_player_logs()
    nba_logs = NBALoader().load_player_logs()
    props_engine = PlayerPropsEngine()
    props_engine.fit(nfl_logs, nba_logs)

    # Positional opponent stats populated for both NFL (QB/RB/WR/TE) and NBA (G/F/C)
    assert ("PHI", "TE") in props_engine.nfl_opp_pos_stats
    assert ("CIN", "TE") in props_engine.nfl_opp_pos_stats
    assert (
        props_engine.nfl_opp_pos_stats[("CIN", "TE")]["receiving_yards"]["factor"]
        > props_engine.nfl_opp_pos_stats[("PHI", "TE")]["receiving_yards"]["factor"]
    )
    assert any(pos == "G" for _, pos in props_engine.nba_opp_pos_stats)
    assert any(pos == "F" for _, pos in props_engine.nba_opp_pos_stats)
    assert any(pos == "C" for _, pos in props_engine.nba_opp_pos_stats)

    # NBA pregame props: positional defense + named sidelined star + blowout spread risk
    base_bos = [
        p
        for p in props_engine.project_nba_game_props(home_team="BOS", away_team="NYK")
        if p.team == "BOS"
    ]
    assert base_bos
    sidelined_name = base_bos[0].player_name
    nba_pre = props_engine.project_nba_game_props(
        home_team="BOS",
        away_team="NYK",
        expected_spread=-15.0,
        injuries_by_team={"BOS": [{"player_name": sidelined_name, "status": "Out"}]},
    )
    assert nba_pre
    for pp in nba_pre[:10]:
        _assert_plain_sentences(pp.drivers, f"NBA pregame prop {pp.player_name} {pp.prop_type}")
        assert pp.position in ("G", "F", "C")
    bos_drivers = [d for pp in nba_pre if pp.team == "BOS" for d in pp.drivers]
    assert any(sidelined_name in d for d in bos_drivers)
    assert any("lopsided" in d.lower() for d in bos_drivers)
    all_nba_drivers = [d for pp in nba_pre for d in pp.drivers]
    assert any(w in d.lower() for d in all_nba_drivers for w in ("guards", "forwards", "centers"))

    # NBA live blowout preserves "blowout" keyword for open-position monitoring
    p_pre = next(p for p in nba_pre if p.team == "BOS" and p.prop_type == "points")
    top_player = p_pre.player_name
    nba_live = props_engine.project_nba_game_props(
        home_team="BOS",
        away_team="NYK",
        live_state={
            "state": "IN",
            "period": 4,
            "remaining_minutes": 7.0,
            "home_score": 112,
            "away_score": 84,
        },
        live_boxscore={
            top_player.lower(): {
                "player_name": top_player,
                "team": "BOS",
                "starter": True,
                "active": True,
                "did_not_play": False,
                "ejected": False,
                "minutes": 26.0,
                "points": 18.0,
                "rebounds": 5.0,
                "assists": 4.0,
                "fg3m": 2.0,
                "pra": 27.0,
                "fouls": 5.0,
            }
        },
    )
    p_live = next(p for p in nba_live if p.player_name == top_player and p.prop_type == "points")
    _assert_plain_sentences(p_live.drivers, "NBA live blowout prop")
    assert any("blowout" in d.lower() for d in p_live.drivers)

    # NFL outdoor snow vs clear weather affects passing down & rushing up, with specific reasons
    nfl_clear = props_engine.project_nfl_game_props(
        home_team="KC",
        away_team="CIN",
        is_indoor=False,
        wind_mph=5.0,
        temp_f=65.0,
        weather_condition="Clear",
    )
    nfl_snow = props_engine.project_nfl_game_props(
        home_team="KC",
        away_team="CIN",
        is_indoor=False,
        wind_mph=20.0,
        temp_f=25.0,
        weather_condition="Snow",
    )
    assert nfl_snow
    for pp in nfl_snow[:12]:
        _assert_plain_sentences(pp.drivers, f"NFL snow prop {pp.player_name} {pp.prop_type}")

    qb_clear = next((p for p in nfl_clear if p.prop_type == "passing_yards"), None)
    qb_snow = next(
        (p for p in nfl_snow if qb_clear and p.player_name == qb_clear.player_name and p.prop_type == "passing_yards"),
        None,
    )
    assert qb_clear is not None and qb_snow is not None
    assert qb_snow.projected_mean < qb_clear.projected_mean
    assert any("snow" in d.lower() for d in qb_snow.drivers)

    rb_clear = next((p for p in nfl_clear if p.prop_type == "rushing_yards" and p.position == "RB"), None)
    rb_snow = next(
        (p for p in nfl_snow if rb_clear and p.player_name == rb_clear.player_name and p.prop_type == "rushing_yards"),
        None,
    )
    assert rb_clear is not None and rb_snow is not None
    assert rb_snow.projected_mean > rb_clear.projected_mean
    assert any("rushing volume" in f.text.lower() for f in (rb_snow.factors or []))
    assert any(
        "rushing volume" in d.lower()
        for p in nfl_snow
        if p.prop_type == "rushing_yards" and p.position == "RB"
        for d in p.drivers
    )

    # Positional phrasing in NFL drivers (quarterbacks / running backs / wide receivers / tight ends)
    all_nfl_drivers = [d for pp in nfl_clear for d in pp.drivers]
    assert any(
        w in d.lower()
        for d in all_nfl_drivers
        for w in ("quarterbacks", "running backs", "wide receivers", "tight ends")
    )

    # Skew-driven Under explanation never contradicts an Under pick when mean > line > median
    med = prop_median_for_type("receiving_yards", mean=75.3, std=48.0)
    assert med < 66.5
    skew_reason = build_prop_primary_reason(
        player_name="Matthew Golden",
        prop_type="receiving_yards",
        prop_label="Receiving Yards",
        side="UNDER",
        line_val=66.5,
        proj_mean=75.3,
        proj_median=med,
        side_prob=0.53,
        line_source="DraftKings",
    )
    _assert_plain_sentences([skew_reason], "skew-driven under reason")
    assert "typical outcome" in skew_reason.lower()
    assert "below the 66.5 line" in skew_reason.lower()


def test_cross_book_prop_driver_uses_winning_line_and_espn_weather_parsing() -> None:
    mock_pp = PlayerPropProjection(
        sport="NFL",
        player_name="Patrick Mahomes",
        team="KC",
        opponent="CIN",
        prop_type="passing_yards",
        prop_label="Passing Yards",
        line_value=252.5,
        projected_mean=268.0,
        projected_std=45.0,
        over_prob=0.60,
        under_prob=0.40,
        drivers=["Old line 252.5."],
        injury_clarity=1.0,
        projected_median=261.0,
        position="QB",
        context_drivers=["CIN allows 12% more passing yards per game to quarterbacks than the league average (255.0 vs. 227.9)."],
    )
    assembled = _assemble_prop_drivers(
        pp=mock_pp,
        side="OVER",
        line_val=249.5,
        side_prob=0.63,
        line_source="DK + FD",
        safety_drivers=[],
        shop_driver="FanDuel offers a better line (249.5 at -110) than DraftKings (252.5 at -110), adding 2.4% in expected value.",
    )
    _assert_plain_sentences(assembled, "sportsbook cross-book prop drivers")
    assert any("249.5" in d and "18.5 above" in d for d in assembled)
    assert not any("252.5 line" in d for d in assembled)

    # ESPN weather condition + NFL dome fallback parsing
    raw_ev = {
        "id": "401999999",
        "date": "2026-11-29T18:00:00Z",
        "weather": {"displayValue": "Heavy Rain", "temperature": 38, "windSpeed": 17},
        "competitions": [
            {
                "status": {"type": {"state": "pre", "name": "STATUS_SCHEDULED", "shortDetail": "Sun 1:00 PM"}},
                "venue": {"indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"id": "2", "abbreviation": "BUF", "displayName": "Buffalo Bills"}},
                    {"homeAway": "away", "team": {"id": "12", "abbreviation": "KC", "displayName": "Kansas City Chiefs"}},
                ],
                "odds": [],
            }
        ],
    }
    parsed = ESPNClient()._parse_event("NFL", raw_ev)
    assert parsed is not None
    assert parsed["indoor"] is False
    assert parsed["weather_condition"] == "Heavy Rain"
    assert parsed["wind_mph"] == 17.0
    assert parsed["temp_f"] == 38.0
    assert parsed["precip_prob"] >= 70.0


def test_recommender_steam_and_parlay_reasons_are_plain_sentences() -> None:
    hub = ModelHub()

    ev = {
        "sport": "NBA",
        "event_id": "test_1",
        "event_name": "LAL @ BOS",
        "short_name": "LAL @ BOS",
        "home_abbr": "BOS",
        "away_abbr": "LAL",
        "start_time": "2026-11-26T00:00:00Z",
        "state": "IN",
        "status_detail": "Q4 1:10",
        "home_score": 102,
        "away_score": 100,
        "remaining_minutes": 1.1,
    }
    mkt = {
        "odds_age_seconds": 360.0,
        "spread_move": -1.5,
        "open_home_spread": -3.5,
        "home_spread": -5.0,
        "total_move": 2.0,
        "open_total_line": 222.5,
        "total_line": 224.5,
        "line_source": "DraftKings",
    }
    _, _, _, _, safety = hub._live_safety_context(ev, mkt, 1.0)
    _assert_plain_sentences(safety, "live safety drivers")

    live_fields = hub._event_live_fields(ev, mkt)
    _assert_plain_sentences([live_fields["line_movement"]], "line movement")

    steam_line = evaluate_steam_lag(
        book="DRAFTKINGS",
        side_label="BOS -4.5",
        side="HOME",
        book_odds=-110,
        book_devig_prob=0.50,
        sharp_prob=0.56,
        book_line=-4.5,
        sharp_line=-6.0,
    )
    assert steam_line is not None
    _assert_plain_sentences([steam_line.summary], "steam line lag")

    steam_price = evaluate_steam_lag(
        book="FANDUEL",
        side_label="BOS ML",
        side="HOME",
        book_odds=-110,
        book_devig_prob=0.50,
        sharp_prob=0.57,
    )
    assert steam_price is not None
    _assert_plain_sentences([steam_price.summary], "steam price lag")

    leg_a = ParlayLeg(
        leg_id="a",
        sport="NBA",
        event_id="g1",
        event_name="LAL @ BOS",
        short_name="LAL @ BOS",
        market_type="Moneyline",
        selection_label="BOS to Win",
        side="HOME",
        model_prob=0.65,
        american_odds=-150,
    )
    leg_b = ParlayLeg(
        leg_id="b",
        sport="NBA",
        event_id="g1",
        event_name="LAL @ BOS",
        short_name="LAL @ BOS",
        market_type="Spread",
        selection_label="BOS -3.5",
        side="HOME",
        model_prob=0.56,
        american_odds=-110,
    )
    _, reason = estimate_leg_pair_correlation(leg_a, leg_b)
    _assert_plain_sentences([reason], "parlay correlation reason")

    res = evaluate_sportsbook_parlay(
        [leg_a, leg_b], custom_parlay_odds=145, correlation_overrides={"0:1": 0.25}
    )
    _assert_plain_sentences([res["correlation_pairs"][0]["reason"]], "parlay custom override reason")


def test_polarity_ordering_and_outweighed_headwinds() -> None:
    nfl_logs = NFLLoader().load_player_logs()
    nba_logs = NBALoader().load_player_logs()
    props_engine = PlayerPropsEngine()
    props_engine.fit(nfl_logs, nba_logs)

    # 1. NFL Under prop in snow vs soft CIN pass defense: snow & script lead, CIN headwind framed as outweighed
    nfl_snow = props_engine.project_nfl_game_props(
        home_team="KC",
        away_team="CIN",
        expected_spread=-4.5,
        expected_total=44.5,
        is_indoor=False,
        wind_mph=19.0,
        temp_f=26.0,
        weather_condition="Snow",
    )
    pm = next(p for p in nfl_snow if p.player_name == "Patrick Mahomes" and p.prop_type == "passing_yards")
    pm_drivers = _assemble_prop_drivers(
        pp=pm,
        side="UNDER",
        line_val=253.5,
        side_prob=0.64,
        line_source="DraftKings",
        safety_drivers=[],
    )
    _assert_plain_sentences(pm_drivers, "NFL Under with soft-D headwind")
    snow_idx = next(i for i, d in enumerate(pm_drivers) if "snow" in d.lower())
    cin_idx = next(i for i, d in enumerate(pm_drivers) if "cin allowing" in d.lower())
    assert snow_idx < cin_idx
    assert "outweigh" in pm_drivers[cin_idx].lower()

    # 2. NBA Over prop with injured star boost vs tough NYK defense: usage boost leads, NYK headwind framed as outweighed
    base_bos = [
        p
        for p in props_engine.project_nba_game_props(home_team="BOS", away_team="NYK")
        if p.team == "BOS"
    ]
    sidelined = base_bos[0].player_name
    nba_props = props_engine.project_nba_game_props(
        home_team="BOS",
        away_team="NYK",
        expected_spread=-4.0,
        injuries_by_team={"BOS": [{"player_name": sidelined, "status": "Out"}]},
    )
    pg = next(p for p in nba_props if p.team == "BOS" and p.prop_type == "points")
    pg_drivers = _assemble_prop_drivers(
        pp=pg,
        side="OVER",
        line_val=pg.projected_mean - 1.5,
        side_prob=0.58,
        line_source="DraftKings",
        safety_drivers=[],
    )
    _assert_plain_sentences(pg_drivers, "NBA Over with tough-D headwind")
    usage_idx = next(i for i, d in enumerate(pg_drivers) if sidelined in d)
    nyk_idx = next(i for i, d in enumerate(pg_drivers) if "nyk holding" in d.lower())
    assert usage_idx < nyk_idx
    assert "outweigh" in pg_drivers[nyk_idx].lower()

    # 3. Game Spread underdog & Moneyline underdog when opponent has a headwind advantage
    nfl_model = NFLGameModel()
    nfl_model.fit(NFLLoader().load_schedules())
    g_nfl = nfl_model.predict_matchup(
        home_team="KC",
        away_team="BUF",
        spread_line=-7.5,
        total_line=45.5,
        is_indoor=True,
    )
    # Pick whichever team is the underdog against the model's projected winner
    underdog_side = "AWAY" if g_nfl.expected_margin > 0 else "HOME"
    fav_margin = abs(g_nfl.expected_margin)
    big_home_sp = -(fav_margin + 4.0) if underdog_side == "AWAY" else (fav_margin + 4.0)
    sp_drivers = _assemble_game_drivers(
        gpred=g_nfl,
        market_kind="SPREAD",
        picked_side=underdog_side,
        side_prob=0.61,
        safety_drivers=[],
        home_spread_line=big_home_sp,
    )
    _assert_plain_sentences(sp_drivers, "Spread underdog cushion")
    assert "cushion" in sp_drivers[0].lower()
    if any("strength" in d.lower() or "outperforming" in d.lower() for d in sp_drivers):
        assert any("outweigh" in d.lower() for d in sp_drivers)

    ml_drivers = _assemble_game_drivers(
        gpred=g_nfl,
        market_kind="MONEYLINE",
        picked_side=underdog_side,
        side_prob=0.36,
        safety_drivers=[],
    )
    _assert_plain_sentences(ml_drivers, "Moneyline underdog payout")
    assert "underdog" in ml_drivers[0].lower()
    assert any("outweigh" in d.lower() for d in ml_drivers)

    # 4. Game Total Under in an indoor dome: dome headwind framed as outweighed
    tot_drivers = _assemble_game_drivers(
        gpred=g_nfl,
        market_kind="TOTAL",
        picked_side="UNDER",
        side_prob=0.60,
        safety_drivers=[],
        total_line=g_nfl.expected_total + 3.0,
    )
    _assert_plain_sentences(tot_drivers, "Indoor Under total")
    assert "below" in tot_drivers[0].lower()
    assert any("outweigh" in d.lower() and "indoors" in d.lower() for d in tot_drivers)


def test_nfl_weather_game_window_enrichment_and_odds_api_fallback(monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone
    import src.data.espn_client as espn_mod

    ko_dt = (datetime.now(timezone.utc) + timedelta(hours=3)).replace(minute=0, second=0, microsecond=0)
    ko_iso = ko_dt.strftime("%Y-%m-%dT%H:00:00Z")
    hours = [(ko_dt + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(5)]

    class _FakeResp:
        def json(self):
            return {
                "hourly": {
                    "time": hours,
                    "temperature_2m": [50.5, 50.2, 49.8, 48.0, 47.0],
                    "wind_speed_10m": [10.0, 11.0, 11.5, 19.0, 15.0],
                    "wind_gusts_10m": [20.0, 21.0, 24.0, 36.5, 28.0],
                    "precipitation": [0.12, 0.09, 0.03, 0.08, 0.0],
                    "precipitation_probability": [92, 95, 88, 76, 40],
                    "weather_code": [3, 61, 63, 61, 3],
                }
            }

    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _FakeResp())
    client = ESPNClient()

    # 1. Generic ESPN "Mostly Cloudy" + non-zero wind must STILL be enriched & overridden by Rain + Q4 gusts
    ev_cloudy = {
        "sport": "NFL",
        "home_abbr": "CHI",
        "away_abbr": "JAX",
        "start_time": ko_iso,
        "state": "PRE",
        "indoor": False,
        "temp_f": 51.0,
        "has_espn_temp": True,
        "wind_mph": 8.0,
        "has_espn_wind": True,
        "wind_gust_mph": 0.0,
        "weather_condition": "Mostly Cloudy",
        "precip_in": 0.0,
        "precip_prob": 0.0,
    }
    client.enrich_nfl_weather([ev_cloudy], force_refresh=True)
    # 0.12 + 0.09 + 0.03 + 0.5*0.08 = 0.28 in (~7.1 mm >= 6 mm heavy-rain study threshold)
    assert ev_cloudy["weather_condition"] == "Heavy Rain"
    assert ev_cloudy["wind_mph"] >= 14.5  # Q4 19 mph wind captured in game window
    assert ev_cloudy["wind_gust_mph"] == 36.5
    assert ev_cloudy["precip_in"] >= 0.25
    assert ev_cloudy["precip_prob"] == 95.0

    # 2. Severe ESPN label ("Heavy Snow") is preserved when Open-Meteo reports a milder label
    ev_heavy = dict(ev_cloudy, weather_condition="Heavy Snow")
    client.enrich_nfl_weather([ev_heavy], force_refresh=False)
    assert ev_heavy["weather_condition"] == "Heavy Snow"

    # 3. Odds API fallback NFL events also receive Open-Meteo weather enrichment
    hub = ModelHub()
    monkeypatch.setattr(hub.odds, "api_keys", ["test-key"])
    monkeypatch.setattr(
        hub.odds,
        "fetch_game_odds",
        lambda sport, force_refresh=False: [
            {
                "id": "odds_jax_chi",
                "home_team": "Chicago Bears",
                "away_team": "Jacksonville Jaguars",
                "commence_time": ko_iso,
            }
        ],
    )
    fb_events = hub._events_from_odds_api("NFL", force_refresh=True)
    assert len(fb_events) == 1
    assert fb_events[0]["weather_condition"] == "Heavy Rain"
    assert fb_events[0]["wind_gust_mph"] == 36.5
    assert fb_events[0]["precip_in"] >= 0.25


def test_calibrated_rain_wind_gust_penalties_and_live_weather_reasoning() -> None:
    nfl_logs = NFLLoader().load_player_logs()
    nba_logs = NBALoader().load_player_logs()
    props_engine = PlayerPropsEngine()
    props_engine.fit(nfl_logs, nba_logs)

    nfl_model = NFLGameModel()
    nfl_model.fit(NFLLoader().load_schedules())

    # Game total: heavy rain + 33 mph gusts (KC@BUF W12 regime) drops total far more than light drizzle
    tot_clear = nfl_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=60.0, weather_condition="Clear"
    )
    tot_drizzle = nfl_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=6.0, temp_f=52.0,
        weather_condition="Light Rain", precip_in=0.04,
    )
    tot_storm = nfl_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=15.0, wind_gust_mph=33.0,
        temp_f=36.0, weather_condition="Heavy Rain", precip_prob=100.0, precip_in=1.0,
    )
    assert tot_clear.expected_total > tot_drizzle.expected_total > tot_storm.expected_total
    assert tot_clear.expected_total - tot_storm.expected_total >= 5.5
    _assert_plain_sentences(tot_storm.drivers, "NFL heavy rain + gusts game")
    assert any("gust" in d.lower() and "rain" in d.lower() for d in tot_storm.drivers)

    # Player props: passing yards & passing TDs scale realistically with rain intensity + gusts
    mkt = {
        ("patrick mahomes", "passing_yards"): {"line": 232.5, "over_prob": 0.50, "dk_over_prob": 0.50, "source": "DraftKings"},
        ("patrick mahomes", "passing_tds"): {"line": 1.5, "over_prob": 0.50, "dk_over_prob": 0.50, "source": "DraftKings"},
    }
    p_clear = props_engine.project_nfl_game_props(
        home_team="BUF", away_team="KC", expected_spread=-3.0, expected_total=45.5,
        is_indoor=False, wind_mph=5.0, temp_f=60.0, weather_condition="Clear",
        live_prop_markets=mkt,
    )
    p_drizzle = props_engine.project_nfl_game_props(
        home_team="BUF", away_team="KC", expected_spread=-3.0, expected_total=45.5,
        is_indoor=False, wind_mph=6.0, temp_f=52.0, weather_condition="Light Rain", precip_in=0.04,
        live_prop_markets=mkt,
    )
    p_storm = props_engine.project_nfl_game_props(
        home_team="BUF", away_team="KC", expected_spread=-3.0, expected_total=45.5,
        is_indoor=False, wind_mph=15.0, wind_gust_mph=33.0, temp_f=36.0,
        weather_condition="Heavy Rain", precip_prob=100.0, precip_in=1.0,
        live_prop_markets=mkt,
    )

    def _get(props, name, col):
        return next(p for p in props if p.player_name == name and p.prop_type == col)

    pm_yds_clear = _get(p_clear, "Patrick Mahomes", "passing_yards")
    pm_yds_drizzle = _get(p_drizzle, "Patrick Mahomes", "passing_yards")
    pm_yds_storm = _get(p_storm, "Patrick Mahomes", "passing_yards")
    pm_td_clear = _get(p_clear, "Patrick Mahomes", "passing_tds")
    pm_td_storm = _get(p_storm, "Patrick Mahomes", "passing_tds")

    # Drizzle is mild (~4%), storm (heavy rain + 33 mph gusts) is ~20-26% cut on passing yards
    drizzle_ratio = pm_yds_drizzle.projected_mean / pm_yds_clear.projected_mean
    storm_yds_ratio = pm_yds_storm.projected_mean / pm_yds_clear.projected_mean
    storm_td_ratio = pm_td_storm.projected_mean / pm_td_clear.projected_mean
    assert 0.93 <= drizzle_ratio <= 0.98
    assert 0.72 <= storm_yds_ratio <= 0.80
    # Passing TDs take a steeper weather hit than passing yards
    assert storm_td_ratio < storm_yds_ratio
    _assert_plain_sentences(pm_yds_storm.drivers, "NFL storm passing yards")
    assert any("rain" in d.lower() and "gust" in d.lower() for d in pm_yds_storm.drivers)

    # Live in-game NFL passing prop in rain + gusts still includes weather in its reasoning
    p_live_storm = props_engine.project_nfl_game_props(
        home_team="BUF", away_team="KC", expected_spread=-3.0, expected_total=43.0,
        is_indoor=False, wind_mph=15.0, wind_gust_mph=33.0, temp_f=36.0,
        weather_condition="Heavy Rain", precip_prob=100.0, precip_in=1.0,
        live_state={
            "state": "IN",
            "period": 2,
            "remaining_minutes": 36.0,
            "home_score": 7,
            "away_score": 3,
        },
        live_boxscore={
            "patrick mahomes": {
                "player_name": "Patrick Mahomes",
                "team": "KC",
                "passing_yards": 62.0,
                "passing_tds": 0.0,
                "rushing_yards": 8.0,
            }
        },
        live_prop_markets=mkt,
    )
    pm_live = _get(p_live_storm, "Patrick Mahomes", "passing_yards")
    _assert_plain_sentences(pm_live.drivers, "NFL live storm passing yards")
    assert any("rain" in d.lower() and "gust" in d.lower() for d in pm_live.drivers)


