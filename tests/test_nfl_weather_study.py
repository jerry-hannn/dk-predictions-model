"""Comprehensive unit tests verifying NFL weather modeling calibrated to the 2001-2026 study."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

import src.data.espn_client as espn_mod
from src.data.espn_client import ESPNClient
from src.data.nba_loader import NBALoader
from src.data.nfl_loader import NFLLoader
from src.models.nfl_game import NFLGameModel
from src.models.nfl_weather import (
    classify_nfl_weather,
    compute_nfl_game_total_weather_adj,
    compute_nfl_prop_weather_multiplier,
    compute_nws_wind_chill,
)
from src.models.player_props import PlayerPropsEngine, _build_nfl_weather_prop_factor


@pytest.fixture(scope="module")
def nfl_game_model() -> NFLGameModel:
    model = NFLGameModel()
    model.fit(NFLLoader().load_schedules())
    return model


@pytest.fixture(scope="module")
def props_engine() -> PlayerPropsEngine:
    engine = PlayerPropsEngine()
    engine.fit(NFLLoader().load_player_logs(), NBALoader().load_player_logs())
    return engine


def test_rain_vs_snow_total_hierarchy_and_light_snow_neutrality(
    nfl_game_model: NFLGameModel,
) -> None:
    """
    25-year study: Heavy rain (>=6 mm / 0.24 in) is the largest scoring drag (-8.60 to -10.40 pts),
    light snow (<0.50 in) is essentially neutral (+4.3% n.s.; snow unders lose -14.5% ROI),
    and heavy snow (>=0.50 in) suppresses totals less than heavy rain.
    """
    clear = nfl_game_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=62.0, weather_condition="Clear"
    )
    light_snow = nfl_game_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=28.0,
        weather_condition="Light Snow", snowfall_in=0.25,
    )
    heavy_snow = nfl_game_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=26.0,
        weather_condition="Heavy Snow", snowfall_in=1.2,
    )
    light_rain = nfl_game_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=55.0,
        weather_condition="Light Rain", precip_in=0.05,
    )
    heavy_rain = nfl_game_model.predict_matchup(
        home_team="BUF", away_team="KC", is_indoor=False, wind_mph=5.0, temp_f=55.0,
        weather_condition="Heavy Rain", precip_in=0.26,  # 6.6 mm >= 6 mm threshold
    )

    # Light snow stays near neutral (within ~1 pt of clear) and does NOT emit an UNDER total factor
    assert abs(light_snow.expected_total - clear.expected_total) <= 1.0
    assert not any(
        f.scope == "TOTAL" and f.supports == "UNDER" and "snow" in f.text.lower()
        for f in (light_snow.factors or [])
    )
    assert light_snow.weather_underpriced_under is False

    # Heavy rain cuts scoring far more than light rain and more than heavy snow
    assert clear.expected_total - light_rain.expected_total >= 1.8
    assert clear.expected_total - heavy_snow.expected_total >= 3.0
    assert clear.expected_total - heavy_rain.expected_total >= 6.0
    assert heavy_rain.expected_total < heavy_snow.expected_total < light_rain.expected_total
    assert heavy_rain.weather_underpriced_under is True


def test_forecast_rain_50pct_rule_excludes_freezing_and_snow(
    nfl_game_model: NFLGameModel,
) -> None:
    """
    25-year study: Pregame >=50% rain forecast yields 59.7% Under (+15.7% ROI) when excluding
    snow and <=34°F near-freezing forecasts.
    """
    clear = nfl_game_model.predict_matchup(
        home_team="PHI", away_team="DAL", is_indoor=False, wind_mph=6.0, temp_f=55.0,
        weather_condition="Cloudy", precip_prob=10.0,
    )
    rain_fcst_55 = nfl_game_model.predict_matchup(
        home_team="PHI", away_team="DAL", is_indoor=False, wind_mph=6.0, temp_f=55.0,
        weather_condition="Cloudy", precip_prob=55.0,
    )
    rain_fcst_85 = nfl_game_model.predict_matchup(
        home_team="PHI", away_team="DAL", is_indoor=False, wind_mph=6.0, temp_f=55.0,
        weather_condition="Cloudy", precip_prob=85.0,
    )
    cold_fcst_60 = nfl_game_model.predict_matchup(
        home_team="PHI", away_team="DAL", is_indoor=False, wind_mph=6.0, temp_f=33.0,
        weather_condition="Cloudy", precip_prob=60.0,
    )

    assert clear.expected_total - rain_fcst_55.expected_total >= 2.0
    assert rain_fcst_85.expected_total < rain_fcst_55.expected_total
    assert rain_fcst_55.weather_underpriced_under is True
    assert rain_fcst_85.weather_underpriced_under is True
    # <=34°F forecast is excluded from the rain-forecast rule
    assert cold_fcst_60.weather_underpriced_under is False
    assert cold_fcst_60.expected_total > rain_fcst_55.expected_total


def test_wind_gusts_add_no_extra_penalty_and_sustained_20mph_cliff(
    nfl_game_model: NFLGameModel,
) -> None:
    """
    25-year study: Wind gusts add zero explanatory power once sustained wind is accounted for,
    while sustained 20+ mph wind cuts scoring -13.2% (-5.92 combined pts) and boosts RB rushing +10.5%.
    """
    calm_no_gust = nfl_game_model.predict_matchup(
        home_team="CLE", away_team="PIT", is_indoor=False, wind_mph=7.0, wind_gust_mph=0.0, temp_f=55.0,
    )
    calm_high_gust = nfl_game_model.predict_matchup(
        home_team="CLE", away_team="PIT", is_indoor=False, wind_mph=7.0, wind_gust_mph=32.0, temp_f=55.0,
    )
    wind_22 = nfl_game_model.predict_matchup(
        home_team="CLE", away_team="PIT", is_indoor=False, wind_mph=22.0, wind_gust_mph=38.0, temp_f=55.0,
    )

    # Identical total when sustained wind is identical despite 32 mph gusts
    assert calm_no_gust.expected_total == calm_high_gust.expected_total
    assert calm_high_gust.weather_underpriced_under is False

    # 20+ mph sustained wind produces ~5-6.5 pt combined drop
    drop = calm_no_gust.expected_total - wind_22.expected_total
    assert 4.8 <= drop <= 7.2
    assert wind_22.weather_underpriced_under is True


def test_cold_cliff_at_20f_vs_moderate_cold_and_wind_chill(
    nfl_game_model: NFLGameModel,
) -> None:
    """
    25-year study: Dry extreme cold <=20°F drops scoring -14.3% (-5.18 combined pts) and dry wind chill
    <=10°F drops -15.6%, whereas moderate dry cold (21-39°F) has negligible opponent-adjusted impact.
    """
    mild = nfl_game_model.predict_matchup(
        home_team="GB", away_team="CHI", is_indoor=False, wind_mph=6.0, temp_f=60.0,
    )
    mod_cold = nfl_game_model.predict_matchup(
        home_team="GB", away_team="CHI", is_indoor=False, wind_mph=6.0, temp_f=30.0,
    )
    extreme_cold = nfl_game_model.predict_matchup(
        home_team="GB", away_team="CHI", is_indoor=False, wind_mph=6.0, temp_f=15.0,
    )
    chill_cold = nfl_game_model.predict_matchup(
        home_team="GB", away_team="CHI", is_indoor=False, wind_mph=14.0, temp_f=22.0,
    )

    # Moderate dry cold (30°F) is minimal (< 1.2 pts); extreme cold (15°F) drops ~5 pts
    assert abs(mild.expected_total - mod_cold.expected_total) <= 1.2
    assert mod_cold.weather_underpriced_under is False
    assert 4.2 <= (mild.expected_total - extreme_cold.expected_total) <= 6.5
    assert extreme_cold.weather_underpriced_under is True
    # 22°F with 14 mph wind -> wind chill ~9.2°F <= 10°F
    assert compute_nws_wind_chill(22.0, 14.0) <= 10.0
    assert chill_cold.weather_underpriced_under is True
    assert chill_cold.expected_total < mod_cold.expected_total - 3.5


def test_position_specific_prop_multipliers_and_drivers() -> None:
    """
    Verify position-specific prop calibration across every major study finding:
    - Dome: WR > QB > RB boost; TE gets ZERO dome boost (1.00, no dome factor); outdoor visitor gets extra lift
    - Rain: RBs get NO rushing boost, sharp RB receiving drop (-8% light / -16% heavy); TEs resist heavy rain better than WRs
    - Snow: Both light & heavy snow boost RB rushing (+9-10%) with OVER factor; light snow leaves QB/WR/TE near flat
    - Wind 20+ mph: RB rushing UP (+9%), RB receptions DOWN (-9%), TE DOWN harder than WR
    - Extreme cold <=20°F: QB/WR hit hard, TE resilient, RB gets NO rushing boost
    - Extreme heat >85°F: RB & TE dip modestly, QB/WR flat/slightly positive
    """
    dome = classify_nfl_weather(is_indoor=True)
    assert compute_nfl_prop_weather_multiplier(dome, position="WR", prop_type="receiving_yards") > 1.03
    assert compute_nfl_prop_weather_multiplier(
        dome, position="WR", prop_type="receiving_yards", is_outdoor_team_visiting_dome=True
    ) > compute_nfl_prop_weather_multiplier(dome, position="WR", prop_type="receiving_yards")
    assert compute_nfl_prop_weather_multiplier(dome, position="TE", prop_type="receiving_yards") == 1.00
    assert compute_nfl_prop_weather_multiplier(dome, position="TE", prop_type="receptions") == 1.00
    assert compute_nfl_prop_weather_multiplier(dome, position="QB", prop_type="rushing_yards") == 1.00
    assert _build_nfl_weather_prop_factor(profile=dome, position="TE", prop_type="receiving_yards") is None
    assert _build_nfl_weather_prop_factor(profile=dome, position="QB", prop_type="rushing_yards") is None
    wr_dome_f = _build_nfl_weather_prop_factor(profile=dome, position="WR", prop_type="receiving_yards")
    assert wr_dome_f is not None and wr_dome_f.supports == "OVER"

    heavy_rain = classify_nfl_weather(is_indoor=False, wind_mph=6.0, temp_f=55.0, precip_in=0.30, weather_condition="Heavy Rain")
    assert compute_nfl_prop_weather_multiplier(heavy_rain, position="RB", prop_type="rushing_yards") <= 1.00
    assert compute_nfl_prop_weather_multiplier(heavy_rain, position="RB", prop_type="receiving_yards") <= 0.86
    assert compute_nfl_prop_weather_multiplier(heavy_rain, position="TE", prop_type="receiving_yards") > (
        compute_nfl_prop_weather_multiplier(heavy_rain, position="WR", prop_type="receiving_yards")
    )
    # Rain must NOT produce a bogus "rain boosts rushing" OVER factor
    assert _build_nfl_weather_prop_factor(profile=heavy_rain, position="RB", prop_type="rushing_yards") is None

    light_snow = classify_nfl_weather(is_indoor=False, wind_mph=5.0, temp_f=29.0, snowfall_in=0.2, weather_condition="Light Snow")
    assert compute_nfl_prop_weather_multiplier(light_snow, position="RB", prop_type="rushing_yards") >= 1.08
    assert compute_nfl_prop_weather_multiplier(light_snow, position="QB", prop_type="passing_yards") >= 0.98
    assert _build_nfl_weather_prop_factor(profile=light_snow, position="QB", prop_type="passing_yards") is None
    rb_snow_f = _build_nfl_weather_prop_factor(profile=light_snow, position="RB", prop_type="rushing_yards")
    assert rb_snow_f is not None and rb_snow_f.supports == "OVER"

    heavy_snow = classify_nfl_weather(is_indoor=False, wind_mph=5.0, temp_f=25.0, snowfall_in=1.0, weather_condition="Heavy Snow")
    assert compute_nfl_prop_weather_multiplier(heavy_snow, position="RB", prop_type="rushing_yards") >= 1.08
    assert compute_nfl_prop_weather_multiplier(heavy_snow, position="QB", prop_type="passing_yards") <= 0.82
    assert compute_nfl_prop_weather_multiplier(heavy_snow, position="TE", prop_type="receiving_yards") <= 0.80

    wind22 = classify_nfl_weather(is_indoor=False, wind_mph=22.0, temp_f=50.0)
    assert compute_nfl_prop_weather_multiplier(wind22, position="RB", prop_type="rushing_yards") >= 1.08
    assert compute_nfl_prop_weather_multiplier(wind22, position="RB", prop_type="receptions") <= 0.92
    assert compute_nfl_prop_weather_multiplier(wind22, position="TE", prop_type="receiving_yards") < (
        compute_nfl_prop_weather_multiplier(wind22, position="WR", prop_type="receiving_yards")
    )
    rb_w_f = _build_nfl_weather_prop_factor(profile=wind22, position="RB", prop_type="rushing_yards")
    assert rb_w_f is not None and rb_w_f.supports == "OVER"

    cold14 = classify_nfl_weather(is_indoor=False, wind_mph=5.0, temp_f=14.0)
    assert compute_nfl_prop_weather_multiplier(cold14, position="QB", prop_type="passing_yards") <= 0.88
    assert compute_nfl_prop_weather_multiplier(cold14, position="WR", prop_type="receiving_yards") <= 0.89
    assert compute_nfl_prop_weather_multiplier(cold14, position="TE", prop_type="receiving_yards") >= 0.95
    assert compute_nfl_prop_weather_multiplier(cold14, position="RB", prop_type="rushing_yards") <= 1.00

    heat90 = classify_nfl_weather(is_indoor=False, wind_mph=5.0, temp_f=90.0)
    assert compute_nfl_prop_weather_multiplier(heat90, position="RB", prop_type="rushing_yards") <= 0.97
    assert compute_nfl_prop_weather_multiplier(heat90, position="TE", prop_type="receiving_yards") <= 0.97
    assert compute_nfl_prop_weather_multiplier(heat90, position="QB", prop_type="passing_yards") >= 1.00
    rb_heat_f = _build_nfl_weather_prop_factor(profile=heat90, position="RB", prop_type="rushing_yards")
    assert rb_heat_f is not None and rb_heat_f.supports == "UNDER"


def test_open_meteo_snowfall_cm_to_inch_conversion_and_rain_threshold(monkeypatch) -> None:
    """Open-Meteo returns snowfall in cm even with precipitation_unit=inch; verify conversion & thresholds."""
    ko_dt = (datetime.now(timezone.utc) + timedelta(hours=4)).replace(minute=0, second=0, microsecond=0)
    ko_iso = ko_dt.strftime("%Y-%m-%dT%H:00:00Z")
    hours = [(ko_dt + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(5)]

    # 1. Heavy snow: 0.7 + 0.8 + 0.5 + 0.5*0.4 = 2.2 cm -> 0.87 in >= 0.50 in -> "Heavy Snow"
    class _SnowResp:
        def json(self):
            return {
                "hourly_units": {"snowfall": "cm"},
                "hourly": {
                    "time": hours,
                    "temperature_2m": [27.0, 26.5, 26.0, 25.5, 25.0],
                    "wind_speed_10m": [8.0, 9.0, 8.5, 8.0, 7.0],
                    "wind_gusts_10m": [15.0, 16.0, 15.0, 14.0, 12.0],
                    "precipitation": [0.03, 0.03, 0.02, 0.02, 0.0],
                    "snowfall": [0.7, 0.8, 0.5, 0.4, 0.0],
                    "precipitation_probability": [85, 90, 80, 70, 30],
                    "weather_code": [73, 73, 71, 71, 3],
                },
            }

    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _SnowResp())
    client = ESPNClient()
    ev_snow = {
        "sport": "NFL",
        "home_abbr": "BUF",
        "away_abbr": "MIA",
        "start_time": ko_iso,
        "state": "PRE",
        "indoor": False,
        "temp_f": 27.0,
        "has_espn_temp": True,
        "wind_mph": 8.0,
        "has_espn_wind": True,
        "wind_gust_mph": 0.0,
        "weather_condition": "Cloudy",
        "precip_in": 0.0,
        "snowfall_in": 0.0,
        "precip_prob": 0.0,
    }
    client.enrich_nfl_weather([ev_snow], force_refresh=True)
    assert ev_snow["weather_condition"] == "Heavy Snow"
    assert 0.80 <= ev_snow["snowfall_in"] <= 0.95

    # 2. Moderate rain (< 6 mm / 0.24 in): 0.06 + 0.05 + 0.04 + 0.5*0.02 = 0.16 in -> "Rain" (not Heavy Rain)
    class _ModRainResp:
        def json(self):
            return {
                "hourly_units": {"snowfall": "cm"},
                "hourly": {
                    "time": hours,
                    "temperature_2m": [54.0, 53.0, 52.0, 52.0, 51.0],
                    "wind_speed_10m": [9.0, 10.0, 11.0, 10.0, 8.0],
                    "wind_gusts_10m": [16.0, 18.0, 19.0, 17.0, 14.0],
                    "precipitation": [0.06, 0.05, 0.04, 0.02, 0.0],
                    "snowfall": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "precipitation_probability": [75, 80, 70, 50, 20],
                    "weather_code": [61, 63, 61, 61, 3],
                },
            }

    monkeypatch.setattr(espn_mod, "http_get", lambda *a, **kw: _ModRainResp())
    ev_rain = dict(ev_snow, home_abbr="SEA", weather_condition="Cloudy", precip_in=0.0, snowfall_in=0.0)
    client.enrich_nfl_weather([ev_rain], force_refresh=True)
    assert ev_rain["weather_condition"] == "Rain"
    assert 0.14 <= ev_rain["precip_in"] <= 0.18
    assert ev_rain["snowfall_in"] == 0.0


def test_rain_and_wind_compound_and_prop_projection_consistency(
    props_engine: PlayerPropsEngine,
) -> None:
    """Verify rain+wind compound penalty and end-to-end RB rushing vs receiving behavior in props."""
    wx_rain = classify_nfl_weather(is_indoor=False, wind_mph=6.0, temp_f=55.0, precip_in=0.15, weather_condition="Rain")
    wx_rain_wind = classify_nfl_weather(is_indoor=False, wind_mph=14.0, temp_f=55.0, precip_in=0.15, weather_condition="Rain")
    wx_dry_wind = classify_nfl_weather(is_indoor=False, wind_mph=14.0, temp_f=55.0, precip_in=0.0, weather_condition="Clear")

    adj_rain = compute_nfl_game_total_weather_adj(wx_rain)
    adj_wind = compute_nfl_game_total_weather_adj(wx_dry_wind)
    adj_both = compute_nfl_game_total_weather_adj(wx_rain_wind)
    assert adj_both < adj_rain + adj_wind  # Compound rain + >=10 mph wind penalty

    # End-to-end props: RB rushing rises in snow, stays flat/lower in heavy rain (no rain boost)
    p_clear = props_engine.project_nfl_game_props(
        home_team="PHI", away_team="BAL", expected_spread=-2.0, expected_total=45.5,
        is_indoor=False, wind_mph=5.0, temp_f=60.0, weather_condition="Clear",
    )
    p_snow = props_engine.project_nfl_game_props(
        home_team="PHI", away_team="BAL", expected_spread=-2.0, expected_total=45.5,
        is_indoor=False, wind_mph=5.0, temp_f=28.0, weather_condition="Light Snow", snowfall_in=0.25,
    )
    p_hrain = props_engine.project_nfl_game_props(
        home_team="PHI", away_team="BAL", expected_spread=-2.0, expected_total=45.5,
        is_indoor=False, wind_mph=6.0, temp_f=55.0, weather_condition="Heavy Rain", precip_in=0.40,
    )

    rb_clear = next((p for p in p_clear if p.position == "RB" and p.prop_type == "rushing_yards"), None)
    assert rb_clear is not None
    rb_snow = next(p for p in p_snow if p.player_name == rb_clear.player_name and p.prop_type == "rushing_yards")
    rb_hrain = next(p for p in p_hrain if p.player_name == rb_clear.player_name and p.prop_type == "rushing_yards")
    assert rb_snow.projected_mean > rb_clear.projected_mean * 1.05
    assert rb_hrain.projected_mean <= rb_clear.projected_mean
