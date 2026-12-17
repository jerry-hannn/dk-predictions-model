"""Empirically calibrated NFL weather classification, game-total, and player-prop effects.

Calibrated to 25+ seasons of regular-season NFL scoring & player production data
(2001-2026; nflverse + NOAA Stage IV rainfall + IEM ASOS sustained wind/temp/snow,
per Scott Barrett's Fantasy Points 2026 NFL Weather Study):

Key empirical principles encoded here:
- Rain is the primary scoring drag and intensified post-2018:
  * Heavy rain (>= 6 mm / 0.24 in): -21.0% team scoring (-4.30 pts/team; -5.20 since 2018),
    QB -26.6%, WR -20.8%, TE -8.3%, RB rec yds -16.3%, RB rushing flat/slightly down.
  * Light rain (>0 to <6 mm): -6.6% team scoring (-1.13 pts/team; -2.18 since 2018),
    QB -8.0%, WR -6.9%, TE -8.3%, RB rec yds -8.3%, RB rushing flat (+0.6%).
  * Pregame rain forecast >= 50% (excluding snow and <= 34°F): 59.7% Under (+15.7% ROI)
    across 478 games (64.4% / +24.6% ROI since 2018); markets price only ~1/5th of the drop.
- Snow is sharply split by depth (<0.5 in vs >=0.5 in) and helps RBs via trench footing:
  * Overall snow is neutral on scoring (+0.2%); snow unders lost -14.5% ROI (44.0%).
  * Light snow (< 0.5 in, ~75% of snow games): team scoring +4.3% (n.s.), QB +0.6%, WR -1.9%,
    TE -0.3%, RB +8.7%.
  * Heavy snow (>= 0.5 in): team scoring -11.8% (-2.46 pts/team; -1.96 regression check),
    QB -25.1%, WR -15.0%, TE -31.9%, RB +6.4%.
- Sustained wind drives wind impact; wind gusts add no explanatory power once sustained wind
  is known:
  * 10-14 mph: -3.8% team scoring (-1.11 pts/team).
  * 15-19 mph: -5.3% team scoring (-1.74 pts/team), QB -7.2%, WR -7.5%, TE ~flat.
  * 20+ mph: -13.2% team scoring (-2.96 pts/team, 59.1% Under), QB -12.8%, WR -10.9%,
    TE -17.2%, RB rushing yds +10.5%, RB receptions -9.0%.
  * Rain + 10+ mph sustained wind is the strongest Holm-significant compound Under split.
- Temperature (dry games):
  * Extreme cold (<= 20°F dry, or dry wind chill <= 10°F): -14.3% / -15.6% scoring
    (-2.59 pts/team, 60.4% Under), QB -17.9%, WR -14.7%, TE -3.7%, RB -2.3% (no RB boost).
  * Moderate cold (21-39°F dry): negligible opponent-adjusted scoring impact (-0.17 pts/team),
    RB +3.6%, QB/WR/TE ~-2.5%.
  * Extreme heat (> 85°F dry): team scoring +1.1%, QB +2.0%, WR -0.4%, RB ~-4.5% heat-adjusted
    (-8.0% raw, partially early-season), TE ~-3.5% heat-adjusted (-6.3% raw).
- Dome / Closed Roof:
  * +4.1% team scoring (+0.93 pts/team vs own avg; +3.1 pct pts vs perfect outdoor).
  * WR +4.1% (+4.2% rec yds), QB +3.0% (+1.9% pass yds, -0.7% rush yds), RB +2.2%,
    TE -0.3% (zero dome boost for TEs). Outdoor teams visiting a dome gain even more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 6 mm = 0.2362 inches (~1/4 inch) cumulative game rainfall threshold for heavy rain
HEAVY_RAIN_INCHES = 0.24
MODERATE_RAIN_INCHES = 0.10
LIGHT_RAIN_INCHES = 0.01

# 1/2 inch cumulative snow depth threshold separating light vs heavy snow
HEAVY_SNOW_INCHES = 0.50
SNOW_TO_LIQUID_RATIO = 10.0

# Temperature thresholds (°F)
EXTREME_COLD_F = 20.0
EXTREME_WIND_CHILL_F = 10.0
MODERATE_COLD_MAX_F = 39.0
FREEZING_RAIN_EXCL_F = 34.0
EXTREME_HEAT_F = 85.0


@dataclass(frozen=True)
class NFLWeatherProfile:
    """Normalized, mutually-consistent outdoor/indoor NFL game weather classification."""

    is_indoor: bool
    sustained_wind_mph: float
    wind_gust_mph: float
    temp_f: float
    wind_chill_f: float | None
    precip_in: float
    snowfall_in: float
    precip_prob: float
    weather_condition: str

    # Precipitation flags (mutually exclusive among measured precip types)
    has_heavy_snow: bool
    has_light_snow: bool
    has_heavy_rain: bool
    has_rain: bool
    has_light_rain: bool
    forecast_rain_tier: str  # "", "low" (30-49%), "moderate" (50-79%), "high" (80%+)

    # Wind tier (sustained wind only)
    wind_tier: str  # "calm", "moderate" (10-14), "strong" (15-19), "extreme" (20+)

    # Temperature regimes
    is_dry: bool
    is_extreme_cold: bool
    is_moderate_cold: bool
    is_extreme_heat: bool
    is_perfect_outdoor: bool

    # Composite flags
    is_extreme_weather: bool
    is_market_underpriced_under: bool

    @property
    def has_snow(self) -> bool:
        return self.has_heavy_snow or self.has_light_snow

    @property
    def has_any_rain(self) -> bool:
        return self.has_heavy_rain or self.has_rain or self.has_light_rain

    @property
    def has_forecast_rain(self) -> bool:
        return self.forecast_rain_tier in ("moderate", "high")

    @property
    def has_rain_and_wind(self) -> bool:
        return self.has_any_rain and self.sustained_wind_mph >= 10.0


def compute_nws_wind_chill(temp_f: float, wind_mph: float) -> float | None:
    """Standard NWS Wind Chill (°F), defined for temp <= 50°F and sustained wind >= 3 mph."""
    if temp_f > 50.0 or wind_mph < 3.0:
        return None
    v16 = float(wind_mph) ** 0.16
    return round(35.74 + 0.6215 * temp_f - 35.75 * v16 + 0.4275 * temp_f * v16, 1)


def classify_nfl_weather(
    *,
    is_indoor: bool = False,
    wind_mph: float = 5.0,
    wind_gust_mph: float = 0.0,
    temp_f: float = 65.0,
    weather_condition: str = "",
    precip_prob: float = 0.0,
    precip_in: float = 0.0,
    snowfall_in: float = 0.0,
) -> NFLWeatherProfile:
    """Classify an NFL game's weather into empirically calibrated regimes."""
    if is_indoor:
        return NFLWeatherProfile(
            is_indoor=True,
            sustained_wind_mph=0.0,
            wind_gust_mph=0.0,
            temp_f=70.0,
            wind_chill_f=None,
            precip_in=0.0,
            snowfall_in=0.0,
            precip_prob=0.0,
            weather_condition="",
            has_heavy_snow=False,
            has_light_snow=False,
            has_heavy_rain=False,
            has_rain=False,
            has_light_rain=False,
            forecast_rain_tier="",
            wind_tier="calm",
            is_dry=True,
            is_extreme_cold=False,
            is_moderate_cold=False,
            is_extreme_heat=False,
            is_perfect_outdoor=False,
            is_extreme_weather=False,
            is_market_underpriced_under=False,
        )

    eff_wind = max(0.0, float(wind_mph or 0.0))
    eff_gust = max(0.0, float(wind_gust_mph or 0.0))
    # Gusts add no explanatory power once sustained wind is known; only fall back to gusts
    # when sustained wind is completely absent (0.0) from a partial feed.
    sustained = eff_wind if eff_wind > 0.0 else (0.58 * eff_gust if eff_gust > 0.0 else 0.0)
    eff_temp = float(temp_f)
    eff_precip = max(0.0, float(precip_in or 0.0))
    eff_snow = max(0.0, float(snowfall_in or 0.0))
    eff_prob = max(0.0, min(100.0, float(precip_prob or 0.0)))
    cond_raw = str(weather_condition or "").strip()
    cond_low = cond_raw.lower()

    # Snow detection: explicit label, snowfall accumulation, or measurable precip at <= 34°F
    # (unless explicitly labeled freezing rain/rain).
    explicit_rain_lbl = any(
        k in cond_low for k in ("freezing rain", "heavy rain", "light rain", "rain", "drizzle", "shower", "thunderstorm")
    )
    has_snow_signal = (
        eff_snow > 0.0
        or any(k in cond_low for k in ("snow", "flurr", "blizzard", "sleet"))
        or (eff_precip >= LIGHT_RAIN_INCHES and eff_temp <= FREEZING_RAIN_EXCL_F and not explicit_rain_lbl)
    )
    # Estimate snow depth at 10:1 snow-to-liquid ratio when explicit snowfall is unavailable
    est_snow_in = eff_snow if eff_snow > 0.0 else (eff_precip * SNOW_TO_LIQUID_RATIO if has_snow_signal else 0.0)

    is_heavy_snow_lbl = any(k in cond_low for k in ("heavy snow", "blizzard"))
    has_heavy_snow = has_snow_signal and (is_heavy_snow_lbl or est_snow_in >= HEAVY_SNOW_INCHES)
    has_light_snow = has_snow_signal and not has_heavy_snow

    # Rain tiers (mutually exclusive; heavy rain threshold = 6 mm ≈ 0.24 in)
    is_heavy_rain_lbl = any(k in cond_low for k in ("heavy rain", "thunderstorm", "downpour", "freezing rain"))
    is_light_rain_lbl = any(k in cond_low for k in ("light rain", "drizzle", "mist"))
    is_mod_rain_lbl = any(k in cond_low for k in ("rain", "shower", "storm")) and not is_light_rain_lbl

    has_heavy_rain = (not has_snow_signal) and (is_heavy_rain_lbl or eff_precip >= HEAVY_RAIN_INCHES)
    has_rain = (not has_snow_signal) and (not has_heavy_rain) and (
        eff_precip >= MODERATE_RAIN_INCHES or is_mod_rain_lbl
    )
    has_light_rain = (
        (not has_snow_signal)
        and (not has_heavy_rain)
        and (not has_rain)
        and (is_light_rain_lbl or eff_precip >= LIGHT_RAIN_INCHES)
    )
    has_any_rain = has_heavy_rain or has_rain or has_light_rain

    # Pregame rain forecast tier (strictly excludes snow & <= 34°F per study methodology)
    forecast_rain_tier = ""
    if not has_snow_signal and not has_any_rain and eff_temp > FREEZING_RAIN_EXCL_F:
        if eff_prob >= 80.0:
            forecast_rain_tier = "high"
        elif eff_prob >= 50.0:
            forecast_rain_tier = "moderate"
        elif eff_prob >= 30.0:
            forecast_rain_tier = "low"

    # Sustained wind tier
    if sustained >= 20.0:
        wind_tier = "extreme"
    elif sustained >= 15.0:
        wind_tier = "strong"
    elif sustained >= 10.0:
        wind_tier = "moderate"
    else:
        wind_tier = "calm"

    is_dry = (not has_snow_signal) and (not has_any_rain)
    wind_chill = compute_nws_wind_chill(eff_temp, sustained)
    is_extreme_cold = (eff_temp <= EXTREME_COLD_F) or (
        is_dry and wind_chill is not None and wind_chill <= EXTREME_WIND_CHILL_F
    )
    is_moderate_cold = (not is_extreme_cold) and (eff_temp <= MODERATE_COLD_MAX_F)
    is_extreme_heat = is_dry and (eff_temp > EXTREME_HEAT_F)
    is_perfect_outdoor = is_dry and (sustained < 10.0) and (40.0 <= eff_temp <= EXTREME_HEAT_F)

    # Study extreme-weather grouping (heavy rain, 20+ mph sustained wind, or <= 20°F; excl. snow)
    is_extreme_weather = (not has_snow_signal) and (
        has_heavy_rain or sustained >= 20.0 or eff_temp <= EXTREME_COLD_F
    )

    # Documented market-underpriced Under regimes (rain, >=50% rain forecast >34°F, 20+ mph wind, <=20°F cold)
    is_market_underpriced_under = (not has_snow_signal) and (
        has_any_rain
        or forecast_rain_tier in ("moderate", "high")
        or sustained >= 20.0
        or is_extreme_cold
    )

    return NFLWeatherProfile(
        is_indoor=False,
        sustained_wind_mph=round(sustained, 1),
        wind_gust_mph=round(eff_gust, 1),
        temp_f=round(eff_temp, 1),
        wind_chill_f=wind_chill,
        precip_in=round(eff_precip, 3),
        snowfall_in=round(est_snow_in, 2),
        precip_prob=round(eff_prob, 1),
        weather_condition=cond_raw,
        has_heavy_snow=has_heavy_snow,
        has_light_snow=has_light_snow,
        has_heavy_rain=has_heavy_rain,
        has_rain=has_rain,
        has_light_rain=has_light_rain,
        forecast_rain_tier=forecast_rain_tier,
        wind_tier=wind_tier,
        is_dry=is_dry,
        is_extreme_cold=is_extreme_cold,
        is_moderate_cold=is_moderate_cold,
        is_extreme_heat=is_extreme_heat,
        is_perfect_outdoor=is_perfect_outdoor,
        is_extreme_weather=is_extreme_weather,
        is_market_underpriced_under=is_market_underpriced_under,
    )


def compute_nfl_game_total_weather_adj(
    profile: NFLWeatherProfile,
    *,
    linear_cold_applied: bool = False,
) -> float:
    """
    Non-linear combined game-total adjustment (points) layered on top of NFLGameModel.total_reg.

    `total_reg` already estimates linear `wind_speed` (~-0.21 pts/mph), `is_indoor` (~+0.09 pts),
    and `cold_weather` (temp <= 34°F, ~-2.02 pts). This function supplies the precipitation
    effects (absent from schedule CSVs), wind non-linearity, dome calibration, and cold-cliff
    calibration without double-counting the linear features.
    """
    if profile.is_indoor:
        # total_reg gives ~+1.14 pts (0 wind vs 5 mph + 0.09 indoor); +0.55 brings dome lift to
        # ~+1.70 combined pts (study: +1.85 vs own avg, +1.40 vs perfect outdoor).
        return 0.55

    adj = 0.0

    # 1. Precipitation (not in nfl_schedules.csv)
    if profile.has_heavy_snow:
        # Study: -2.46 pts/team (-4.92 combined; -1.96/team OLS check -> ~-3.9 combined).
        # If linear cold_weather (~-2.02) is already active, add -1.8; otherwise -3.8.
        adj -= 1.8 if linear_cold_applied else 3.8
    elif profile.has_light_snow:
        # Study: light snow (<0.5 in) is +4.3% / +1.05 pts/team (n.s., essentially neutral);
        # snow unders lost -14.5% ROI. Offset linear cold_weather (~-2.02) so light snow sits near 0.
        adj += 1.8 if linear_cold_applied else 0.0
    elif profile.has_heavy_rain:
        # Study: -4.30 pts/team (-8.60 combined; -10.40 since 2018).
        adj -= 6.8
    elif profile.has_rain:
        # Steady/moderate rain (0.10-0.23 in): between 25-yr light (-2.26) & 2018-26 light (-4.35)
        adj -= 3.6
    elif profile.has_light_rain:
        # Light rain / drizzle (>0 to 0.09 in): matches 25-yr light rain (-2.26 combined)
        adj -= 2.1
    elif profile.forecast_rain_tier == "high":
        # >= 80% rain forecast (>34°F, non-snow): 62.4% Under (+20.9% ROI)
        adj -= 3.4
    elif profile.forecast_rain_tier == "moderate":
        # 50-79% rain forecast (>34°F, non-snow): 59.7% Under (+15.7% ROI; 64.4% since 2018)
        adj -= 2.5
    elif profile.forecast_rain_tier == "low":
        # 30-49% rain forecast (>34°F, non-snow): >=30% is 56.8% Under (+10.2% ROI)
        adj -= 1.0

    # 2. Sustained wind non-linear kink beyond total_reg's linear -0.21 pts/mph
    if profile.wind_tier == "extreme":
        # 20+ mph: study -5.92 combined pts (linear gives ~-3.57 at 22 mph -> + -2.4 = -5.97)
        adj -= 2.4
    elif profile.wind_tier == "strong":
        # 15-19 mph: study -3.48 combined pts (linear gives ~-2.52 at 17 mph -> + -1.0 = -3.52)
        adj -= 1.0
    elif profile.wind_tier == "moderate":
        # 10-14 mph: study -2.22 combined pts (linear gives ~-1.47 at 12 mph -> + -0.6 = -2.07)
        adj -= 0.6

    # 3. Rain + 10+ mph sustained wind compound penalty (Holm-significant Under split)
    if profile.has_rain_and_wind:
        if profile.sustained_wind_mph >= 15.0:
            adj -= 1.0
        else:
            adj -= 0.7

    # 4. Temperature calibration (dry cold cliff at <= 20°F / WC <= 10°F vs negligible 21-39°F)
    if not profile.has_snow:
        if profile.temp_f <= EXTREME_COLD_F:
            # Study: <=20°F dry is -2.59 pts/team (-5.18 combined, 60.4% Under).
            # Linear cold_weather already applies ~-2.02 -> add -3.1 (-5.12 total).
            adj -= 3.1 if linear_cold_applied else 5.1
        elif profile.is_extreme_cold:
            # Dry wind chill <= 10°F with temp > 20°F (-15.6% scoring; wind term already active)
            adj -= 1.8 if linear_cold_applied else 3.2
        elif profile.is_dry and linear_cold_applied:
            # Moderate dry cold (21-34°F): study opp-adj impact is only -0.34 combined pts (n.s.);
            # partially offset total_reg's ~-2.02 linear cold_weather penalty.
            adj += 1.4
        elif profile.is_dry and profile.is_moderate_cold:
            # 35-39°F dry (linear cold_weather not active)
            adj -= 0.3

    return float(np.clip(adj, -11.5, 2.0))


def compute_nfl_prop_weather_multiplier(
    profile: NFLWeatherProfile,
    *,
    position: str,
    prop_type: str,
    is_outdoor_team_visiting_dome: bool = False,
) -> float:
    """
    Compute position- and stat-specific weather multiplier for an NFL player prop.

    Supported `prop_type` values:
    `passing_yards`, `passing_tds`, `rushing_yards`, `receiving_yards`, `receptions`.
    Supported `position` values: `QB`, `RB`, `WR`, `TE`.
    """
    pos = str(position or "").upper()
    col = str(prop_type or "").lower()

    # 1. Indoor / Dome / Closed Roof
    if profile.is_indoor:
        # Study: WR +4.1% (+4.2% rec yds), QB +3.0% (+1.9% pass yds, -0.7% rush yds),
        # RB +2.2% (+1.1% rush, +1.7% rec), TE -0.3% (zero dome boost!).
        # Outdoor teams visiting a dome see an additional ~+1-2% lift vs road outdoor.
        vis = 1.0 if is_outdoor_team_visiting_dome else 0.0
        if pos == "TE":
            return 1.00
        if col == "passing_yards":
            return 1.02 + 0.01 * vis
        if col == "passing_tds":
            return 1.045 + 0.015 * vis
        if col == "rushing_yards":
            if pos == "QB":
                return 1.00
            return 1.015 + 0.01 * vis
        if col == "receiving_yards":
            if pos == "WR":
                return 1.04 + 0.015 * vis
            if pos == "RB":
                return 1.02 + 0.01 * vis
            return 1.02
        if col == "receptions":
            if pos == "WR":
                return 1.03 + 0.01 * vis
            if pos == "RB":
                return 1.015 + 0.005 * vis
            return 1.015
        return 1.00

    mult = 1.0

    # 2. Precipitation layer
    if profile.has_heavy_snow:
        # Study: QB -25.1%, WR -15.0%, TE -31.9% (small n=30 -> shrunk), RB +6.4% (trench boost)
        if col == "passing_yards":
            mult *= 0.80
        elif col == "passing_tds":
            mult *= 0.74
        elif col == "rushing_yards":
            mult *= 1.09 if pos == "RB" else 1.05
        elif col == "receiving_yards":
            mult *= 0.86 if pos == "WR" else (0.78 if pos == "TE" else 0.88)
        elif col == "receptions":
            mult *= 0.88 if pos == "WR" else (0.82 if pos == "TE" else 0.90)
    elif profile.has_light_snow:
        # Study: QB +0.6%, WR -1.9%, TE -0.3%, RB +8.7% (rushing yards +14.2% overall in snow)
        if col == "passing_yards":
            mult *= 0.99
        elif col == "passing_tds":
            mult *= 0.98
        elif col == "rushing_yards":
            mult *= 1.10 if pos == "RB" else 1.05
        elif col == "receiving_yards":
            mult *= 0.98 if pos in ("WR", "RB") else 1.00
        elif col == "receptions":
            mult *= 0.98 if pos in ("WR", "RB") else 1.00
    elif profile.has_heavy_rain:
        # Study: QB -26.6%, WR -20.8%, TE -8.3%, RB rec yds -16.3%, RB rushing flat/slightly down
        if col == "passing_yards":
            mult *= 0.83
        elif col == "passing_tds":
            mult *= 0.74
        elif col == "rushing_yards":
            mult *= 0.99 if pos == "RB" else 0.98
        elif col == "receiving_yards":
            mult *= 0.82 if pos == "WR" else (0.92 if pos == "TE" else 0.84)
        elif col == "receptions":
            mult *= 0.86 if pos == "WR" else (0.93 if pos == "TE" else 0.88)
    elif profile.has_rain:
        # Steady/moderate rain (0.10-0.23 in)
        if col == "passing_yards":
            mult *= 0.90
        elif col == "passing_tds":
            mult *= 0.84
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.90 if pos == "WR" else (0.92 if pos == "TE" else 0.89)
        elif col == "receptions":
            mult *= 0.92 if pos == "WR" else (0.93 if pos == "TE" else 0.91)
    elif profile.has_light_rain:
        # Study: QB -8.0%, WR -6.9%, TE -8.3%, RB rec yds -8.3%, RB rush yds +0.6%
        if col == "passing_yards":
            mult *= 0.94
        elif col == "passing_tds":
            mult *= 0.90
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.94 if pos == "WR" else (0.93 if pos == "TE" else 0.92)
        elif col == "receptions":
            mult *= 0.95 if pos == "WR" else (0.94 if pos == "TE" else 0.94)
    elif profile.forecast_rain_tier == "high":
        # >= 80% rain forecast (>34°F, non-snow)
        if col == "passing_yards":
            mult *= 0.91
        elif col == "passing_tds":
            mult *= 0.86
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.92 if pos in ("WR", "TE") else 0.91
        elif col == "receptions":
            mult *= 0.94 if pos in ("WR", "TE") else 0.93
    elif profile.forecast_rain_tier == "moderate":
        # Study (50%+ forecast rain): QB -10.6%, WR -8.9%, TE -8.2%, RB -2.8%
        if col == "passing_yards":
            mult *= 0.93
        elif col == "passing_tds":
            mult *= 0.89
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.93 if pos in ("WR", "TE") else 0.92
        elif col == "receptions":
            mult *= 0.95 if pos in ("WR", "TE") else 0.94
    elif profile.forecast_rain_tier == "low":
        if col == "passing_yards":
            mult *= 0.97
        elif col == "passing_tds":
            mult *= 0.95
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.97
        elif col == "receptions":
            mult *= 0.98

    # 3. Sustained wind layer (no gust inflation)
    if profile.wind_tier == "extreme":
        # Study (20+ mph): QB pass yds -11.1% (fant -12.8%), WR -10.9%, TE -17.2% (-13.8% rec yds),
        # RB rushing yds +10.5%, RB receptions -9.0%.
        if col == "passing_yards":
            mult *= 0.89
        elif col == "passing_tds":
            mult *= 0.84
        elif col == "rushing_yards":
            mult *= 1.09 if pos == "RB" else 1.04
        elif col == "receiving_yards":
            mult *= 0.89 if pos == "WR" else (0.86 if pos == "TE" else 0.90)
        elif col == "receptions":
            mult *= 0.92 if pos == "WR" else (0.88 if pos == "TE" else 0.91)
    elif profile.wind_tier == "strong":
        # Study (15-19 mph): QB -7.2%, WR -7.5%, TE +2.3% (n.s./flat), RB -0.9%
        if col == "passing_yards":
            mult *= 0.935
        elif col == "passing_tds":
            mult *= 0.90
        elif col == "rushing_yards":
            mult *= 1.02 if pos == "RB" else 1.01
        elif col == "receiving_yards":
            mult *= 0.935 if pos == "WR" else (0.98 if pos == "TE" else 0.96)
        elif col == "receptions":
            mult *= 0.95 if pos == "WR" else (0.99 if pos == "TE" else 0.97)
    elif profile.wind_tier == "moderate":
        # Study (10-14 mph): QB -3.2%, WR -2.9%, TE -2.2%, RB -1.0%
        if col == "passing_yards":
            mult *= 0.97
        elif col == "passing_tds":
            mult *= 0.96
        elif col == "rushing_yards":
            mult *= 1.00
        elif col == "receiving_yards":
            mult *= 0.97 if pos == "WR" else 0.98
        elif col == "receptions":
            mult *= 0.98

    # 4. Compound rain + sustained wind >= 10 mph interaction
    if profile.has_rain_and_wind:
        strong_w = profile.sustained_wind_mph >= 15.0
        if col == "passing_yards":
            mult *= 0.95 if strong_w else 0.97
        elif col == "passing_tds":
            mult *= 0.91 if strong_w else 0.94
        elif col == "receiving_yards":
            if pos == "TE":
                mult *= 0.97 if strong_w else 0.98
            else:
                mult *= 0.95 if strong_w else 0.97
        elif col == "receptions":
            mult *= 0.96 if strong_w else 0.98

    # 5. Temperature layer (extreme cold <= 20°F / WC <= 10°F, moderate cold 21-39°F, heat > 85°F)
    if profile.temp_f <= EXTREME_COLD_F:
        # Study (<= 20°F dry): QB -17.9%, WR -14.7%, TE -3.7%, RB -2.3% (no RB boost)
        if col == "passing_yards":
            mult *= 0.86
        elif col == "passing_tds":
            mult *= 0.82
        elif col == "rushing_yards":
            mult *= 0.98
        elif col == "receiving_yards":
            mult *= 0.87 if pos == "WR" else (0.96 if pos == "TE" else 0.92)
        elif col == "receptions":
            mult *= 0.90 if pos == "WR" else (0.97 if pos == "TE" else 0.94)
    elif profile.is_extreme_cold:
        # Dry wind chill <= 10°F with temp > 20°F (wind layer already applied)
        if col == "passing_yards":
            mult *= 0.94
        elif col == "passing_tds":
            mult *= 0.92
        elif col == "rushing_yards":
            mult *= 0.99
        elif col == "receiving_yards":
            mult *= 0.94 if pos == "WR" else (0.98 if pos == "TE" else 0.96)
        elif col == "receptions":
            mult *= 0.96 if pos == "WR" else 0.98
    elif profile.is_dry and profile.is_moderate_cold:
        # Study (21-39°F dry): QB -2.4%, WR -2.9%, TE -2.7%, RB +3.6%
        if col == "passing_yards":
            mult *= 0.98
        elif col == "passing_tds":
            mult *= 0.97
        elif col == "rushing_yards":
            mult *= 1.03 if pos == "RB" else 1.00
        elif col == "receiving_yards":
            mult *= 0.975 if pos in ("WR", "TE") else 0.98
        elif col == "receptions":
            mult *= 0.985
    elif profile.is_extreme_heat:
        # Study (> 85°F dry): QB +2.0%, WR -0.4%, RB -8.0% raw (~-4.5% heat-adjusted), TE -6.3% (~-3.5%)
        if col == "passing_yards":
            mult *= 1.015
        elif col == "passing_tds":
            mult *= 1.02
        elif col == "rushing_yards":
            mult *= 0.955 if pos == "RB" else 0.98
        elif col == "receiving_yards":
            mult *= 0.965 if pos == "TE" else (0.97 if pos == "RB" else 1.00)
        elif col == "receptions":
            mult *= 0.97 if pos in ("TE", "RB") else 1.00

    # Empirical safety bounds
    if col == "passing_tds":
        return float(np.clip(mult, 0.62, 1.08))
    if col == "rushing_yards":
        return float(np.clip(mult, 0.93, 1.15))
    if col == "receptions":
        return float(np.clip(mult, 0.76, 1.05))
    return float(np.clip(mult, 0.70, 1.06))


def format_wind_clause(profile: NFLWeatherProfile) -> str:
    """Format a concise sustained-wind (+ optional gust context) phrase for drivers."""
    w = profile.sustained_wind_mph
    g = profile.wind_gust_mph
    gust_part = f" with {g:.0f} mph gusts" if g >= 25.0 else ""
    if w >= 10.0 and gust_part:
        return f", {w:.0f} mph winds{gust_part}"
    if w >= 10.0:
        return f" and {w:.0f} mph winds"
    if gust_part and (profile.has_any_rain or profile.has_snow):
        return f" and {g:.0f} mph gusts"
    return ""
