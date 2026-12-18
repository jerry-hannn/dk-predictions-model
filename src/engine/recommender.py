"""Ensemble blending, live in-play conditioning, dual-gate DKeX filtering, and slate orchestrator."""

from __future__ import annotations

import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from scipy.stats import norm, t as student_t

from src.config import PROJECT_ROOT, Settings, get_settings
from src.data.espn_client import (
    ESPNClient,
    NFL_STADIUMS,
    TEAM_NAME_TO_ABBR,
    classify_injury_status,
    current_sports_day,
    sports_day_for_iso,
    validate_iso_date,
)
from src.data.nba_loader import NBALoader, is_csv_stale
from src.data.nfl_loader import NFLLoader
from src.data.odds_client import OddsClient, devig_american_pair
from src.engine.dk_math import (
    ContractEvaluation,
    build_dkex_action_plan,
    clamp_prob,
    evaluate_single_side,
    evaluate_two_way_contract,
    inv_logit,
    logit,
    normalize_player_name,
    prob_to_american_odds,
)
from src.engine.parlay_math import (
    ParlayLeg,
    ParlayPricingStructure,
    compute_correlated_same_game_scales,
    evaluate_predictions_parlay,
    evaluate_sportsbook_parlay,
    format_parlay_notes,
    format_parlay_summary_label,
    suggest_optimal_parlays,
)
from src.engine.sportsbook_math import (
    NFL_KEY_NUMBERS,
    american_to_decimal,
    build_sportsbook_action_plan,
    compute_two_way_hold,
    decimal_to_american,
    evaluate_arbitrage_pair,
    evaluate_bonus_bet_conversion,
    evaluate_middle_opportunity,
    evaluate_sportsbook_side,
    evaluate_steam_lag,
    format_american,
)
from src.engine.reasoning import (
    assemble_side_aware_reasons,
    build_moneyline_primary_reason,
    build_spread_primary_reason,
    build_total_primary_reason,
)
from src.models import atomic_joblib_dump
from src.models.nba_game import NBAGameModel
from src.models.nfl_game import NFLGameModel
from src.models.player_props import (
    PlayerPropsEngine,
    build_prop_primary_reason,
    build_workload_factor_for_line,
    prop_median_for_type,
    prop_over_prob_for_line,
)
from src.storage.db import Database


def _num_or(value: Any, default: float) -> float:
    """Coerce to float, falling back to ``default`` for None/NaN/inf/unparseable values."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _assemble_game_drivers(
    *,
    gpred: Any,
    market_kind: str,
    picked_side: str,
    side_prob: float,
    safety_drivers: list[str],
    prefix_drivers: list[str] | None = None,
    home_spread_line: float | None = None,
    total_line: float | None = None,
) -> list[str]:
    """Assemble side- and line-aware drivers for Moneyline, Spread, or Total picks."""
    h = gpred.home_team
    a = gpred.away_team
    side_u = picked_side.upper()

    prefixes: list[str] = []
    live_sum = str(getattr(gpred, "live_summary", "") or "")
    if live_sum:
        prefixes.append(live_sum)
    for p in prefix_drivers or []:
        if p and p not in prefixes:
            prefixes.append(p)

    if market_kind == "MONEYLINE":
        picked_team = h if side_u == "HOME" else a
        opp_team = a if side_u == "HOME" else h
        primary, outweigh_subj = build_moneyline_primary_reason(
            picked_team=picked_team,
            opponent_team=opp_team,
            picked_side=side_u,
            expected_home_margin=float(gpred.expected_margin),
            side_prob=float(side_prob),
        )
        scope = "SIDE"
    elif market_kind == "SPREAD":
        sp_val = float(home_spread_line if home_spread_line is not None else gpred.spread_line)
        primary, outweigh_subj = build_spread_primary_reason(
            home_team=h,
            away_team=a,
            picked_side=side_u,
            home_spread_line=sp_val,
            expected_home_margin=float(gpred.expected_margin),
            side_prob=float(side_prob),
        )
        scope = "SIDE"
    else:
        tot_val = float(total_line if total_line is not None else gpred.total_line)
        primary, outweigh_subj = build_total_primary_reason(
            picked_side=side_u,
            total_line=tot_val,
            expected_total=float(gpred.expected_total),
            side_prob=float(side_prob),
        )
        scope = "TOTAL"

    factors = getattr(gpred, "factors", None)
    if factors is not None:
        return assemble_side_aware_reasons(
            primary_reason=primary,
            picked_side=side_u,
            scope=scope,
            factors=list(factors),
            safety_drivers=safety_drivers,
            prefix_drivers=prefixes,
            outweigh_subject=outweigh_subj,
            max_items=4,
        )

    # Graceful fallback for mocked predictions without structured factors
    out = list(safety_drivers) + prefixes + [primary]
    for d in getattr(gpred, "drivers", []) or []:
        if d not in out:
            out.append(d)
    return out[:4]


def _assemble_prop_drivers(
    *,
    pp: Any,
    side: str,
    line_val: float,
    side_prob: float,
    line_source: str,
    safety_drivers: list[str],
    shop_driver: str | None = None,
) -> list[str]:
    """Assemble side- and line-aware prop drivers where positive factors lead and headwinds are framed as outweighed."""
    is_live = bool(getattr(pp, "is_live", False))
    cur_stat = float(getattr(pp, "current_stat", 0.0) or 0.0)
    proj_mean = float(getattr(pp, "projected_mean", 0.0) or 0.0)
    proj_std = float(getattr(pp, "projected_std", 1.0) or 1.0)
    proj_median = getattr(pp, "projected_median", None)
    if proj_median is None:
        proj_median = prop_median_for_type(pp.prop_type, proj_mean, proj_std)

    side_u = "OVER" if str(side).upper() in ("OVER", "YES") else "UNDER"
    primary = build_prop_primary_reason(
        player_name=pp.player_name,
        prop_type=pp.prop_type,
        prop_label=pp.prop_label,
        side=side_u,
        line_val=float(line_val),
        proj_mean=proj_mean,
        proj_median=float(proj_median) if proj_median is not None else None,
        side_prob=float(side_prob),
        line_source=line_source,
        is_live=is_live,
        current_stat=cur_stat,
        live_time_note=str(getattr(pp, "live_time_note", "") or ""),
    )

    prefixes = [shop_driver] if shop_driver else []
    factors = getattr(pp, "factors", None)
    if factors is not None:
        all_factors = list(factors)
        if not is_live:
            wf = build_workload_factor_for_line(
                recent_avg=getattr(pp, "recent_avg", None),
                line_val=float(line_val),
                workload_text=str(getattr(pp, "workload_text", "") or ""),
                workload_clause=str(getattr(pp, "workload_clause", "") or ""),
            )
            if wf is not None:
                all_factors.append(wf)
        if is_live:
            outweigh_subj = "The live pace"
        elif (side_u == "OVER" and proj_mean >= float(line_val) + 0.25) or (
            side_u == "UNDER" and proj_mean <= float(line_val) - 0.25
        ):
            outweigh_subj = "The model's projection"
        elif (
            side_u == "UNDER"
            and proj_median is not None
            and float(proj_median) <= float(line_val) + 0.05
            and proj_mean > float(line_val)
        ):
            outweigh_subj = "The lower typical (median) outcome"
        else:
            outweigh_subj = "The favorable line pricing"
        return assemble_side_aware_reasons(
            primary_reason=primary,
            picked_side=side_u,
            scope="PROP",
            factors=all_factors,
            safety_drivers=safety_drivers,
            prefix_drivers=prefixes,
            outweigh_subject=outweigh_subj,
            max_items=4,
        )

    # Graceful fallback for mocked PlayerPropProjection objects without structured factors
    ctx = getattr(pp, "context_drivers", None)
    if ctx is None:
        raw_d = list(getattr(pp, "drivers", []) or [])
        ctx = raw_d[1:] if len(raw_d) > 1 else []
    else:
        ctx = list(ctx)

    assembled: list[str] = list(safety_drivers) + prefixes + [primary]
    assembled.extend(ctx)
    return assembled[:4]


def blend_probabilities(
    model_prob: float,
    market_prob: float | None,
    market_weight: float = 0.42,
) -> float:
    """Log-opinion-pool blend of calibrated fundamental model and de-vigged market prior."""
    pm = clamp_prob(model_prob)
    if market_prob is None:
        return pm
    pk = clamp_prob(market_prob)
    w = max(0.0, min(1.0, market_weight))
    return clamp_prob(inv_logit(w * logit(pk) + (1.0 - w) * logit(pm)))


def _infer_dkex_ask_pair(
    *,
    dk_yes_prob: float | None,
    sharp_yes_prob: float | None,
    blended_yes_prob: float,
    is_live: bool = False,
) -> tuple[float, float]:
    """
    Infer realistic DraftKings Predictions (DKeX) YES and NO reference ask prices ($0.02-$0.98)
    from DraftKings' own live implied probability (or sharp consensus if DK book unavailable),
    adding realistic DKeX half-spread (+0.8c pre-game, +1.5c live in-play).
    """
    half_spread = 0.015 if is_live else 0.008
    if dk_yes_prob is not None:
        mid_yes = clamp_prob(dk_yes_prob, 0.02)
    elif sharp_yes_prob is not None:
        mid_yes = clamp_prob(sharp_yes_prob, 0.02)
    elif is_live:
        # In-play without a sportsbook quote: exchange book tracks live win probability closely
        mid_yes = clamp_prob(blended_yes_prob, 0.01)
    else:
        # Pre-game fallback when no sportsbook price exists on that specific line
        mid_yes = clamp_prob(0.50 + 0.55 * (blended_yes_prob - 0.50), 0.04)

    yes_ask = round(min(0.98, max(0.02, mid_yes + half_spread)), 2)
    no_ask = round(min(0.98, max(0.02, (1.0 - mid_yes) + half_spread)), 2)
    return yes_ask, no_ask


# Process-wide cache of deserialized model artifacts. ModelHub is constructed per HTTP request,
# so without this every request re-reads and unpickles all joblib artifacts from disk. Entries are
# keyed on the resolved artifact path and invalidated whenever the file's mtime/size changes
# (e.g. after retraining). Models are read-only at prediction time, so sharing them is safe.
_ARTIFACT_CACHE: dict[str, tuple[tuple[float, int], Any]] = {}
_ARTIFACT_CACHE_LOCK = threading.Lock()
# Serializes training so concurrent cold-start requests don't all retrain simultaneously.
_TRAIN_LOCK = threading.RLock()
# Prevents redundant background historical CSV refreshes when logs age past 18h.
_BG_SYNC_LOCK = threading.Lock()
_BG_SYNC_LAST_TS: float = 0.0
_BG_SYNC_IN_FLIGHT: bool = False


def _artifact_signature(path: Path) -> tuple[float, int]:
    st = path.stat()
    return (st.st_mtime, st.st_size)


def _load_cached_artifact(path: Path, loader: Any) -> Any:
    key = str(path.resolve())
    sig = _artifact_signature(path)
    with _ARTIFACT_CACHE_LOCK:
        hit = _ARTIFACT_CACHE.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    obj = loader(path)
    with _ARTIFACT_CACHE_LOCK:
        _ARTIFACT_CACHE[key] = (sig, obj)
    return obj


def _store_cached_artifact(path: Path, obj: Any) -> None:
    try:
        sig = _artifact_signature(path)
    except OSError:
        return
    with _ARTIFACT_CACHE_LOCK:
        _ARTIFACT_CACHE[str(path.resolve())] = (sig, obj)


def _force_pass_evaluation(ev: ContractEvaluation) -> ContractEvaluation:
    """Zero out contract recommendation when a live safety lock triggers."""
    return ContractEvaluation(
        side=ev.side,
        contract_price=ev.contract_price,
        fee_per_contract=ev.fee_per_contract,
        all_in_cost=ev.all_in_cost,
        breakeven_prob=ev.breakeven_prob,
        model_prob=ev.model_prob,
        conservative_prob=ev.conservative_prob,
        net_edge=ev.net_edge,
        ev_per_contract=ev.ev_per_contract,
        roi_pct=ev.roi_pct,
        fair_entry_max_price=ev.fair_entry_max_price,
        fair_midgame_exit_price=ev.fair_midgame_exit_price,
        kelly_fraction_applied=0.0,
        recommended_contracts=0,
        recommended_outlay=0.0,
        american_equivalent=ev.american_equivalent,
        confidence_score=min(ev.confidence_score, 55),
        confidence_tier="PASS",
    )


class ModelHub:
    """Manages training, persistence, live data syncing, and pre-game/in-play DKeX picks."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: Database | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings.db_path)
        self.nfl_loader = NFLLoader()
        self.nba_loader = NBALoader()
        self.espn = ESPNClient(db=self.db)
        self.odds = OddsClient(
            api_keys=self.settings.the_odds_api_keys,
            db=self.db,
            include_sharp_eu_books=self.settings.include_sharp_eu_books,
        )

        self.nfl_model: NFLGameModel | None = None
        self.nba_model: NBAGameModel | None = None
        self.props_engine: PlayerPropsEngine | None = None
        self._last_completed_events_count: dict[str, int] = {}
        self._last_slate_counts: dict[str, dict[str, int]] = {}
        self._last_feed_offline: dict[str, bool] = {}
        self._last_feed_errors: dict[str, str] = {}

    def _reset_slate_diagnostics(self) -> None:
        self._last_completed_events_count = {}
        self._last_slate_counts = {}
        self._last_feed_offline = {}
        self._last_feed_errors = {}

    def get_slate_diagnostics(self) -> dict[str, Any]:
        pre_cnt = sum(v.get("pre", 0) for v in self._last_slate_counts.values())
        live_cnt = sum(v.get("in", 0) for v in self._last_slate_counts.values())
        post_cnt = sum(self._last_completed_events_count.values())
        offline_any = any(self._last_feed_offline.values())
        err_parts = [f"{sp}: {msg}" for sp, msg in self._last_feed_errors.items() if msg]
        return {
            "pregame_games_count": pre_cnt,
            "live_games_count": live_cnt,
            "completed_games_count": post_cnt,
            "feed_offline": offline_any,
            "feed_error": "; ".join(err_parts) if err_parts else None,
        }

    @property
    def props_path(self) -> Path:
        return self.settings.models_dir / "player_props_engine.joblib"

    def _stale_historical_sports(self, sport: str = "all", max_age_hours: float = 18.0) -> list[str]:
        sp = sport.lower()
        stale: list[str] = []
        if sp in ("all", "nfl") and (
            is_csv_stale(self.nfl_loader.player_logs_csv, max_age_hours)
            or is_csv_stale(self.nfl_loader.schedules_csv, max_age_hours)
        ):
            stale.append("nfl")
        if sp in ("all", "nba") and (
            is_csv_stale(self.nba_loader.player_logs_csv, max_age_hours)
            or is_csv_stale(self.nba_loader.games_csv, max_age_hours)
        ):
            stale.append("nba")
        return stale

    def _maybe_schedule_stale_data_refresh(self) -> None:
        """
        Outside pytest, trigger a single non-blocking background historical CSV refresh +
        retrain whenever local player logs/schedules age past 18 hours (rate-limited to
        at most once every 3 hours).
        """
        global _BG_SYNC_LAST_TS, _BG_SYNC_IN_FLIGHT
        if "PYTEST_CURRENT_TEST" in os.environ:
            return
        stale_sports = self._stale_historical_sports("all", max_age_hours=18.0)
        if not stale_sports:
            return
        now_ts = time.time()
        with _BG_SYNC_LOCK:
            if _BG_SYNC_IN_FLIGHT or (now_ts - _BG_SYNC_LAST_TS) < 10800.0:
                return
            _BG_SYNC_IN_FLIGHT = True
            _BG_SYNC_LAST_TS = now_ts

        def _worker() -> None:
            global _BG_SYNC_IN_FLIGHT
            try:
                for lg in stale_sports:
                    if lg == "nfl":
                        self.nfl_loader.load_schedules(force_refresh=True)
                        self.nfl_loader.load_player_logs(force_refresh=True)
                    elif lg == "nba":
                        self.nba_loader.load_games(force_refresh=True)
                        self.nba_loader.load_player_logs(force_refresh=True)
                target_sp = "all" if len(stale_sports) > 1 else stale_sports[0]
                self.train_all(target_sp)
            except Exception:
                pass
            finally:
                with _BG_SYNC_LOCK:
                    _BG_SYNC_IN_FLIGHT = False

        t = threading.Thread(target=_worker, name="dk-stale-log-sync", daemon=True)
        t.start()

    def capture_closing_lines(
        self,
        sport: str = "all",
        target_date: str | None = None,
        *,
        window_minutes: float = 20.0,
    ) -> dict[str, Any]:
        """
        Automatically stamp normalized pre-start sharp closing probabilities onto matching
        `predictions_snapshot` and `trades` rows whenever games are within `window_minutes`
        of tip-off/kickoff or have recently transitioned to live/final.
        Uses strictly pre-start `odds_history` snapshots first, falling back to current sharp
        consensus only for still-PRE games inside the closing window.
        """
        sp = sport.lower()
        leagues = ["NFL", "NBA"] if sp == "all" else [sp.upper()]
        now_utc = datetime.now(timezone.utc)
        total_preds = 0
        total_trades = 0
        events_captured = 0

        for lg in leagues:
            sb = self.espn.fetch_scoreboard(lg, target_date=target_date, force_refresh=False)
            odds_events = self.odds.fetch_game_odds(lg, force_refresh=False) if self.odds.enabled else []

            for ev in sb:
                state_u = str(ev.get("state") or "").upper()
                start_raw = str(ev.get("start_time") or "").strip()
                start_ts: float | None = None
                mins_to_start: float | None = None
                if start_raw:
                    try:
                        dt = datetime.fromisoformat(start_raw.replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        start_ts = dt.timestamp()
                        mins_to_start = (dt.astimezone(timezone.utc) - now_utc).total_seconds() / 60.0
                    except ValueError:
                        pass

                in_closing_window = (
                    state_u in ("IN", "POST")
                    or (mins_to_start is not None and mins_to_start <= window_minutes)
                )
                if not in_closing_window:
                    continue

                home_name = str(ev.get("home_name") or ev.get("home_abbr") or "")
                away_name = str(ev.get("away_name") or ev.get("away_abbr") or "")

                # 1. Strictly pre-start normalized close from odds_history
                h2h_hist = self.db.get_latest_prestart_sharp_close(
                    sport=lg,
                    home_team=home_name,
                    away_team=away_name,
                    market_type="h2h",
                    commence_cutoff_ts=start_ts,
                )
                sp_hist = self.db.get_latest_prestart_sharp_close(
                    sport=lg,
                    home_team=home_name,
                    away_team=away_name,
                    market_type="spreads",
                    commence_cutoff_ts=start_ts,
                )
                tot_hist = self.db.get_latest_prestart_sharp_close(
                    sport=lg,
                    home_team=home_name,
                    away_team=away_name,
                    market_type="totals",
                    commence_cutoff_ts=start_ts,
                )

                sharp_hp = h2h_hist["closing_prob_a"] if h2h_hist else None
                sharp_cov = sp_hist["closing_prob_a"] if sp_hist else None
                sharp_ov = tot_hist["closing_prob_a"] if tot_hist else None

                # 2. If still PRE inside closing window and no history row exists yet, use live sharp consensus
                if state_u == "PRE" and odds_events and (sharp_hp is None or sharp_cov is None or sharp_ov is None):
                    cons = self.odds.extract_consensus(
                        odds_events, home_name, away_name, start_time=start_raw
                    )
                    if cons:
                        if sharp_hp is None:
                            sharp_hp = cons.get("sharp_only_home_win_prob", cons.get("sharp_home_win_prob"))
                        if sharp_cov is None:
                            sharp_cov = cons.get("sharp_only_home_cover_prob", cons.get("home_cover_prob"))
                        if sharp_ov is None:
                            sharp_ov = cons.get("sharp_only_over_prob", cons.get("over_prob"))

                if sharp_hp is None and sharp_cov is None and sharp_ov is None:
                    continue

                res = self.db.capture_closing_line_for_event(
                    sport=lg,
                    event_id=str(ev.get("event_id") or ""),
                    event_name=str(ev.get("event_name") or ""),
                    home_abbr=str(ev.get("home_abbr") or ""),
                    away_abbr=str(ev.get("away_abbr") or ""),
                    sharp_home_win_prob=sharp_hp,
                    sharp_home_cover_prob=sharp_cov,
                    sharp_over_prob=sharp_ov,
                )
                if res["predictions_updated"] > 0 or res["trades_updated"] > 0:
                    events_captured += 1
                    total_preds += res["predictions_updated"]
                    total_trades += res["trades_updated"]

        return {
            "events_captured": events_captured,
            "predictions_updated": total_preds,
            "trades_updated": total_trades,
        }

    def refresh_live_feeds(
        self, sport: str = "all", target_date: str | None = None
    ) -> dict[str, Any]:
        """
        Lightweight live refresh: updates live ESPN scoreboards, injuries, live box scores,
        DraftKings player props, and live Odds API lines. Also refreshes historical player
        logs/schedules automatically when local CSVs are older than 18 hours, and captures
        normalized pre-start closing lines for CLV tracking.
        """
        sp = sport.lower()
        out: dict[str, Any] = {}
        stale_refreshed: list[str] = []
        if "PYTEST_CURRENT_TEST" not in os.environ:
            for lg in self._stale_historical_sports(sp, max_age_hours=18.0):
                try:
                    if lg == "nfl":
                        self.nfl_loader.load_schedules(force_refresh=True)
                        self.nfl_loader.load_player_logs(force_refresh=True)
                    elif lg == "nba":
                        self.nba_loader.load_games(force_refresh=True)
                        self.nba_loader.load_player_logs(force_refresh=True)
                    stale_refreshed.append(lg)
                except Exception:
                    pass
            if stale_refreshed:
                try:
                    self.train_all("all" if len(stale_refreshed) > 1 else stale_refreshed[0])
                except Exception:
                    pass
        for lg in (["NFL", "NBA"] if sp == "all" else [sp.upper()]):
            sb = self.espn.fetch_scoreboard(lg, target_date=target_date, force_refresh=True)
            live_evs = [e for e in sb if e.get("state") == "IN"]
            for lev in live_evs:
                self.espn.fetch_live_boxscore(lg, lev["event_id"], force_refresh=True)
            inj = self.espn.fetch_league_injuries(lg, force_refresh=True)
            espn_props = self.espn.fetch_slate_player_props(lg, sb, force_refresh=True)
            odds = self.odds.fetch_game_odds(
                lg, force_refresh=True, live_mode=bool(live_evs)
            )
            out[lg.lower()] = {
                "scoreboard_events": len(sb),
                "scoreboard_offline": bool(
                    getattr(self.espn, "last_scoreboard_offline", {}).get(lg, False)
                ),
                "scoreboard_error": getattr(self.espn, "last_scoreboard_error", {}).get(lg),
                "live_in_play_events": len(live_evs),
                "injured_teams_tracked": len(inj),
                "espn_prop_events": len(espn_props),
                "sharp_odds_events": len(odds),
                "historical_logs_refreshed": lg.lower() in stale_refreshed,
            }
        try:
            out["clv_captured"] = self.capture_closing_lines(
                sport=sport, target_date=target_date
            )
        except Exception:
            out["clv_captured"] = {"events_captured": 0, "predictions_updated": 0, "trades_updated": 0}
        out["odds_quota"] = self.odds.get_quota_status()
        return out

    def sync_data(
        self, sport: str = "all", target_date: str | None = None, force: bool = True
    ) -> dict[str, Any]:
        sp = sport.lower()
        summary: dict[str, Any] = {}
        if sp in ("all", "nfl"):
            nfl_sched = self.nfl_loader.load_schedules(force_refresh=force)
            nfl_logs = self.nfl_loader.load_player_logs(force_refresh=force)
            nfl_sb = self.espn.fetch_scoreboard("NFL", target_date=target_date, force_refresh=force)
            nfl_live = [e for e in nfl_sb if e.get("state") == "IN"]
            for lev in nfl_live:
                self.espn.fetch_live_boxscore("NFL", lev["event_id"], force_refresh=force)
            nfl_inj = self.espn.fetch_league_injuries("NFL", force_refresh=force)
            nfl_props = self.espn.fetch_slate_player_props("NFL", nfl_sb, force_refresh=force)
            nfl_odds = self.odds.fetch_game_odds("NFL", force_refresh=force, live_mode=bool(nfl_live))
            summary["nfl"] = {
                "historical_games": len(nfl_sched),
                "player_log_rows": len(nfl_logs),
                "live_scoreboard_events": len(nfl_sb),
                "in_play_events": len(nfl_live),
                "injured_teams_tracked": len(nfl_inj),
                "espn_prop_events": len(nfl_props),
                "sharp_odds_events": len(nfl_odds),
            }
        if sp in ("all", "nba"):
            nba_games = self.nba_loader.load_games(force_refresh=force)
            nba_logs = self.nba_loader.load_player_logs(force_refresh=force)
            nba_sb = self.espn.fetch_scoreboard("NBA", target_date=target_date, force_refresh=force)
            nba_live = [e for e in nba_sb if e.get("state") == "IN"]
            for lev in nba_live:
                self.espn.fetch_live_boxscore("NBA", lev["event_id"], force_refresh=force)
            nba_inj = self.espn.fetch_league_injuries("NBA", force_refresh=force)
            nba_props = self.espn.fetch_slate_player_props("NBA", nba_sb, force_refresh=force)
            nba_odds = self.odds.fetch_game_odds("NBA", force_refresh=force, live_mode=bool(nba_live))
            summary["nba"] = {
                "historical_games": len(nba_games),
                "player_log_rows": len(nba_logs),
                "live_scoreboard_events": len(nba_sb),
                "in_play_events": len(nba_live),
                "injured_teams_tracked": len(nba_inj),
                "espn_prop_events": len(nba_props),
                "sharp_odds_events": len(nba_odds),
            }
        summary["odds_quota"] = self.odds.get_quota_status()
        return summary

    def train_all(self, sport: str = "all") -> dict[str, Any]:
        with _TRAIN_LOCK:
            return self._train_all_locked(sport)

    def _train_all_locked(self, sport: str = "all") -> dict[str, Any]:
        sp = sport.lower()
        metrics: dict[str, Any] = {}
        self.settings.models_dir.mkdir(parents=True, exist_ok=True)

        nfl_logs = self.nfl_loader.load_player_logs()
        nba_logs = self.nba_loader.load_player_logs()

        if sp in ("all", "nfl"):
            nfl_sched = self.nfl_loader.load_schedules()
            self.nfl_model = NFLGameModel()
            metrics["nfl_game"] = self.nfl_model.fit(nfl_sched)
            nfl_target = self.nfl_model.save(self.settings.models_dir / "nfl_game_model.joblib")
            _store_cached_artifact(nfl_target, self.nfl_model)

        if sp in ("all", "nba"):
            nba_games = self.nba_loader.load_games()
            self.nba_model = NBAGameModel()
            metrics["nba_game"] = self.nba_model.fit(nba_games, player_logs=nba_logs)
            nba_target = self.nba_model.save(self.settings.models_dir / "nba_game_model.joblib")
            _store_cached_artifact(nba_target, self.nba_model)

        self.props_engine = PlayerPropsEngine()
        self.props_engine.fit(nfl_logs=nfl_logs, nba_logs=nba_logs)
        atomic_joblib_dump(self.props_engine, self.props_path)
        _store_cached_artifact(self.props_path, self.props_engine)
        metrics["player_props"] = {
            "nfl_log_rows": len(nfl_logs),
            "nba_log_rows": len(nba_logs),
        }
        return metrics

    def ensure_loaded(self) -> None:
        primary_dir = self.settings.models_dir
        fallback_dir = PROJECT_ROOT / "models"
        allow_fallback = "PYTEST_CURRENT_TEST" not in os.environ

        def _find_artifact(filename: str) -> Path | None:
            cand = primary_dir / filename
            if cand.exists():
                return cand
            if allow_fallback:
                fb = fallback_dir / filename
                if fb.exists():
                    return fb
            return None

        nfl_path = _find_artifact("nfl_game_model.joblib")
        nba_path = _find_artifact("nba_game_model.joblib")
        props_path = _find_artifact("player_props_engine.joblib")
        if not (nfl_path and nba_path and props_path):
            with _TRAIN_LOCK:
                # Another request may have finished training while we waited on the lock
                nfl_path = _find_artifact("nfl_game_model.joblib")
                nba_path = _find_artifact("nba_game_model.joblib")
                props_path = _find_artifact("player_props_engine.joblib")
                if not (nfl_path and nba_path and props_path):
                    self.train_all("all")
                    self._maybe_schedule_stale_data_refresh()
                    return
        if self.nfl_model is None:
            self.nfl_model = _load_cached_artifact(nfl_path, NFLGameModel.load)
        if self.nba_model is None:
            self.nba_model = _load_cached_artifact(nba_path, NBAGameModel.load)
        if self.props_engine is None:
            self.props_engine = _load_cached_artifact(props_path, joblib.load)
        self._maybe_schedule_stale_data_refresh()

    def _events_from_odds_api(
        self,
        sport_u: str,
        target_date: str | None = None,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Build normalized upcoming/live events from cached Odds API fixtures when ESPN is unavailable or empty."""
        if not self.odds.enabled:
            return []
        odds_events = self.odds.fetch_game_odds(sport_u, force_refresh=force_refresh)
        if not odds_events:
            return []

        now_utc = datetime.now(timezone.utc)
        out: list[dict[str, Any]] = []
        for ev in odds_events:
            if not isinstance(ev, dict):
                continue
            commence_raw = str(ev.get("commence_time") or "").strip()
            if not commence_raw:
                continue
            ev_day = sports_day_for_iso(commence_raw)
            if target_date is not None and ev_day != target_date:
                continue

            home_name = str(ev.get("home_team") or "").strip()
            away_name = str(ev.get("away_team") or "").strip()
            h_abbr = TEAM_NAME_TO_ABBR.get(home_name.lower())
            a_abbr = TEAM_NAME_TO_ABBR.get(away_name.lower())
            if not h_abbr or not a_abbr:
                continue

            try:
                ko_dt = datetime.fromisoformat(commence_raw.replace("Z", "+00:00"))
                if ko_dt.tzinfo is None:
                    ko_dt = ko_dt.replace(tzinfo=timezone.utc)
                ko_utc = ko_dt.astimezone(timezone.utc)
            except ValueError:
                continue

            elapsed_sec = (now_utc - ko_utc).total_seconds()
            if elapsed_sec > 4.5 * 3600.0:
                state = "POST"
                status_name = "STATUS_FINAL"
                status_detail = "Final"
                elapsed_frac = 1.0
                rem_mins = 0.0
            elif elapsed_sec >= 0.0:
                state = "IN"
                status_name = "STATUS_IN_PROGRESS"
                status_detail = "Live (Odds API)"
                dur_sec = 3.25 * 3600.0 if sport_u == "NFL" else 2.5 * 3600.0
                elapsed_frac = min(0.92, max(0.05, elapsed_sec / dur_sec))
                full_mins = 60.0 if sport_u == "NFL" else 48.0
                rem_mins = round(full_mins * (1.0 - elapsed_frac), 1)
            else:
                state = "PRE"
                status_name = "STATUS_SCHEDULED"
                status_detail = ev_day or ""
                elapsed_frac = 0.0
                rem_mins = 60.0 if sport_u == "NFL" else 48.0

            indoor = True if sport_u == "NBA" else bool(NFL_STADIUMS.get(h_abbr, (0.0, 0.0, False))[2])
            ev_id = str(ev.get("id") or f"{sport_u}_{ev_day}_{a_abbr}_{h_abbr}")
            out.append(
                {
                    "event_id": f"odds:{ev_id}",
                    "sport": sport_u,
                    "event_name": f"{away_name} @ {home_name}",
                    "short_name": f"{a_abbr} @ {h_abbr}",
                    "start_time": commence_raw,
                    "state": state,
                    "status": status_name,
                    "status_detail": status_detail,
                    "period": 1 if state == "IN" else 0,
                    "clock_seconds": 0.0,
                    "display_clock": "0:00",
                    "elapsed_fraction": elapsed_frac,
                    "remaining_minutes": rem_mins,
                    "home_score": 0,
                    "away_score": 0,
                    "live_win_prob": None,
                    "possession_team": None,
                    "is_red_zone": False,
                    "down_distance": "",
                    "home_id": "",
                    "away_id": "",
                    "home_abbr": h_abbr,
                    "away_abbr": a_abbr,
                    "home_name": home_name,
                    "away_name": away_name,
                    "indoor": indoor,
                    "temp_f": 70.0 if indoor else 64.0,
                    "has_espn_temp": False,
                    "wind_mph": 0.0,
                    "has_espn_wind": False,
                    "wind_gust_mph": 0.0,
                    "weather_condition": "",
                    "precip_in": 0.0,
                    "snowfall_in": 0.0,
                    "precip_prob": 0.0,
                    "market": {},
                }
            )
        if sport_u == "NFL" and out:
            self.espn.enrich_nfl_weather(out, force_refresh=force_refresh)
            for ev_item in out:
                if not ev_item.get("indoor") and float(ev_item.get("wind_mph") or 0.0) <= 0.0:
                    ev_item["wind_mph"] = 5.0
        return out

    def _get_upcoming_events(
        self,
        sport: str,
        target_date: str | None = None,
        mode: str = "all",
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Get active events filtered by mode:
        - 'all': both PRE and IN (live in-play)
        - 'live': strictly IN (live in-play right now)
        - 'pregame': strictly PRE (unstarted upcoming games)
        """
        sport_u = sport.upper()
        mode_l = mode.lower()
        clean_date = validate_iso_date(target_date)
        events = self.espn.fetch_scoreboard(
            sport_u, target_date=clean_date, force_refresh=force_refresh
        )
        is_offline = bool(
            getattr(self.espn, "last_scoreboard_offline", {}).get(sport_u, False)
        )
        espn_err = getattr(self.espn, "last_scoreboard_error", {}).get(sport_u)

        # If ESPN returned no events (e.g. datacenter IP block/timeout or unpopulated tournament
        # date) and The Odds API is connected, recover real live/upcoming games for that date.
        if not events and self.odds.enabled:
            odds_events = self._events_from_odds_api(
                sport_u, target_date=clean_date, force_refresh=False
            )
            if odds_events:
                events = odds_events
                is_offline = False
                espn_err = None

        self._last_feed_offline[sport_u] = is_offline
        if espn_err:
            self._last_feed_errors[sport_u] = str(espn_err)
        else:
            self._last_feed_errors.pop(sport_u, None)

        pre_cnt = sum(1 for e in events if e.get("state") == "PRE")
        in_cnt = sum(1 for e in events if e.get("state") == "IN")
        post_cnt = sum(1 for e in events if e.get("state") == "POST")
        self._last_slate_counts[sport_u] = {"pre": pre_cnt, "in": in_cnt, "post": post_cnt}
        self._last_completed_events_count[sport_u] = post_cnt

        if mode_l == "live":
            return [e for e in events if e.get("state") == "IN"]
        if mode_l == "pregame":
            pre = [e for e in events if e.get("state") == "PRE"]
            if pre or events:
                return pre

        active = [e for e in events if e.get("state") in ("PRE", "IN")]
        if active or events:
            return active

        # Only fall back to local archive/offline fixtures when ESPN was actually unreachable;
        # a valid HTTP 200 with 0 games on a date is an empty slate, not an offline error.
        if not is_offline:
            return []

        # Offline fallback slate (only when completely offline in 'all'/'pregame' mode)
        if sport_u == "NFL":
            sched = self.nfl_loader.load_schedules()
            if clean_date is not None:
                day_rows = sched[
                    sched["gameday"].astype(str).str.slice(0, 10) == clean_date
                ]
                unplayed = day_rows[day_rows["home_score"].isna()]
                completed_on_day = int(day_rows["home_score"].notna().sum())
                if completed_on_day:
                    self._last_completed_events_count[sport_u] = completed_on_day
                if len(unplayed) == 0:
                    return []
            else:
                unplayed = sched[sched["home_score"].isna()].head(10)
                if len(unplayed) == 0:
                    unplayed = sched.tail(8)
            out = []
            for _, r in unplayed.iterrows():
                h, a = str(r["home_team"]).upper(), str(r["away_team"]).upper()
                sp_val = float(r["home_spread"]) if not (r["home_spread"] != r["home_spread"]) else -2.5
                tot_val = float(r["total_line"]) if not (r["total_line"] != r["total_line"]) else 45.5
                mkt_p = clamp_prob(inv_logit(-sp_val * 0.145))
                out.append(
                    {
                        "event_id": str(r["game_id"]),
                        "sport": "NFL",
                        "event_name": f"{a} @ {h}",
                        "short_name": f"{a} @ {h}",
                        "start_time": f"{r['gameday']}T18:00:00Z",
                        "state": "PRE",
                        "status": "STATUS_SCHEDULED",
                        "status_detail": str(r["gameday"]),
                        "period": 0,
                        "clock_seconds": 0.0,
                        "display_clock": "0:00",
                        "elapsed_fraction": 0.0,
                        "remaining_minutes": 60.0,
                        "home_score": 0,
                        "away_score": 0,
                        "home_abbr": h,
                        "away_abbr": a,
                        "home_name": h,
                        "away_name": a,
                        "indoor": bool(r.get("is_indoor", 0)),
                        "temp_f": float(r.get("temp", 64.0)),
                        "wind_mph": float(r.get("wind", 6.0)),
                        "market": {
                            "home_spread": sp_val,
                            "total_line": tot_val,
                            "home_win_prob": round(mkt_p, 4),
                            "home_cover_prob": 0.50,
                            "over_prob": 0.50,
                            "line_source": "Schedule Archive",
                        },
                    }
                )
            return out

        if clean_date is not None:
            return []

        cur_date = current_sports_day()
        matchups = [
            ("BOS", "NYK", -5.5, 226.5, 0.66),
            ("OKC", "DAL", -6.0, 231.5, 0.68),
            ("DEN", "MIN", -3.5, 223.5, 0.60),
            ("CLE", "MIL", -4.5, 229.5, 0.63),
            ("LAL", "PHX", -2.5, 232.5, 0.57),
            ("GSW", "SAC", -3.0, 234.5, 0.58),
        ]
        return [
            {
                "event_id": f"NBA_{cur_date}_{a}_{h}",
                "sport": "NBA",
                "event_name": f"{a} @ {h}",
                "short_name": f"{a} @ {h}",
                "start_time": f"{cur_date}T23:30:00Z",
                "state": "PRE",
                "status": "STATUS_SCHEDULED",
                "status_detail": cur_date,
                "period": 0,
                "clock_seconds": 0.0,
                "display_clock": "0:00",
                "elapsed_fraction": 0.0,
                "remaining_minutes": 48.0,
                "home_score": 0,
                "away_score": 0,
                "home_abbr": h,
                "away_abbr": a,
                "home_name": h,
                "away_name": a,
                "indoor": True,
                "temp_f": 70.0,
                "wind_mph": 0.0,
                "market": {
                    "home_spread": sp,
                    "total_line": tot,
                    "home_win_prob": mkt_p,
                    "home_cover_prob": 0.50,
                    "over_prob": 0.50,
                    "line_source": "Offline Fallback",
                },
            }
            for h, a, sp, tot, mkt_p in matchups
        ]

    def generate_picks(
        self,
        *,
        sport: str = "all",
        market_filter: str = "all",
        mode: str = "all",
        target_date: str | None = None,
        min_win_prob: float | None = None,
        min_net_edge: float | None = None,
        fee_per_contract: float | None = None,
        bankroll: float | None = None,
        include_passes: bool = False,
        fresh: bool = False,
        live_props: bool = True,
        event_id_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        self.ensure_loaded()
        assert self.nfl_model is not None
        assert self.nba_model is not None
        assert self.props_engine is not None

        eff_min_prob = min_win_prob if min_win_prob is not None else self.settings.min_win_prob
        # Balanced 50/50 markets (Spreads, Totals, Main-Line Props) are anchored near 50¢;
        # a sharp calibrated play sits at 55.5%-59% true win prob (+3% to +6% net edge), whereas
        # outright Moneylines span 10¢-90¢ and enforce the full 60% favorite floor by default.
        eff_balanced_min_prob = (
            min_win_prob if min_win_prob is not None else min(eff_min_prob, 0.555)
        )
        eff_min_edge = min_net_edge if min_net_edge is not None else self.settings.min_net_edge
        eff_fee = fee_per_contract if fee_per_contract is not None else self.settings.default_fee_dollars
        eff_bankroll = bankroll if bankroll is not None else self.settings.bankroll
        clean_date = validate_iso_date(target_date)
        slate_date = clean_date or current_sports_day()
        self._reset_slate_diagnostics()

        overrides = self.db.get_line_overrides()
        sports = ["NFL", "NBA"] if sport.lower() == "all" else [sport.upper()]
        candidates: list[dict[str, Any]] = []

        for sp in sports:
            events = self._get_upcoming_events(
                sp, target_date=clean_date, mode=mode, force_refresh=fresh
            )
            if event_id_filter is not None:
                events = [
                    ev for ev in events if str(ev.get("event_id")) == str(event_id_filter)
                ]
            if not events:
                continue
            has_live = any(ev.get("state") == "IN" for ev in events)
            injuries = self.espn.fetch_league_injuries(sp, force_refresh=fresh)
            sharp_odds = self.odds.fetch_game_odds(
                sp, force_refresh=fresh, live_mode=has_live
            )
            espn_slate_props = (
                self.espn.fetch_slate_player_props(sp, events, force_refresh=fresh)
                if live_props and market_filter.lower() in ("all", "props")
                else {}
            )

            consensus_by_ev: dict[str, dict[str, Any] | None] = {}
            prop_fetch_specs: list[tuple[str, bool]] = []
            for ev in events:
                ev_id_k = str(ev["event_id"])
                cons = (
                    self.odds.extract_consensus(
                        sharp_odds,
                        ev["home_name"],
                        ev["away_name"],
                        start_time=ev.get("start_time"),
                    )
                    if sharp_odds
                    else None
                )
                consensus_by_ev[ev_id_k] = cons
                if live_props and market_filter.lower() in ("all", "props"):
                    base_mkt = ev.get("market", {}) or {}
                    odds_eid = (cons.get("odds_event_id") if cons else None) or base_mkt.get(
                        "odds_event_id"
                    )
                    if odds_eid:
                        prop_fetch_specs.append((str(odds_eid), ev.get("state") == "IN"))

            odds_props_by_event = (
                self.odds.fetch_events_player_props(sp, prop_fetch_specs, force_refresh=fresh)
                if prop_fetch_specs
                else {}
            )

            for ev in events:
                h = ev["home_abbr"]
                a = ev["away_abbr"]
                ev_id = str(ev["event_id"])
                is_live = ev.get("state") == "IN"
                mkt = dict(ev.get("market", {}) or {})

                live_box_players: dict[str, dict[str, Any]] | None = None
                if is_live and not ev_id.startswith("odds:"):
                    summary_data = self.espn.fetch_live_boxscore(
                        sp, ev_id, force_refresh=fresh
                    )
                    live_box_players = summary_data.get("players") or {}
                    if ev.get("live_win_prob") is None and summary_data.get("live_win_prob") is not None:
                        ev["live_win_prob"] = summary_data["live_win_prob"]
                    # ESPN summary `pickcenter` holds pre-game open/close lines — copy only opening anchors in-play
                    summary_mkt = summary_data.get("market") or {}
                    for open_k in ("open_home_spread", "open_total_line", "open_home_win_prob"):
                        if open_k in summary_mkt and open_k not in mkt:
                            mkt[open_k] = summary_mkt[open_k]

                consensus = consensus_by_ev.get(ev_id)
                if consensus:
                    cons_age = consensus.get("odds_age_seconds")
                    # Never overwrite an active IN-PLAY game with a >5-minute-old stale sportsbook snapshot
                    if is_live and cons_age is not None and float(cons_age) > 300.0:
                        mkt.setdefault("odds_age_seconds", cons_age)
                        if consensus.get("odds_event_id"):
                            mkt["odds_event_id"] = consensus["odds_event_id"]
                    else:
                        # Preserve ESPN opening-line movement fields when merging live sharp consensus
                        for keep_key in ("open_home_spread", "open_total_line", "open_home_win_prob"):
                            if keep_key in mkt and keep_key not in consensus:
                                consensus[keep_key] = mkt[keep_key]
                        if "open_home_spread" in consensus and "home_spread" in consensus:
                            consensus["spread_move"] = round(
                                float(consensus["home_spread"]) - float(consensus["open_home_spread"]), 2
                            )
                        if "open_total_line" in consensus and "total_line" in consensus:
                            consensus["total_move"] = round(
                                float(consensus["total_line"]) - float(consensus["open_total_line"]), 2
                            )
                        mkt.update(consensus)

                if is_live and "home_win_prob" not in mkt and "home_spread" not in mkt:
                    mkt["no_live_book_feed"] = True
                    mkt["line_source"] = "ESPN Live PBP (Verify DK ¢)"
                    if ev.get("live_win_prob") is not None:
                        mkt["home_win_prob"] = round(float(ev["live_win_prob"]), 4)

                merged_prop_mkts: dict[tuple[str, str], dict[str, Any]] = dict(
                    espn_slate_props.get(ev_id, {})
                )
                if (
                    live_props
                    and market_filter.lower() in ("all", "props")
                    and mkt.get("odds_event_id")
                ):
                    odds_eid_str = str(mkt["odds_event_id"])
                    odds_props = odds_props_by_event.get(odds_eid_str)
                    if odds_props is None:
                        odds_props = self.odds.fetch_event_player_props(
                            sp,
                            odds_eid_str,
                            force_refresh=fresh,
                            live_mode=is_live,
                        )
                    if odds_props:
                        merged_prop_mkts.update(odds_props)
                live_prop_mkts = merged_prop_mkts if merged_prop_mkts else None

                # Extract persistent user line overrides for this event
                sp_ov_key = f"{sp}:{ev_id}:spread"
                tot_ov_key = f"{sp}:{ev_id}:total"
                sp_override = overrides.get(sp_ov_key)
                tot_override = overrides.get(tot_ov_key)
                prop_prefix = f"{sp}:{ev_id}:prop:"
                custom_prop_lines: dict[tuple[str, str], float] = {}
                for ok, ov_obj in overrides.items():
                    if ok.startswith(prop_prefix):
                        rest = ok[len(prop_prefix):]
                        if ":" in rest:
                            p_norm, p_col = rest.rsplit(":", 1)
                            custom_prop_lines[(p_norm, p_col)] = float(ov_obj["line_value"])

                default_home_spread = mkt.get("home_spread")
                default_total_line = mkt.get("total_line")
                eff_spread_line = (
                    float(sp_override["line_value"]) if sp_override else default_home_spread
                )
                eff_total_line = (
                    float(tot_override["line_value"]) if tot_override else default_total_line
                )

                inj_notes = self._format_injury_summary(injuries, h, a)

                if sp == "NFL":
                    gpred = self.nfl_model.predict_matchup(
                        home_team=h,
                        away_team=a,
                        spread_line=eff_spread_line,
                        total_line=eff_total_line,
                        is_indoor=bool(ev.get("indoor", False)),
                        wind_mph=_num_or(ev.get("wind_mph"), 5.0),
                        wind_gust_mph=_num_or(ev.get("wind_gust_mph"), 0.0),
                        temp_f=_num_or(ev.get("temp_f"), 65.0),
                        weather_condition=str(ev.get("weather_condition") or ""),
                        precip_prob=_num_or(ev.get("precip_prob"), 0.0),
                        precip_in=_num_or(ev.get("precip_in"), 0.0),
                        snowfall_in=_num_or(ev.get("snowfall_in"), 0.0),
                        injuries_by_team=injuries,
                        live_state=ev if is_live else None,
                    )
                    prop_exp_total = (
                        0.50 * gpred.expected_total + 0.50 * float(eff_total_line)
                        if eff_total_line is not None
                        else gpred.expected_total
                    )
                    prop_preds = (
                        self.props_engine.project_nfl_game_props(
                            home_team=h,
                            away_team=a,
                            expected_spread=gpred.spread_line,
                            expected_total=prop_exp_total,
                            is_indoor=bool(ev.get("indoor", False)),
                            wind_mph=_num_or(ev.get("wind_mph"), 5.0),
                            wind_gust_mph=_num_or(ev.get("wind_gust_mph"), 0.0),
                            temp_f=_num_or(ev.get("temp_f"), 65.0),
                            weather_condition=str(ev.get("weather_condition") or ""),
                            precip_prob=_num_or(ev.get("precip_prob"), 0.0),
                            precip_in=_num_or(ev.get("precip_in"), 0.0),
                            snowfall_in=_num_or(ev.get("snowfall_in"), 0.0),
                            injuries_by_team=injuries,
                            custom_lines=custom_prop_lines or None,
                            live_prop_markets=live_prop_mkts,
                            live_state=ev if is_live else None,
                            live_boxscore=live_box_players,
                        )
                        if market_filter.lower() in ("all", "props")
                        else []
                    )
                else:
                    ev_game_date = sports_day_for_iso(ev.get("start_time")) or slate_date
                    gpred = self.nba_model.predict_matchup(
                        home_team=h,
                        away_team=a,
                        game_date=ev_game_date,
                        spread_line=eff_spread_line,
                        total_line=eff_total_line,
                        injuries_by_team=injuries,
                        live_state=ev if is_live else None,
                    )
                    prop_preds = (
                        self.props_engine.project_nba_game_props(
                            home_team=h,
                            away_team=a,
                            expected_pace=gpred.expected_pace,
                            expected_spread=gpred.spread_line,
                            injuries_by_team=injuries,
                            custom_lines=custom_prop_lines or None,
                            live_prop_markets=live_prop_mkts,
                            live_state=ev if is_live else None,
                            live_boxscore=live_box_players,
                        )
                        if market_filter.lower() in ("all", "props")
                        else []
                    )

                if market_filter.lower() in ("all", "game", "moneyline", "winner"):
                    candidates.append(
                        self._build_game_winner_pick(
                            slate_date=slate_date,
                            ev=ev,
                            gpred=gpred,
                            mkt=mkt,
                            inj_notes=inj_notes,
                            eff_fee=eff_fee,
                            eff_bankroll=eff_bankroll,
                            eff_min_prob=eff_min_prob,
                            eff_min_edge=eff_min_edge,
                        )
                    )

                if market_filter.lower() in ("all", "game", "spread"):
                    candidates.append(
                        self._build_spread_pick(
                            slate_date=slate_date,
                            ev=ev,
                            gpred=gpred,
                            mkt=mkt,
                            inj_notes=inj_notes,
                            eff_fee=eff_fee,
                            eff_bankroll=eff_bankroll,
                            eff_min_prob=eff_balanced_min_prob,
                            eff_min_edge=eff_min_edge,
                            default_spread_line=default_home_spread,
                            override=sp_override,
                        )
                    )

                if market_filter.lower() in ("all", "game", "total"):
                    candidates.append(
                        self._build_total_pick(
                            slate_date=slate_date,
                            ev=ev,
                            gpred=gpred,
                            mkt=mkt,
                            inj_notes=inj_notes,
                            eff_fee=eff_fee,
                            eff_bankroll=eff_bankroll,
                            eff_min_prob=eff_balanced_min_prob,
                            eff_min_edge=eff_min_edge,
                            default_total_line=default_total_line,
                            override=tot_override,
                        )
                    )

                for pp in prop_preds:
                    pp_ov_key = f"{sp}:{ev_id}:prop:{normalize_player_name(pp.player_name)}:{pp.prop_type}"
                    candidates.append(
                        self._build_prop_pick(
                            slate_date=slate_date,
                            ev=ev,
                            pp=pp,
                            mkt=mkt,
                            inj_notes=inj_notes,
                            eff_fee=eff_fee,
                            eff_bankroll=eff_bankroll,
                            eff_min_prob=eff_balanced_min_prob,
                            eff_min_edge=eff_min_edge,
                            override=overrides.get(pp_ov_key),
                        )
                    )

        candidates.sort(
            key=lambda x: (
                x["confidence_tier"] != "PASS",
                x["confidence_score"],
                x["net_edge"],
                x["model_prob"],
            ),
            reverse=True,
        )
        self._apply_same_game_caps(candidates, eff_bankroll)
        for c in candidates:
            c["action_plan"] = build_dkex_action_plan(c)

        actionable = [c for c in candidates if c["confidence_tier"] != "PASS"]
        if actionable:
            self.db.save_predictions(actionable)

        return candidates if include_passes else actionable

    @staticmethod
    def _estimate_effective_sigma(gpred: Any, mkt: dict[str, Any]) -> float:
        """
        Combine per-game empirical model error (gpred.prob_sigma), cross-book dispersion,
        and Shin/Power de-vig spread into a unified 1-sigma probability uncertainty band.
        """
        model_se = float(getattr(gpred, "prob_sigma", 0.020) or 0.020)
        book_disp = float(mkt.get("h2h_prob_dispersion") or 0.0)
        devig_sp = float(
            mkt.get("sharp_only_devig_spread")
            or mkt.get("h2h_devig_spread")
            or 0.0
        )
        return round(
            min(0.12, max(0.010, math.sqrt(model_se**2 + (0.5 * book_disp) ** 2 + devig_sp**2))),
            4,
        )

    def _evaluate_contract_with_override(
        self,
        *,
        yes_true_prob: float,
        yes_ask: float,
        no_ask: float,
        eff_fee: float,
        eff_bankroll: float,
        kelly_m: float,
        max_bet_pct: float,
        eff_min_prob: float,
        eff_min_edge: float,
        yes_anchor_prob: float | None,
        no_anchor_prob: float | None = None,
        uncertainty: float,
        clarity: float,
        override: dict[str, Any] | None = None,
        ev_first_mode: bool | None = None,
        max_consensus_divergence: float | None = None,
        max_neg_clv: float | None = None,
        devig_uncertainty: float = 0.0,
        model_error_sigma: float | None = None,
    ) -> ContractEvaluation:
        use_ev_first = (
            self.settings.ev_first_mode if ev_first_mode is None else bool(ev_first_mode)
        )
        if override and override.get("contract_price") is not None:
            ov_px = float(override["contract_price"])
            ov_side_raw = str(override.get("side") or "").upper()
            if ov_side_raw in ("YES", "NO"):
                side_lit: Any = "YES" if ov_side_raw == "YES" else "NO"
                p_side = yes_true_prob if side_lit == "YES" else (1.0 - yes_true_prob)
                if side_lit == "YES":
                    anch_side = yes_anchor_prob
                else:
                    anch_side = (
                        no_anchor_prob
                        if no_anchor_prob is not None
                        else ((1.0 - yes_anchor_prob) if yes_anchor_prob is not None else None)
                    )
                return evaluate_single_side(
                    side=side_lit,
                    side_true_prob=p_side,
                    contract_price=ov_px,
                    fee_per_contract=eff_fee,
                    bankroll=eff_bankroll,
                    kelly_multiplier=kelly_m,
                    max_bet_pct=max_bet_pct,
                    min_win_prob=eff_min_prob,
                    min_net_edge=eff_min_edge,
                    anchor_prob=anch_side,
                    uncertainty=uncertainty,
                    injury_clarity=clarity,
                    ev_first_mode=use_ev_first,
                    max_consensus_divergence=max_consensus_divergence,
                    max_neg_clv=max_neg_clv,
                    devig_uncertainty=devig_uncertainty,
                    model_error_sigma=model_error_sigma,
                )
        best, _, _ = evaluate_two_way_contract(
            yes_true_prob=yes_true_prob,
            yes_ask_price=yes_ask,
            no_ask_price=no_ask,
            fee_per_contract=eff_fee,
            bankroll=eff_bankroll,
            kelly_multiplier=kelly_m,
            max_bet_pct=max_bet_pct,
            min_win_prob=eff_min_prob,
            min_net_edge=eff_min_edge,
            yes_anchor_prob=yes_anchor_prob,
            no_anchor_prob=no_anchor_prob,
            uncertainty=uncertainty,
            injury_clarity=clarity,
            ev_first_mode=use_ev_first,
            max_consensus_divergence=max_consensus_divergence,
            max_neg_clv=max_neg_clv,
            devig_uncertainty=devig_uncertainty,
            model_error_sigma=model_error_sigma,
        )
        return best

    def _live_safety_context(
        self, ev: dict[str, Any], mkt: dict[str, Any], base_clarity: float
    ) -> tuple[bool, bool, float, float, list[str]]:
        """
        Compute (is_live, endgame_locked, kelly_mult, adj_clarity, extra_drivers) for live risk management.
        """
        is_live = ev.get("state") == "IN"
        kelly_mult = self.settings.kelly_fraction * (0.80 if is_live else 1.0)
        clarity = base_clarity
        extra_drivers: list[str] = []

        if not is_live:
            return False, False, kelly_mult, clarity, extra_drivers

        rem_mins = float(ev.get("remaining_minutes", 48.0) or 0.0)
        close_thresh = 8.0 if ev.get("sport") == "NFL" else 6.0
        cur_diff = abs(int(ev.get("home_score", 0) or 0) - int(ev.get("away_score", 0) or 0))
        endgame_locked = rem_mins < 1.5 and cur_diff <= close_thresh
        if endgame_locked:
            extra_drivers.append(
                "Paused for late-game safety because under 90 seconds remain in a one-score game and live prices can swing quickly."
            )

        odds_age = mkt.get("odds_age_seconds")
        if mkt.get("no_live_book_feed"):
            endgame_locked = True
            clarity = min(clarity, 0.55)
            extra_drivers.append(
                "No recent live sportsbook quote is available, so refresh the feed or check the live price on DraftKings."
            )
        elif odds_age is not None and float(odds_age) > 240.0:
            clarity = min(clarity, 0.58)
            if float(odds_age) > 480.0:
                endgame_locked = True
            age_mins = max(1, int(float(odds_age) // 60))
            unit = "minute" if age_mins == 1 else "minutes"
            extra_drivers.append(
                f"Live odds are {age_mins} {unit} old, so refresh the feed or confirm the current price on DraftKings."
            )
        return True, endgame_locked, kelly_mult, clarity, extra_drivers

    @staticmethod
    def _event_live_fields(ev: dict[str, Any], mkt: dict[str, Any]) -> dict[str, Any]:
        is_live = ev.get("state") == "IN"
        score_disp = (
            f"{ev['away_abbr']} {ev.get('away_score', 0)} - {ev['home_abbr']} {ev.get('home_score', 0)}"
            if is_live
            else ""
        )
        moves: list[str] = []
        if mkt.get("spread_move") and abs(float(mkt["spread_move"])) >= 0.5:
            moves.append(
                f"The spread has moved from {mkt['open_home_spread']:+.1f} to {mkt['home_spread']:+.1f}."
            )
        if mkt.get("total_move") and abs(float(mkt["total_move"])) >= 1.0:
            moves.append(
                f"The game total has moved from {mkt['open_total_line']:.1f} to {mkt['total_line']:.1f}."
            )
        return {
            "game_state": "LIVE" if is_live else str(ev.get("state", "PRE")),
            "status_detail": str(ev.get("status_detail", "")),
            "score_display": score_disp,
            "remaining_minutes": _num_or(ev.get("remaining_minutes"), 48.0),
            "line_source": str(mkt.get("line_source", "ESPN/DK")),
            "sharp_reference_tier": str(mkt.get("sharp_reference_tier", "UNKNOWN")),
            "sharp_books_list": list(mkt.get("sharp_books_list") or []),
            "odds_age_seconds": mkt.get("odds_age_seconds"),
            "line_movement": " ".join(moves),
        }

    def _build_game_winner_pick(
        self,
        *,
        slate_date: str,
        ev: dict[str, Any],
        gpred: Any,
        mkt: dict[str, Any],
        inj_notes: str,
        eff_fee: float,
        eff_bankroll: float,
        eff_min_prob: float,
        eff_min_edge: float,
    ) -> dict[str, Any]:
        h, a = gpred.home_team, gpred.away_team
        is_live, locked, kelly_m, clarity, safety_drivers = self._live_safety_context(
            ev, mkt, gpred.injury_clarity
        )
        # Prefer genuine sharp-only consensus (SHARP_BOOK_KEYS) over DK/FD-contaminated average
        has_true_sharp = mkt.get("sharp_reference_tier") == "SHARP"
        sharp_home_p = (
            mkt.get("sharp_only_home_win_prob")
            if has_true_sharp and mkt.get("sharp_only_home_win_prob") is not None
            else mkt.get("sharp_home_win_prob", mkt.get("home_win_prob"))
        )
        cons_yes_anchor = (
            mkt.get("sharp_only_home_win_prob_conservative")
            if has_true_sharp and mkt.get("sharp_only_home_win_prob_conservative") is not None
            else mkt.get("home_win_prob_conservative", sharp_home_p)
        )
        cons_no_anchor = (
            mkt.get("sharp_only_away_win_prob_conservative")
            if has_true_sharp and mkt.get("sharp_only_away_win_prob_conservative") is not None
            else mkt.get(
                "away_win_prob_conservative",
                (1.0 - sharp_home_p) if sharp_home_p is not None else None,
            )
        )
        devig_spread = float(
            mkt.get("sharp_only_devig_spread")
            or mkt.get("h2h_devig_spread")
            or 0.0
        )
        dk_home_p = mkt.get("dk_home_win_prob")
        has_real_book = str(mkt.get("line_source", "")) != "Offline Fallback" and sharp_home_p is not None
        eff_sigma = self._estimate_effective_sigma(gpred, mkt)

        if has_real_book:
            mkt_w = (0.68 if int(mkt.get("books_count", 0) or 0) >= 3 else 0.58) if is_live else 0.60
        else:
            mkt_w = 0.35
        blended_home_p = blend_probabilities(gpred.home_win_prob, sharp_home_p, market_weight=mkt_w)

        ref_home_ask, ref_away_ask = _infer_dkex_ask_pair(
            dk_yes_prob=dk_home_p,
            sharp_yes_prob=sharp_home_p,
            blended_yes_prob=blended_home_p,
            is_live=is_live,
        )

        max_div = (
            self.settings.max_consensus_divergence
            if (has_real_book and self.settings.max_consensus_divergence > 0.0)
            else None
        )
        best, _, _ = evaluate_two_way_contract(
            yes_true_prob=blended_home_p,
            yes_ask_price=ref_home_ask,
            no_ask_price=ref_away_ask,
            fee_per_contract=eff_fee,
            bankroll=eff_bankroll,
            kelly_multiplier=kelly_m,
            max_bet_pct=self.settings.max_single_bet_pct,
            min_win_prob=eff_min_prob,
            min_net_edge=eff_min_edge,
            yes_anchor_prob=cons_yes_anchor,
            no_anchor_prob=cons_no_anchor,
            uncertainty=0.13 if is_live else 0.10,
            injury_clarity=clarity,
            ev_first_mode=self.settings.ev_first_mode,
            max_consensus_divergence=max_div,
            max_neg_clv=0.020 if (has_real_book and has_true_sharp) else None,
            devig_uncertainty=devig_spread,
            model_error_sigma=eff_sigma if has_real_book else None,
        )
        if locked or (is_live and dk_home_p is None and sharp_home_p is None):
            best = _force_pass_evaluation(best)
            if is_live and dk_home_p is None and sharp_home_p is None and not locked:
                safety_drivers = safety_drivers + [
                    "Live sportsbooks have taken this moneyline off the board due to a blowout or suspension, so confirm the price on DraftKings."
                ]
        elif best.divergence_blocked:
            safety_drivers = safety_drivers + [
                f"Paused by consensus-divergence guard (model disagrees with sharp market by {abs(best.consensus_divergence or 0.0)*100:.1f}pp — audit late injury/lineup news before acting)."
            ]
        elif best.clv_guard_blocked:
            safety_drivers = safety_drivers + [
                "Paused by sharp-alignment CLV guard because the all-in contract price is worse than the sharp normalized reference."
            ]
        elif best.error_band_blocked:
            safety_drivers = safety_drivers + [
                f"Paused because the net edge ({best.net_edge*100:.1f}pp) sits inside the model's empirical error band (±{(best.prob_sigma or eff_sigma)*100:.1f}pp)."
            ]

        label = f"{h} to Win (Outright)" if best.side == "YES" else f"{a} to Win (or {h} Win: NO)"
        ml_prefixes: list[str] = []
        if dk_home_p is not None and sharp_home_p is not None and abs(sharp_home_p - dk_home_p) >= 0.03:
            ml_prefixes.append(
                f"DraftKings is lagging the broader market, pricing {h} at a {dk_home_p*100:.1f}% win chance compared to the {sharp_home_p*100:.1f}% consensus."
            )
        drivers = _assemble_game_drivers(
            gpred=gpred,
            market_kind="MONEYLINE",
            picked_side="HOME" if best.side == "YES" else "AWAY",
            side_prob=float(best.model_prob),
            safety_drivers=safety_drivers,
            prefix_drivers=ml_prefixes,
        )

        out = {
            "pick_id": f"{slate_date}:{ev['sport']}:{ev['event_id']}:winner",
            "override_key": None,
            "slate_date": slate_date,
            "sport": ev["sport"],
            "event_id": ev["event_id"],
            "event_name": ev["event_name"],
            "short_name": ev["short_name"],
            "start_time": ev["start_time"],
            "market_type": "Live Moneyline" if is_live else "Moneyline",
            "selection_label": label,
            "contract_question": f"Will {h} defeat {a}?",
            "player_name": None,
            "line_value": None,
            "default_line_value": None,
            "is_custom_line": False,
            "yes_true_prob": round(blended_home_p, 4),
            "recommended_side": best.side,
            "contract_price": best.contract_price,
            "fee_per_contract": best.fee_per_contract,
            "all_in_cost": best.all_in_cost,
            "breakeven_prob": best.breakeven_prob,
            "model_prob": best.model_prob,
            "raw_fundamental_prob": round(
                gpred.home_win_prob if best.side == "YES" else (1.0 - gpred.home_win_prob), 4
            ),
            "market_prob": (
                round(sharp_home_p if best.side == "YES" else (1.0 - sharp_home_p), 4)
                if sharp_home_p is not None
                else None
            ),
            "conservative_prob": best.conservative_prob,
            "net_edge": best.net_edge,
            "ev_per_contract": best.ev_per_contract,
            "roi_pct": best.roi_pct,
            "fair_entry_max_price": best.fair_entry_max_price,
            "fair_midgame_exit_price": best.fair_midgame_exit_price,
            "recommended_contracts": best.recommended_contracts,
            "recommended_outlay": best.recommended_outlay,
            "american_equivalent": best.american_equivalent,
            "confidence_score": best.confidence_score,
            "confidence_tier": best.confidence_tier,
            "consensus_divergence": best.consensus_divergence,
            "divergence_blocked": best.divergence_blocked,
            "clv_guard_blocked": best.clv_guard_blocked,
            "prob_sigma": best.prob_sigma,
            "edge_z_score": best.edge_z_score,
            "error_band_blocked": best.error_band_blocked,
            "ev_first_mode": self.settings.ev_first_mode,
            "drivers": drivers[:4],
            "injury_notes": inj_notes,
        }
        out.update(self._event_live_fields(ev, mkt))
        return out

    def _build_spread_pick(
        self,
        *,
        slate_date: str,
        ev: dict[str, Any],
        gpred: Any,
        mkt: dict[str, Any],
        inj_notes: str,
        eff_fee: float,
        eff_bankroll: float,
        eff_min_prob: float,
        eff_min_edge: float,
        default_spread_line: float | None = None,
        override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        h, a = gpred.home_team, gpred.away_team
        sp_line = float(gpred.spread_line)
        default_sp = (
            float(default_spread_line)
            if default_spread_line is not None
            else round(-gpred.expected_margin * 2.0) / 2.0
        )
        is_custom = override is not None
        override_key = f"{ev['sport']}:{ev['event_id']}:spread"

        is_live, locked, kelly_m, clarity, safety_drivers = self._live_safety_context(
            ev, mkt, gpred.injury_clarity
        )
        mkt_cov = mkt.get("home_cover_prob")
        dk_cov = mkt.get("dk_home_cover_prob")
        has_real_book = str(mkt.get("line_source", "")) != "Offline Fallback" and mkt_cov is not None

        if is_custom and mkt_cov is not None and abs(sp_line - default_sp) >= 0.01:
            reg_mins = 60.0 if ev["sport"] == "NFL" else 48.0
            rem_f = (
                max(0.04, _num_or(ev.get("remaining_minutes"), reg_mins) / reg_mins)
                if is_live
                else 1.0
            )
            sp_scale = (13.0 if ev["sport"] == "NFL" else 12.0) * math.sqrt(rem_f)
            mkt_exp_margin = -default_sp + sp_scale * float(
                norm.ppf(clamp_prob(float(mkt_cov), 0.02))
            )
            mkt_cov = round(
                clamp_prob(float(1.0 - norm.cdf(-sp_line, loc=mkt_exp_margin, scale=sp_scale))),
                4,
            )
            dk_cov = mkt_cov

        mkt_w = (0.68 if is_live else 0.62) if has_real_book else 0.30
        blended_cov = blend_probabilities(gpred.home_cover_prob, mkt_cov, market_weight=mkt_w)

        yes_ask, no_ask = _infer_dkex_ask_pair(
            dk_yes_prob=dk_cov,
            sharp_yes_prob=mkt_cov,
            blended_yes_prob=blended_cov,
            is_live=is_live,
        )

        eff_sigma = self._estimate_effective_sigma(gpred, mkt)
        max_div = (
            self.settings.max_consensus_divergence
            if (has_real_book and self.settings.max_consensus_divergence > 0.0)
            else None
        )
        best = self._evaluate_contract_with_override(
            yes_true_prob=blended_cov,
            yes_ask=yes_ask,
            no_ask=no_ask,
            eff_fee=eff_fee,
            eff_bankroll=eff_bankroll,
            kelly_m=kelly_m,
            max_bet_pct=self.settings.max_single_bet_pct,
            eff_min_prob=eff_min_prob,
            eff_min_edge=eff_min_edge,
            yes_anchor_prob=mkt_cov if mkt_cov is not None else 0.50,
            uncertainty=0.15 if is_live else 0.12,
            clarity=clarity,
            override=override,
            max_consensus_divergence=max_div,
            model_error_sigma=eff_sigma if has_real_book else None,
        )
        if locked or (is_live and mkt_cov is None and dk_cov is None and not is_custom):
            best = _force_pass_evaluation(best)
            if is_live and mkt_cov is None and dk_cov is None and not locked:
                safety_drivers = safety_drivers + [
                    "Live sportsbooks have taken this spread off the board, so confirm the current price on DraftKings."
                ]
        elif best.divergence_blocked:
            safety_drivers = safety_drivers + [
                f"Paused by consensus-divergence guard (model disagrees with market by {abs(best.consensus_divergence or 0.0)*100:.1f}pp — audit late news before acting)."
            ]
        elif best.error_band_blocked:
            safety_drivers = safety_drivers + [
                f"Paused because the net edge ({best.net_edge*100:.1f}pp) sits inside the model's empirical error band (±{(best.prob_sigma or eff_sigma)*100:.1f}pp)."
            ]

        home_fmt = f"{sp_line:+.1f}"
        away_fmt = f"{-sp_line:+.1f}"
        label = (
            f"{h} {home_fmt} Cover"
            if best.side == "YES"
            else f"{a} {away_fmt} Cover ({h} {home_fmt}: NO)"
        )

        sp_prefixes: list[str] = []
        sharp_sp = mkt.get("sharp_home_spread")
        if sharp_sp is not None and abs(float(sharp_sp) - sp_line) >= 0.5:
            sp_prefixes.append(
                f"DraftKings is offering an off-market spread of {h} {sp_line:+.1f}, compared to the {float(sharp_sp):+.1f} market consensus."
            )
        drivers = _assemble_game_drivers(
            gpred=gpred,
            market_kind="SPREAD",
            picked_side="HOME" if best.side == "YES" else "AWAY",
            side_prob=float(best.model_prob),
            safety_drivers=safety_drivers,
            prefix_drivers=sp_prefixes,
            home_spread_line=sp_line,
        )

        live_fields = self._event_live_fields(ev, mkt)
        if is_custom:
            live_fields["line_source"] = "Custom Live Line" if is_live else "Custom Line"

        out = {
            "pick_id": f"{slate_date}:{ev['sport']}:{ev['event_id']}:spread",
            "override_key": override_key,
            "slate_date": slate_date,
            "sport": ev["sport"],
            "event_id": ev["event_id"],
            "event_name": ev["event_name"],
            "short_name": ev["short_name"],
            "start_time": ev["start_time"],
            "market_type": "Live Spread" if is_live else "Spread",
            "selection_label": label,
            "contract_question": f"Will {h} cover {home_fmt}?",
            "player_name": None,
            "line_value": sp_line,
            "default_line_value": default_sp,
            "is_custom_line": is_custom,
            "yes_true_prob": round(blended_cov, 4),
            "recommended_side": best.side,
            "contract_price": best.contract_price,
            "fee_per_contract": best.fee_per_contract,
            "all_in_cost": best.all_in_cost,
            "breakeven_prob": best.breakeven_prob,
            "model_prob": best.model_prob,
            "raw_fundamental_prob": round(
                gpred.home_cover_prob if best.side == "YES" else (1.0 - gpred.home_cover_prob), 4
            ),
            "market_prob": (
                round(mkt_cov if best.side == "YES" else (1.0 - mkt_cov), 4)
                if mkt_cov is not None
                else 0.50
            ),
            "conservative_prob": best.conservative_prob,
            "net_edge": best.net_edge,
            "ev_per_contract": best.ev_per_contract,
            "roi_pct": best.roi_pct,
            "fair_entry_max_price": best.fair_entry_max_price,
            "fair_midgame_exit_price": best.fair_midgame_exit_price,
            "recommended_contracts": best.recommended_contracts,
            "recommended_outlay": best.recommended_outlay,
            "american_equivalent": best.american_equivalent,
            "confidence_score": best.confidence_score,
            "confidence_tier": best.confidence_tier,
            "prob_sigma": best.prob_sigma,
            "edge_z_score": best.edge_z_score,
            "error_band_blocked": best.error_band_blocked,
            "drivers": drivers[:4],
            "injury_notes": inj_notes,
        }
        out.update(live_fields)
        return out

    def _build_total_pick(
        self,
        *,
        slate_date: str,
        ev: dict[str, Any],
        gpred: Any,
        mkt: dict[str, Any],
        inj_notes: str,
        eff_fee: float,
        eff_bankroll: float,
        eff_min_prob: float,
        eff_min_edge: float,
        default_total_line: float | None = None,
        override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tot_line = float(gpred.total_line)
        default_tot = (
            float(default_total_line)
            if default_total_line is not None
            else round(gpred.expected_total * 2.0) / 2.0
        )
        is_custom = override is not None
        override_key = f"{ev['sport']}:{ev['event_id']}:total"

        is_live, locked, kelly_m, clarity, safety_drivers = self._live_safety_context(
            ev, mkt, gpred.injury_clarity
        )
        mkt_over = mkt.get("over_prob")
        dk_over = mkt.get("dk_over_prob")
        has_real_book = str(mkt.get("line_source", "")) != "Offline Fallback" and mkt_over is not None

        if is_custom and mkt_over is not None and abs(tot_line - default_tot) >= 0.01:
            reg_mins = 60.0 if ev["sport"] == "NFL" else 48.0
            rem_f = (
                max(0.04, _num_or(ev.get("remaining_minutes"), reg_mins) / reg_mins)
                if is_live
                else 1.0
            )
            tot_scale = (11.5 if ev["sport"] == "NFL" else 14.5) * math.sqrt(rem_f)
            mkt_exp_total = default_tot + tot_scale * float(
                norm.ppf(clamp_prob(float(mkt_over), 0.02))
            )
            mkt_over = round(
                clamp_prob(float(1.0 - norm.cdf(tot_line, loc=mkt_exp_total, scale=tot_scale))),
                4,
            )
            dk_over = mkt_over

        if has_real_book:
            if (
                not is_live
                and str(ev.get("sport", "")).upper() == "NFL"
                and getattr(gpred, "weather_underpriced_under", False)
                and float(gpred.over_prob) < 0.50
            ):
                # 25-year study: books price only ~1/5th of rain/extreme-weather scoring drops
                mkt_w = 0.48
            else:
                mkt_w = 0.68 if is_live else 0.62
        else:
            mkt_w = 0.30
        blended_over = blend_probabilities(gpred.over_prob, mkt_over, market_weight=mkt_w)

        yes_ask, no_ask = _infer_dkex_ask_pair(
            dk_yes_prob=dk_over,
            sharp_yes_prob=mkt_over,
            blended_yes_prob=blended_over,
            is_live=is_live,
        )

        eff_sigma = self._estimate_effective_sigma(gpred, mkt)
        max_div = (
            self.settings.max_consensus_divergence
            if (has_real_book and self.settings.max_consensus_divergence > 0.0)
            else None
        )
        best = self._evaluate_contract_with_override(
            yes_true_prob=blended_over,
            yes_ask=yes_ask,
            no_ask=no_ask,
            eff_fee=eff_fee,
            eff_bankroll=eff_bankroll,
            kelly_m=kelly_m,
            max_bet_pct=self.settings.max_single_bet_pct,
            eff_min_prob=eff_min_prob,
            eff_min_edge=eff_min_edge,
            yes_anchor_prob=mkt_over if mkt_over is not None else 0.50,
            uncertainty=0.15 if is_live else 0.12,
            clarity=clarity,
            override=override,
            max_consensus_divergence=max_div,
            model_error_sigma=eff_sigma if has_real_book else None,
        )
        if locked or (is_live and mkt_over is None and dk_over is None and not is_custom):
            best = _force_pass_evaluation(best)
            if is_live and mkt_over is None and dk_over is None and not locked:
                safety_drivers = safety_drivers + [
                    "Live sportsbooks have taken this game total off the board, so confirm the current price on DraftKings."
                ]
        elif best.divergence_blocked:
            safety_drivers = safety_drivers + [
                f"Paused by consensus-divergence guard (model disagrees with market by {abs(best.consensus_divergence or 0.0)*100:.1f}pp — audit late news before acting)."
            ]
        elif best.error_band_blocked:
            safety_drivers = safety_drivers + [
                f"Paused because the net edge ({best.net_edge*100:.1f}pp) sits inside the model's empirical error band (±{(best.prob_sigma or eff_sigma)*100:.1f}pp)."
            ]

        label = (
            f"Over {tot_line:.1f} Total Points"
            if best.side == "YES"
            else f"Under {tot_line:.1f} Total Points (Over: NO)"
        )

        tot_prefixes: list[str] = []
        sharp_tot = mkt.get("sharp_total_line")
        if sharp_tot is not None and abs(float(sharp_tot) - tot_line) >= 1.0:
            tot_prefixes.append(
                f"DraftKings is offering an off-market total of {tot_line:.1f} points, compared to the {float(sharp_tot):.1f} market consensus."
            )
        drivers = _assemble_game_drivers(
            gpred=gpred,
            market_kind="TOTAL",
            picked_side="OVER" if best.side == "YES" else "UNDER",
            side_prob=float(best.model_prob),
            safety_drivers=safety_drivers,
            prefix_drivers=tot_prefixes,
            total_line=tot_line,
        )

        live_fields = self._event_live_fields(ev, mkt)
        if is_custom:
            live_fields["line_source"] = "Custom Live Line" if is_live else "Custom Line"

        out = {
            "pick_id": f"{slate_date}:{ev['sport']}:{ev['event_id']}:total",
            "override_key": override_key,
            "slate_date": slate_date,
            "sport": ev["sport"],
            "event_id": ev["event_id"],
            "event_name": ev["event_name"],
            "short_name": ev["short_name"],
            "start_time": ev["start_time"],
            "market_type": "Live Total" if is_live else "Total",
            "selection_label": label,
            "contract_question": f"Will combined score go Over {tot_line:.1f}?",
            "player_name": None,
            "line_value": tot_line,
            "default_line_value": default_tot,
            "is_custom_line": is_custom,
            "yes_true_prob": round(blended_over, 4),
            "recommended_side": best.side,
            "contract_price": best.contract_price,
            "fee_per_contract": best.fee_per_contract,
            "all_in_cost": best.all_in_cost,
            "breakeven_prob": best.breakeven_prob,
            "model_prob": best.model_prob,
            "raw_fundamental_prob": round(
                gpred.over_prob if best.side == "YES" else (1.0 - gpred.over_prob), 4
            ),
            "market_prob": (
                round(mkt_over if best.side == "YES" else (1.0 - mkt_over), 4)
                if mkt_over is not None
                else 0.50
            ),
            "conservative_prob": best.conservative_prob,
            "net_edge": best.net_edge,
            "ev_per_contract": best.ev_per_contract,
            "roi_pct": best.roi_pct,
            "fair_entry_max_price": best.fair_entry_max_price,
            "fair_midgame_exit_price": best.fair_midgame_exit_price,
            "recommended_contracts": best.recommended_contracts,
            "recommended_outlay": best.recommended_outlay,
            "american_equivalent": best.american_equivalent,
            "confidence_score": best.confidence_score,
            "confidence_tier": best.confidence_tier,
            "prob_sigma": best.prob_sigma,
            "edge_z_score": best.edge_z_score,
            "error_band_blocked": best.error_band_blocked,
            "drivers": drivers[:4],
            "injury_notes": inj_notes,
        }
        out.update(live_fields)
        return out

    def _build_prop_pick(
        self,
        *,
        slate_date: str,
        ev: dict[str, Any],
        pp: Any,
        mkt: dict[str, Any],
        inj_notes: str,
        eff_fee: float,
        eff_bankroll: float,
        eff_min_prob: float,
        eff_min_edge: float,
        override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        is_live, locked, kelly_m, clarity, safety_drivers = self._live_safety_context(
            ev, mkt, pp.injury_clarity
        )
        prop_src = str(getattr(pp, "line_source", "Model Ref Line"))
        is_custom = bool(getattr(pp, "is_custom_line", False) or override is not None)
        default_ln = getattr(pp, "default_line_value", None)
        if default_ln is None:
            default_ln = float(pp.line_value)
        override_key = (
            f"{ev['sport']}:{ev['event_id']}:prop:"
            f"{normalize_player_name(pp.player_name)}:{pp.prop_type}"
        )

        has_real_prop_book = prop_src not in (
            "Model Ref Line",
            "Live Est Line",
            "Custom Line",
            "Custom Live Line",
        )
        prop_mkt_w = 0.58 if has_real_prop_book else 0.40
        blended_over = (
            blend_probabilities(pp.over_prob, pp.market_over_prob, market_weight=prop_mkt_w)
            if pp.market_over_prob is not None
            else pp.over_prob
        )

        if pp.dk_over_prob is not None or pp.market_over_prob is not None:
            yes_ask, no_ask = _infer_dkex_ask_pair(
                dk_yes_prob=pp.dk_over_prob,
                sharp_yes_prob=pp.market_over_prob,
                blended_yes_prob=blended_over,
                is_live=is_live,
            )
        else:
            yes_ask = 0.53 if is_live else 0.52
            no_ask = 0.53 if is_live else 0.52

        prop_uncert = (
            (0.19 if is_live else 0.15)
            if has_real_prop_book
            else (0.21 if is_live else 0.17)
        )

        best = self._evaluate_contract_with_override(
            yes_true_prob=blended_over,
            yes_ask=yes_ask,
            no_ask=no_ask,
            eff_fee=eff_fee,
            eff_bankroll=eff_bankroll,
            kelly_m=kelly_m,
            max_bet_pct=min(0.03, self.settings.max_single_bet_pct),
            eff_min_prob=eff_min_prob,
            eff_min_edge=eff_min_edge,
            yes_anchor_prob=pp.market_over_prob if pp.market_over_prob is not None else 0.50,
            uncertainty=prop_uncert,
            clarity=clarity,
            override=override,
        )
        if locked:
            best = _force_pass_evaluation(best)

        label = (
            f"{pp.player_name} ({pp.team}) Over {pp.line_value:.1f} {pp.prop_label}"
            if best.side == "YES"
            else f"{pp.player_name} ({pp.team}) Under {pp.line_value:.1f} {pp.prop_label} (Over: NO)"
        )
        slug = pp.player_name.lower().replace(" ", "_")

        live_fields = self._event_live_fields(ev, mkt)
        live_fields["line_source"] = getattr(pp, "line_source", live_fields["line_source"])

        out = {
            "pick_id": f"{slate_date}:{ev['sport']}:{ev['event_id']}:prop:{slug}:{pp.prop_type}",
            "override_key": override_key,
            "slate_date": slate_date,
            "sport": ev["sport"],
            "event_id": ev["event_id"],
            "event_name": ev["event_name"],
            "short_name": ev["short_name"],
            "start_time": ev["start_time"],
            "market_type": f"{'Live ' if is_live else ''}Prop: {pp.prop_label}",
            "selection_label": label,
            "contract_question": f"Will {pp.player_name} record Over {pp.line_value:.1f} {pp.prop_label}?",
            "player_name": pp.player_name,
            "line_value": pp.line_value,
            "default_line_value": float(default_ln),
            "is_custom_line": is_custom,
            "current_stat": getattr(pp, "current_stat", 0.0),
            "yes_true_prob": round(blended_over, 4),
            "recommended_side": best.side,
            "contract_price": best.contract_price,
            "fee_per_contract": best.fee_per_contract,
            "all_in_cost": best.all_in_cost,
            "breakeven_prob": best.breakeven_prob,
            "model_prob": best.model_prob,
            "raw_fundamental_prob": pp.over_prob if best.side == "YES" else pp.under_prob,
            "market_prob": (
                round(pp.market_over_prob if best.side == "YES" else (1.0 - pp.market_over_prob), 4)
                if pp.market_over_prob is not None
                else 0.50
            ),
            "conservative_prob": best.conservative_prob,
            "net_edge": best.net_edge,
            "ev_per_contract": best.ev_per_contract,
            "roi_pct": best.roi_pct,
            "fair_entry_max_price": best.fair_entry_max_price,
            "fair_midgame_exit_price": best.fair_midgame_exit_price,
            "recommended_contracts": best.recommended_contracts,
            "recommended_outlay": best.recommended_outlay,
            "american_equivalent": best.american_equivalent,
            "confidence_score": best.confidence_score,
            "confidence_tier": best.confidence_tier,
            "drivers": _assemble_prop_drivers(
                pp=pp,
                side="OVER" if best.side == "YES" else "UNDER",
                line_val=float(pp.line_value),
                side_prob=float(best.model_prob),
                line_source=prop_src,
                safety_drivers=safety_drivers,
            ),
            "injury_notes": inj_notes,
        }
        out.update(live_fields)
        return out

    def evaluate_open_positions(self, fresh: bool = False) -> list[dict[str, Any]]:
        """
        Mark OPEN Trade Ledger positions to live in-play / current model probabilities and emit
        actionable HOLD TO $1.00 vs TAKE PROFIT vs HEDGE guidance.
        """
        open_trades = [t for t in self.db.list_trades() if t.get("status") == "OPEN"]
        if not open_trades:
            return []

        open_sports = {str(t.get("sport") or "").upper() for t in open_trades}
        sport_arg = (
            next(iter(open_sports)).lower()
            if len(open_sports) == 1 and open_sports <= {"NFL", "NBA"}
            else "all"
        )
        game_markets = {"moneyline", "spread", "total"}
        only_game_markets = all(
            str(t.get("market_type") or "").replace("Live ", "").strip().lower() in game_markets
            for t in open_trades
        )
        all_candidates = self.generate_picks(
            sport=sport_arg,
            market_filter="game" if only_game_markets else "all",
            mode="all",
            include_passes=True,
            fresh=fresh,
        )
        results: list[dict[str, Any]] = []
        exit_fee = self.settings.default_fee_dollars

        for trade in open_trades:
            sel_low = str(trade["selection_label"]).lower()
            ev_low = str(trade["event_name"]).lower()
            trade_mkt = str(trade["market_type"]).replace("Live ", "").lower()
            same_sport = [c for c in all_candidates if c["sport"] == trade["sport"]]
            matched = next(
                (c for c in same_sport if c["selection_label"].lower() == sel_low),
                None,
            )
            if matched is None:
                matched = next(
                    (
                        c
                        for c in same_sport
                        if c["short_name"].lower() in ev_low
                        and c["market_type"].replace("Live ", "").lower() == trade_mkt
                        # Player props: never mark a position to a different player's prop
                        and (
                            not c.get("player_name")
                            or str(c["player_name"]).lower() in sel_low
                        )
                    ),
                    None,
                )
            if matched is None:
                results.append(
                    {
                        **trade,
                        "live_model_prob": trade["model_prob"],
                        "game_state": "UNKNOWN",
                        "score_display": "",
                        "breakeven_cashout_bid": round(min(0.99, trade["model_prob"] + exit_fee), 3),
                        "live_signal": "HOLD TO $1.00",
                    }
                )
                continue

            yes_p = float(matched["yes_true_prob"])
            bet_fmt = str(trade.get("bet_format") or "CONTRACT").upper()
            side_u = str(trade["side"]).upper()

            if bet_fmt == "SPORTSBOOK":
                is_yes_like = side_u in ("YES", "HOME", "OVER")
                live_side_p = yes_p if is_yes_like else (1.0 - yes_p)
                am_entry = int(trade.get("odds_american") or -110)
                dec_entry = american_to_decimal(am_entry)
                # Opposing odds required to lock risk-free hedge: 1/dec_entry + 1/dec_opp < 1
                inv_rem = max(0.02, 1.0 - (1.0 / dec_entry))
                be_hedge_am = decimal_to_american(1.0 / inv_rem)
                if live_side_p >= 0.72:
                    signal = f"IN PROFIT ({live_side_p*100:.0f}% win) — Hedge opp at {format_american(be_hedge_am)}+ to lock profit"
                elif live_side_p <= 0.35:
                    signal = f"EDGE REVERSED ({live_side_p*100:.0f}% win) — Hold unless cashout > EV"
                else:
                    signal = f"HOLD ({live_side_p*100:.0f}% live win · Hedge opp @ {format_american(be_hedge_am)}+)"
                be_bid = round(live_side_p, 3)
            else:
                live_side_p = yes_p if side_u == "YES" else (1.0 - yes_p)
                be_bid = round(min(0.99, live_side_p + exit_fee), 3)
                drivers_txt = " ".join(matched.get("drivers", [])).lower()

                if "blowout" in drivers_txt and live_side_p >= 0.72 and side_u == "YES":
                    signal = f"CONSIDER CASH OUT IF BID >= {int(round((live_side_p - 0.03)*100))}¢ (Blowout Bench Risk)"
                elif live_side_p <= 0.35:
                    signal = f"EDGE REVERSED ({live_side_p*100:.0f}% win) — Cut Only If Bid > {int(round(be_bid*100))}¢"
                else:
                    signal = f"HOLD TO $1.00 (Sell Only If Live Bid >= {int(round(be_bid*100))}¢)"

            results.append(
                {
                    **trade,
                    "live_model_prob": round(live_side_p, 4),
                    "game_state": matched.get("game_state", "PRE"),
                    "status_detail": matched.get("status_detail", ""),
                    "score_display": matched.get("score_display", ""),
                    "breakeven_cashout_bid": be_bid,
                    "live_signal": signal,
                }
            )
        return results

    def _apply_same_game_caps(self, picks: list[dict[str, Any]], bankroll: float) -> None:
        max_game_dollars = max(
            bankroll * self.settings.max_same_game_pct,
            min(bankroll * 0.16, 3.00),
        )

        # Include already-open ledger positions so same-game risk cannot silently stack across sessions
        open_trades: list[dict[str, Any]] = []
        try:
            open_trades = [t for t in self.db.list_trades() if str(t.get("status", "")).upper() == "OPEN"]
        except Exception:
            open_trades = []

        by_event: dict[str, list[dict[str, Any]]] = {}
        for p in picks:
            if p["confidence_tier"] == "PASS" or p["recommended_contracts"] <= 0:
                continue
            by_event.setdefault(str(p["event_id"]), []).append(p)

        for ev_id, ev_picks in by_event.items():
            sample = ev_picks[0]
            ev_name_low = str(sample.get("event_name") or "").strip().lower()
            short_low = str(sample.get("short_name") or "").strip().lower()

            open_legs: list[ParlayLeg] = []
            open_outlays: list[float] = []
            for tr in open_trades:
                tr_eid = str(tr.get("event_id") or "").strip()
                tr_ename = str(tr.get("event_name") or "").strip().lower()
                matched = (
                    (tr_eid and tr_eid == ev_id)
                    or (ev_name_low and tr_ename == ev_name_low)
                    or (short_low and (tr_ename == short_low or short_low in tr_ename))
                )
                if not matched:
                    continue
                open_legs.append(
                    ParlayLeg(
                        leg_id=f"open:{tr['id']}",
                        sport=str(tr.get("sport") or sample.get("sport") or ""),
                        event_id=ev_id,
                        event_name=str(tr.get("event_name") or sample.get("event_name") or ""),
                        short_name=str(sample.get("short_name") or ""),
                        market_type=str(tr.get("market_type") or ""),
                        selection_label=str(tr.get("selection_label") or ""),
                        side=str(tr.get("side") or "YES"),
                        model_prob=float(tr.get("model_prob") or 0.50),
                    )
                )
                open_outlays.append(max(0.0, float(tr.get("total_cost") or 0.0)))

            cand_legs = [
                ParlayLeg(
                    leg_id=str(p.get("pick_id") or f"cand:{idx}"),
                    sport=str(p.get("sport") or ""),
                    event_id=ev_id,
                    event_name=str(p.get("event_name") or ""),
                    short_name=str(p.get("short_name") or ""),
                    market_type=str(p.get("market_type") or ""),
                    selection_label=str(p.get("selection_label") or ""),
                    side=str(p.get("recommended_side") or "YES"),
                    model_prob=float(p.get("model_prob") or 0.50),
                    player_name=p.get("player_name"),
                    line_value=p.get("line_value"),
                )
                for idx, p in enumerate(ev_picks)
            ]
            raw_outlays = [float(p["recommended_outlay"]) for p in ev_picks]

            scale, diag = compute_correlated_same_game_scales(
                cand_legs,
                raw_outlays,
                max_game_dollars,
                existing_open_legs=open_legs,
                existing_open_outlays=open_outlays,
            )

            if scale < 0.999:
                for p in ev_picks:
                    cost_per = float(p["all_in_cost"])
                    scaled_dollars = float(p["recommended_outlay"]) * scale
                    allowed_contracts = int(math.floor(scaled_dollars / cost_per)) if cost_per > 0 else 0
                    p["recommended_contracts"] = allowed_contracts
                    p["recommended_outlay"] = round(allowed_contracts * cost_per, 2)
                    p["same_game_corr_scale"] = diag["scale_factor"]
                    if allowed_contracts == 0:
                        p["confidence_tier"] = "PASS"
                        note = (
                            f"Skipped to stay within the correlation-adjusted same-game risk limit "
                            f"(open ledger exposure ${diag['open_ledger_outlay']:.2f}, max ρ={diag['max_pair_correlation']:.2f})."
                            if diag["open_ledger_outlay"] > 0
                            else f"Skipped to stay within the correlation-adjusted same-game risk limit (max ρ={diag['max_pair_correlation']:.2f})."
                        )
                        p["drivers"] = [note] + p["drivers"][:3]
            else:
                for p in ev_picks:
                    p["same_game_corr_scale"] = 1.0

    @staticmethod
    def _format_injury_summary(
        injuries: dict[str, list[dict[str, Any]]], home_abbr: str, away_abbr: str
    ) -> str:
        notes = []
        for t in (away_abbr, home_abbr):
            important = []
            for i in injuries.get(t, []):
                cls_st = classify_injury_status(i)
                if cls_st in ("OUT", "DOUBTFUL", "QUESTIONABLE"):
                    raw_st = str(i.get("status", "") or "").strip()
                    lbl = "Out" if (cls_st == "OUT" and "out" not in raw_st.lower() and "injured reserve" not in raw_st.lower() and "suspen" not in raw_st.lower()) else (raw_st or cls_st.title())
                    important.append(f"{i['player_name']} ({lbl})")
                if len(important) >= 3:
                    break
            if important:
                notes.append(f"{t}: {', '.join(important)}")
        return " | ".join(notes)

    def reevaluate_custom_price(
        self,
        *,
        yes_true_prob: float,
        side: str,
        contract_price: float,
        fee_per_contract: float,
        bankroll: float,
        min_win_prob: float | None = None,
        min_net_edge: float | None = None,
        is_live: bool = False,
        ev_first_mode: bool | None = None,
    ) -> dict[str, Any]:
        side_u = "YES" if side.upper() == "YES" else "NO"
        p_side = yes_true_prob if side_u == "YES" else (1.0 - yes_true_prob)
        res = evaluate_single_side(
            side=side_u,
            side_true_prob=p_side,
            contract_price=contract_price,
            fee_per_contract=fee_per_contract,
            bankroll=bankroll,
            kelly_multiplier=self.settings.kelly_fraction * (0.80 if is_live else 1.0),
            max_bet_pct=self.settings.max_single_bet_pct,
            min_win_prob=min_win_prob if min_win_prob is not None else self.settings.min_win_prob,
            min_net_edge=min_net_edge if min_net_edge is not None else self.settings.min_net_edge,
            uncertainty=0.15 if is_live else 0.12,
            ev_first_mode=(
                self.settings.ev_first_mode if ev_first_mode is None else bool(ev_first_mode)
            ),
        )
        out = res.to_dict()
        out["action_plan"] = build_dkex_action_plan(out)
        return out

    def apply_line_override(
        self,
        *,
        override_key: str,
        sport: str,
        event_id: str,
        pick_id: str = "",
        target_date: str | None = None,
        line_value: float | None = None,
        contract_price: float | None = None,
        side: str | None = None,
        reset: bool = False,
        fee_per_contract: float | None = None,
        bankroll: float | None = None,
        min_win_prob: float | None = None,
        min_net_edge: float | None = None,
        live_props: bool = True,
    ) -> dict[str, Any]:
        """
        Persist or clear a custom line override in SQLite and immediately recompute
        the updated market card using cached slate feeds.
        """
        if reset:
            self.db.delete_line_override(override_key)
        else:
            if line_value is None:
                raise ValueError("line_value is required unless reset=True.")
            self.db.set_line_override(
                override_key=override_key,
                line_value=float(line_value),
                contract_price=contract_price,
                side=side,
            )

        candidates = self.generate_picks(
            sport=sport,
            market_filter="all",
            mode="all",
            target_date=target_date,
            min_win_prob=min_win_prob,
            min_net_edge=min_net_edge,
            fee_per_contract=fee_per_contract,
            bankroll=bankroll,
            include_passes=True,
            fresh=False,
            live_props=live_props,
            event_id_filter=str(event_id),
        )
        matched = next(
            (
                c
                for c in candidates
                if c.get("override_key") == override_key
                or (pick_id and c.get("pick_id") == pick_id)
            ),
            None,
        )
        if matched is None:
            raise KeyError(f"Market not found for override_key={override_key}")
        return matched

    # =========================================================================
    # Traditional Sportsbooks (DraftKings & FanDuel) Slate & Strategy Engine
    # =========================================================================

    def _sb_spread_cover_prob(self, sport: str, gpred: Any, home_spread: float, is_live: bool, rem_mins: float) -> float:
        if sport == "NFL" and self.nfl_model is not None:
            scale_ov = (
                max(2.4, self.nfl_model.residual_std * math.sqrt(max(0.03, rem_mins / 60.0)))
                if is_live
                else None
            )
            return float(
                self.nfl_model._spread_cover_probability(
                    gpred.expected_margin, home_spread, scale_override=scale_ov
                )
            )
        scale = (self.nba_model.margin_scale * 0.92) if self.nba_model is not None else 11.8
        if is_live:
            scale = max(2.3, scale * math.sqrt(max(0.025, rem_mins / 48.0)))
        return clamp_prob(float(1.0 - student_t.cdf(-home_spread, df=12, loc=gpred.expected_margin, scale=scale)))

    def _sb_total_over_prob(self, sport: str, gpred: Any, total_line: float, is_live: bool, rem_mins: float) -> float:
        if sport == "NFL":
            base_s = self.nfl_model.total_std if self.nfl_model is not None else 9.8
            scale = max(2.8, base_s * math.sqrt(max(0.03, rem_mins / 60.0))) if is_live else base_s
            return clamp_prob(float(1.0 - norm.cdf(total_line, loc=gpred.expected_total, scale=scale)))
        base_s = (self.nba_model.total_scale * 0.93) if self.nba_model is not None else 14.1
        scale = max(2.8, base_s * math.sqrt(max(0.025, rem_mins / 48.0))) if is_live else base_s
        return clamp_prob(float(1.0 - student_t.cdf(total_line, df=14, loc=gpred.expected_total, scale=scale)))

    def _sb_margin_interval_probs(
        self, sport: str, gpred: Any, lo_margin: float, hi_margin: float, is_live: bool, rem_mins: float
    ) -> tuple[float, float, float]:
        # Empirical NFL key-number frequency anchors (3: ~14.5%, 7: ~9.2%, 6: ~5.8%, 10: ~5.5%, 4: ~4.9%, 14: ~4.3%)
        nfl_key_base = {3: 0.145, 7: 0.092, 6: 0.058, 10: 0.055, 4: 0.049, 14: 0.043, 1: 0.042, 2: 0.036}

        def _pmf(k: int) -> float:
            if sport == "NFL":
                base_s = self.nfl_model.residual_std if self.nfl_model is not None else 13.1
                scale = max(2.4, base_s * math.sqrt(max(0.03, rem_mins / 60.0))) if is_live else base_s
                g_k = float(
                    norm.cdf(k + 0.5, loc=gpred.expected_margin, scale=scale)
                    - norm.cdf(k - 0.5, loc=gpred.expected_margin, scale=scale)
                )
                abs_k = abs(k)
                if not is_live and abs_k in nfl_key_base:
                    g_pos = float(
                        norm.cdf(abs_k + 0.5, loc=gpred.expected_margin, scale=scale)
                        - norm.cdf(abs_k - 0.5, loc=gpred.expected_margin, scale=scale)
                    )
                    g_neg = float(
                        norm.cdf(-abs_k + 0.5, loc=gpred.expected_margin, scale=scale)
                        - norm.cdf(-abs_k - 0.5, loc=gpred.expected_margin, scale=scale)
                    )
                    share = (g_pos if k > 0 else g_neg) / max(1e-6, g_pos + g_neg)
                    return max(0.0, 0.70 * (nfl_key_base[abs_k] * share) + 0.30 * g_k)
                return max(0.0, g_k)
            base_s = (self.nba_model.margin_scale * 0.92) if self.nba_model is not None else 11.8
            scale = max(2.3, base_s * math.sqrt(max(0.025, rem_mins / 48.0))) if is_live else base_s
            return max(
                0.0,
                float(
                    student_t.cdf(k + 0.5, df=12, loc=gpred.expected_margin, scale=scale)
                    - student_t.cdf(k - 0.5, df=12, loc=gpred.expected_margin, scale=scale)
                ),
            )

        p_lo = _pmf(int(round(lo_margin))) if abs(lo_margin - round(lo_margin)) < 1e-6 else 0.0
        p_hi = _pmf(int(round(hi_margin))) if abs(hi_margin - round(hi_margin)) < 1e-6 else 0.0
        k_s = int(math.floor(lo_margin)) + 1
        k_e = int(math.ceil(hi_margin)) - 1
        p_in = sum(_pmf(k) for k in range(k_s, k_e + 1)) if k_e >= k_s else 0.0
        return max(0.0, min(0.60, p_in)), max(0.0, min(0.35, p_lo)), max(0.0, min(0.35, p_hi))

    def _sb_total_interval_probs(
        self, sport: str, gpred: Any, lo_line: float, hi_line: float, is_live: bool, rem_mins: float
    ) -> tuple[float, float, float]:
        def _pmf(k: int) -> float:
            if sport == "NFL":
                base_s = self.nfl_model.total_std if self.nfl_model is not None else 9.8
                scale = max(2.8, base_s * math.sqrt(max(0.03, rem_mins / 60.0))) if is_live else base_s
                return max(
                    0.0,
                    float(
                        norm.cdf(k + 0.5, loc=gpred.expected_total, scale=scale)
                        - norm.cdf(k - 0.5, loc=gpred.expected_total, scale=scale)
                    ),
                )
            base_s = (self.nba_model.total_scale * 0.93) if self.nba_model is not None else 14.1
            scale = max(2.8, base_s * math.sqrt(max(0.025, rem_mins / 48.0))) if is_live else base_s
            return max(
                0.0,
                float(
                    student_t.cdf(k + 0.5, df=14, loc=gpred.expected_total, scale=scale)
                    - student_t.cdf(k - 0.5, df=14, loc=gpred.expected_total, scale=scale)
                ),
            )

        p_lo = _pmf(int(round(lo_line))) if abs(lo_line - round(lo_line)) < 1e-6 else 0.0
        p_hi = _pmf(int(round(hi_line))) if abs(hi_line - round(hi_line)) < 1e-6 else 0.0
        k_s = int(math.floor(lo_line)) + 1
        k_e = int(math.ceil(hi_line)) - 1
        p_in = sum(_pmf(k) for k in range(k_s, k_e + 1)) if k_e >= k_s else 0.0
        return max(0.0, min(0.60, p_in)), max(0.0, min(0.35, p_lo)), max(0.0, min(0.35, p_hi))

    @staticmethod
    def _sb_prop_interval_probs(pp: Any, lo_line: float, hi_line: float) -> tuple[float, float, float]:
        def _pmf(k: int) -> float:
            p_gt_prev = prop_over_prob_for_line(pp.sport, pp.prop_type, pp.projected_mean, pp.projected_std, k - 0.5)
            p_gt_curr = prop_over_prob_for_line(pp.sport, pp.prop_type, pp.projected_mean, pp.projected_std, k + 0.5)
            return max(0.0, p_gt_prev - p_gt_curr)

        p_lo = _pmf(int(round(lo_line))) if abs(lo_line - round(lo_line)) < 1e-6 else 0.0
        p_hi = _pmf(int(round(hi_line))) if abs(hi_line - round(hi_line)) < 1e-6 else 0.0
        k_s = int(math.floor(lo_line)) + 1
        k_e = int(math.ceil(hi_line)) - 1
        p_in = sum(_pmf(k) for k in range(k_s, k_e + 1)) if k_e >= k_s else 0.0
        return max(0.0, min(0.60, p_in)), max(0.0, min(0.35, p_lo)), max(0.0, min(0.35, p_hi))

    def generate_sportsbook_slate(
        self,
        *,
        sport: str = "all",
        market_filter: str = "all",
        mode: str = "all",
        book_filter: str = "all",
        target_date: str | None = None,
        min_ev: float | None = None,
        min_prob: float | None = None,
        bankroll: float | None = None,
        arb_stake: float = 100.0,
        arb_rounding: float | None = None,
        min_arb_roi: float | None = None,
        bonus_bet_size: float = 50.0,
        boost_pct: float = 0.25,
        include_passes: bool = False,
        include_dkex_cross_arb: bool | None = None,
        fresh: bool = False,
        live_props: bool = True,
    ) -> dict[str, Any]:
        """
        Generate the complete Traditional DraftKings & FanDuel sportsbook slate covering:
        1. +EV Line Shopping (`picks`)
        2. Cross-Book Arbitrage (`arbitrage` — DK<->FD and optional DKeX<->DK/FD)
        3. Middles & Polish Middles (`middles`)
        4. Low-Hold, Bonus Bet Conversion, & Profit Boost targets (`promos`)
        5. Steam / Off-Market Lag Alerts (`steam`)
        """
        self.ensure_loaded()
        assert self.nfl_model is not None
        assert self.nba_model is not None
        assert self.props_engine is not None

        eff_min_ev = min_ev if min_ev is not None else self.settings.min_sb_ev_edge
        eff_min_prob = min_prob if min_prob is not None else 0.40
        eff_bankroll = bankroll if bankroll is not None else self.settings.bankroll
        eff_rounding = arb_rounding if arb_rounding is not None else self.settings.arb_stake_rounding
        eff_min_arb = min_arb_roi if min_arb_roi is not None else self.settings.min_arb_roi
        eff_dkex_cross = (
            include_dkex_cross_arb
            if include_dkex_cross_arb is not None
            else self.settings.include_dkex_cross_arb
        )
        eff_fee = self.settings.default_fee_dollars
        clean_date = validate_iso_date(target_date)
        slate_date = clean_date or current_sports_day()
        self._reset_slate_diagnostics()

        sports = ["NFL", "NBA"] if sport.lower() == "all" else [sport.upper()]
        book_f = book_filter.lower()

        picks_all: list[dict[str, Any]] = []
        arbitrage_list: list[dict[str, Any]] = []
        middles_list: list[dict[str, Any]] = []
        low_hold_list: list[dict[str, Any]] = []
        bonus_bet_list: list[dict[str, Any]] = []
        profit_boost_list: list[dict[str, Any]] = []
        steam_list: list[dict[str, Any]] = []

        games_seen: set[str] = set()
        has_any_fanduel = False
        prop_diag: dict[str, Any] = {
            "events_queried": 0,
            "odds_api_events_with_dk": 0,
            "odds_api_events_with_fd": 0,
            "last_http_status": None,
            "last_error": None,
        }

        for sp in sports:
            events = self._get_upcoming_events(
                sp, target_date=clean_date, mode=mode, force_refresh=fresh
            )
            if not events:
                continue
            has_live = any(ev.get("state") == "IN" for ev in events)
            injuries = self.espn.fetch_league_injuries(sp, force_refresh=fresh)
            sharp_odds = self.odds.fetch_game_odds(sp, force_refresh=fresh, live_mode=has_live)
            espn_slate_props = (
                self.espn.fetch_slate_player_props(sp, events, force_refresh=fresh)
                if live_props and market_filter.lower() in ("all", "props")
                else {}
            )

            consensus_by_ev: dict[str, dict[str, Any] | None] = {}
            prop_window_by_ev: dict[str, bool] = {}
            prop_fetch_specs: list[tuple[str, bool]] = []
            for ev in events:
                ev_id_k = str(ev["event_id"])
                is_live_ev = ev.get("state") == "IN"
                cons = (
                    self.odds.extract_consensus(
                        sharp_odds,
                        ev["home_name"],
                        ev["away_name"],
                        start_time=ev.get("start_time"),
                    )
                    if sharp_odds
                    else None
                )
                consensus_by_ev[ev_id_k] = cons

                within_win = is_live_ev
                if not within_win:
                    st_iso = str(ev.get("start_time") or ev.get("commence_time") or "")
                    if st_iso:
                        try:
                            from datetime import timezone as _tz

                            st_dt = datetime.fromisoformat(st_iso.replace("Z", "+00:00"))
                            if st_dt.tzinfo is None:
                                st_dt = st_dt.replace(tzinfo=_tz.utc)
                            hrs_away = (st_dt - datetime.now(_tz.utc)).total_seconds() / 3600.0
                            max_hrs = 72.0 if sp == "NFL" else 48.0
                            within_win = -6.0 <= hrs_away <= max_hrs
                        except ValueError:
                            within_win = True
                    else:
                        within_win = True
                prop_window_by_ev[ev_id_k] = within_win

                if live_props and within_win and market_filter.lower() in ("all", "props"):
                    base_mkt = ev.get("market", {}) or {}
                    cons_usable = cons is not None and not (
                        is_live_ev
                        and cons.get("odds_age_seconds") is not None
                        and float(cons["odds_age_seconds"]) > 300.0
                    )
                    odds_eid = (
                        cons.get("odds_event_id") if cons_usable and cons else None
                    ) or base_mkt.get("odds_event_id")
                    if odds_eid:
                        prop_fetch_specs.append((str(odds_eid), is_live_ev))

            odds_props_by_event = (
                self.odds.fetch_events_player_props(sp, prop_fetch_specs, force_refresh=fresh)
                if prop_fetch_specs
                else {}
            )

            for ev in events:
                h = ev["home_abbr"]
                a = ev["away_abbr"]
                ev_id = str(ev["event_id"])
                games_seen.add(ev_id)
                is_live = ev.get("state") == "IN"
                rem_mins = _num_or(ev.get("remaining_minutes"), 60.0 if sp == "NFL" else 48.0)
                mkt = dict(ev.get("market", {}) or {})

                live_box_players: dict[str, dict[str, Any]] | None = None
                if is_live and not ev_id.startswith("odds:"):
                    summary_data = self.espn.fetch_live_boxscore(sp, ev_id, force_refresh=fresh)
                    live_box_players = summary_data.get("players") or {}
                    if ev.get("live_win_prob") is None and summary_data.get("live_win_prob") is not None:
                        ev["live_win_prob"] = summary_data["live_win_prob"]

                consensus = consensus_by_ev.get(ev_id)
                if consensus:
                    cons_age = consensus.get("odds_age_seconds")
                    if not (is_live and cons_age is not None and float(cons_age) > 300.0):
                        for keep_key in ("open_home_spread", "open_total_line", "open_home_win_prob"):
                            if keep_key in mkt and keep_key not in consensus:
                                consensus[keep_key] = mkt[keep_key]
                        mkt.update(consensus)

                if mkt.get("has_fanduel"):
                    has_any_fanduel = True

                merged_prop_mkts: dict[tuple[str, str], dict[str, Any]] = {}
                for (p_raw, col_k), pv in (espn_slate_props.get(ev_id, {}) or {}).items():
                    norm_k = (normalize_player_name(p_raw) or p_raw.lower(), col_k)
                    pv_copy = dict(pv)
                    pv_copy["books"] = dict(pv.get("books") or {})
                    merged_prop_mkts[norm_k] = pv_copy

                # Only fetch paid per-event Odds API props for live games or games starting within 48h/72h
                within_prop_window = prop_window_by_ev.get(ev_id, is_live)

                if (
                    live_props
                    and within_prop_window
                    and market_filter.lower() in ("all", "props")
                    and mkt.get("odds_event_id")
                ):
                    prop_diag["events_queried"] += 1
                    odds_eid_str = str(mkt["odds_event_id"])
                    odds_props = odds_props_by_event.get(odds_eid_str)
                    if odds_props is None:
                        odds_props = self.odds.fetch_event_player_props(
                            sp,
                            odds_eid_str,
                            force_refresh=fresh,
                            live_mode=is_live,
                        )
                    last_d = self.odds.get_event_prop_diag(odds_eid_str) or getattr(
                        self.odds, "_last_prop_diag", None
                    )
                    if isinstance(last_d, dict):
                        if last_d.get("error"):
                            prop_diag["last_error"] = last_d["error"]
                        if last_d.get("http_status"):
                            prop_diag["last_http_status"] = last_d["http_status"]
                    if odds_props:
                        ev_had_fd = False
                        ev_had_dk = False
                        for (p_raw, col_k), ov in odds_props.items():
                            norm_k = (normalize_player_name(p_raw) or p_raw.lower(), col_k)
                            ov_books = dict(ov.get("books") or {})
                            if "fanduel" in ov_books:
                                ev_had_fd = True
                            if "draftkings" in ov_books:
                                ev_had_dk = True
                            prev = merged_prop_mkts.get(norm_k)
                            if prev is None:
                                ov_copy = dict(ov)
                                ov_copy["books"] = ov_books
                                merged_prop_mkts[norm_k] = ov_copy
                            else:
                                # Preserve both ESPN DraftKings AND Odds API DraftKings/FanDuel books,
                                # but drop an unpriced/estimated ESPN DK line if it wildly disagrees with
                                # a real Odds API FanDuel line (prevents stale/mismatched phantom arbs/middles).
                                comb_books = dict(prev.get("books") or {})
                                comb_books.update(ov_books)
                                if (
                                    "draftkings" not in ov_books
                                    and "draftkings" in comb_books
                                    and "fanduel" in ov_books
                                    and comb_books["draftkings"].get("odds_estimated")
                                ):
                                    dk_l = float(comb_books["draftkings"].get("line") or 0.0)
                                    fd_l = float(ov_books["fanduel"].get("line") or 0.0)
                                    if fd_l > 0.0 and abs(dk_l - fd_l) > max(3.5, 0.20 * fd_l):
                                        comb_books.pop("draftkings", None)
                                comb = {**prev, **ov, "books": comb_books}
                                if "draftkings" in comb_books and "fanduel" in comb_books:
                                    comb["source"] = "DK + FD"
                                elif "draftkings" in comb_books:
                                    comb["source"] = "DraftKings"
                                elif "fanduel" in comb_books:
                                    comb["source"] = "FanDuel"
                                merged_prop_mkts[norm_k] = comb
                        if ev_had_dk:
                            prop_diag["odds_api_events_with_dk"] += 1
                        if ev_had_fd:
                            prop_diag["odds_api_events_with_fd"] += 1
                live_prop_mkts = merged_prop_mkts if merged_prop_mkts else None

                inj_notes = self._format_injury_summary(injuries, h, a)
                if sp == "NFL":
                    sb_total_line = mkt.get("total_line")
                    gpred = self.nfl_model.predict_matchup(
                        home_team=h,
                        away_team=a,
                        spread_line=mkt.get("home_spread"),
                        total_line=sb_total_line,
                        is_indoor=bool(ev.get("indoor", False)),
                        wind_mph=_num_or(ev.get("wind_mph"), 5.0),
                        wind_gust_mph=_num_or(ev.get("wind_gust_mph"), 0.0),
                        temp_f=_num_or(ev.get("temp_f"), 65.0),
                        weather_condition=str(ev.get("weather_condition") or ""),
                        precip_prob=_num_or(ev.get("precip_prob"), 0.0),
                        precip_in=_num_or(ev.get("precip_in"), 0.0),
                        snowfall_in=_num_or(ev.get("snowfall_in"), 0.0),
                        injuries_by_team=injuries,
                        live_state=ev if is_live else None,
                    )
                    prop_exp_total = (
                        0.50 * gpred.expected_total + 0.50 * float(sb_total_line)
                        if sb_total_line is not None
                        else gpred.expected_total
                    )
                    prop_preds = (
                        self.props_engine.project_nfl_game_props(
                            home_team=h,
                            away_team=a,
                            expected_spread=gpred.spread_line,
                            expected_total=prop_exp_total,
                            is_indoor=bool(ev.get("indoor", False)),
                            wind_mph=_num_or(ev.get("wind_mph"), 5.0),
                            wind_gust_mph=_num_or(ev.get("wind_gust_mph"), 0.0),
                            temp_f=_num_or(ev.get("temp_f"), 65.0),
                            weather_condition=str(ev.get("weather_condition") or ""),
                            precip_prob=_num_or(ev.get("precip_prob"), 0.0),
                            precip_in=_num_or(ev.get("precip_in"), 0.0),
                            snowfall_in=_num_or(ev.get("snowfall_in"), 0.0),
                            injuries_by_team=injuries,
                            live_prop_markets=live_prop_mkts,
                            live_state=ev if is_live else None,
                            live_boxscore=live_box_players,
                        )
                        if market_filter.lower() in ("all", "props")
                        else []
                    )
                else:
                    ev_game_date = sports_day_for_iso(ev.get("start_time")) or slate_date
                    gpred = self.nba_model.predict_matchup(
                        home_team=h,
                        away_team=a,
                        game_date=ev_game_date,
                        spread_line=mkt.get("home_spread"),
                        total_line=mkt.get("total_line"),
                        injuries_by_team=injuries,
                        live_state=ev if is_live else None,
                    )
                    prop_preds = (
                        self.props_engine.project_nba_game_props(
                            home_team=h,
                            away_team=a,
                            expected_pace=gpred.expected_pace,
                            expected_spread=gpred.spread_line,
                            injuries_by_team=injuries,
                            live_prop_markets=live_prop_mkts,
                            live_state=ev if is_live else None,
                            live_boxscore=live_box_players,
                        )
                        if market_filter.lower() in ("all", "props")
                        else []
                    )

                _, locked, kelly_m, clarity, safety_drivers = self._live_safety_context(
                    ev, mkt, gpred.injury_clarity
                )
                live_meta = self._event_live_fields(ev, mkt)
                base_meta = {
                    "slate_date": slate_date,
                    "sport": sp,
                    "event_id": ev_id,
                    "event_name": ev["event_name"],
                    "short_name": ev["short_name"],
                    "start_time": ev["start_time"],
                    "injury_notes": inj_notes,
                    **live_meta,
                }

                # Helper to register Arb + Low-Hold + Bonus Bet for any opposing DK vs FD pair
                def _scan_cross_book_pair(
                    *,
                    mkt_label: str,
                    dk_side_a_label: str,
                    dk_side_a_code: str,
                    dk_odds_a: int | None,
                    dk_side_b_label: str,
                    dk_side_b_code: str,
                    dk_odds_b: int | None,
                    fd_side_a_label: str,
                    fd_side_a_code: str,
                    fd_odds_a: int | None,
                    fd_side_b_label: str,
                    fd_side_b_code: str,
                    fd_odds_b: int | None,
                    allow_dk_a_vs_fd_b: bool = True,
                    allow_fd_a_vs_dk_b: bool = True,
                    is_freeroll_a: bool = False,
                    is_freeroll_b: bool = False,
                    dkex_yes_prob: float | None = None,
                    sharp_yes_prob: float | None = None,
                    blended_yes_prob: float | None = None,
                ) -> None:
                    # 1. DK Side A vs FD Side B
                    if allow_dk_a_vs_fd_b and dk_odds_a is not None and fd_odds_b is not None:
                        arb = evaluate_arbitrage_pair(
                            book_a="DRAFTKINGS",
                            label_a=dk_side_a_label,
                            side_a=dk_side_a_code,
                            odds_a=dk_odds_a,
                            book_b="FANDUEL",
                            label_b=fd_side_b_label,
                            side_b=fd_side_b_code,
                            odds_b=fd_odds_b,
                            total_stake=arb_stake,
                            rounding_step=eff_rounding,
                            min_arb_roi=eff_min_arb,
                            is_cross_number_freeroll=is_freeroll_a,
                        )
                        if arb is not None:
                            arbitrage_list.append({**base_meta, "market_type": mkt_label, **arb.to_dict()})

                        hold = compute_two_way_hold(dk_odds_a, fd_odds_b)
                        if 0.0 <= hold <= 0.025:
                            low_hold_list.append(
                                {
                                    **base_meta,
                                    "market_type": mkt_label,
                                    "hold_pct": hold,
                                    "leg_a": {"book": "DRAFTKINGS", "label": dk_side_a_label, "side": dk_side_a_code, "odds": dk_odds_a},
                                    "leg_b": {"book": "FANDUEL", "label": fd_side_b_label, "side": fd_side_b_code, "odds": fd_odds_b},
                                }
                            )
                        conv = evaluate_bonus_bet_conversion(
                            book_a="DRAFTKINGS",
                            label_a=dk_side_a_label,
                            side_a=dk_side_a_code,
                            odds_a=dk_odds_a,
                            book_b="FANDUEL",
                            label_b=fd_side_b_label,
                            side_b=fd_side_b_code,
                            odds_b=fd_odds_b,
                            bonus_amount=bonus_bet_size,
                        )
                        if conv.retention_pct >= 0.62:
                            bonus_bet_list.append({**base_meta, "market_type": mkt_label, **conv.to_dict()})

                    # 2. FD Side A vs DK Side B
                    if allow_fd_a_vs_dk_b and fd_odds_a is not None and dk_odds_b is not None:
                        arb2 = evaluate_arbitrage_pair(
                            book_a="FANDUEL",
                            label_a=fd_side_a_label,
                            side_a=fd_side_a_code,
                            odds_a=fd_odds_a,
                            book_b="DRAFTKINGS",
                            label_b=dk_side_b_label,
                            side_b=dk_side_b_code,
                            odds_b=dk_odds_b,
                            total_stake=arb_stake,
                            rounding_step=eff_rounding,
                            min_arb_roi=eff_min_arb,
                            is_cross_number_freeroll=is_freeroll_b,
                        )
                        if arb2 is not None:
                            arbitrage_list.append({**base_meta, "market_type": mkt_label, **arb2.to_dict()})

                        hold2 = compute_two_way_hold(fd_odds_a, dk_odds_b)
                        if 0.0 <= hold2 <= 0.025:
                            low_hold_list.append(
                                {
                                    **base_meta,
                                    "market_type": mkt_label,
                                    "hold_pct": hold2,
                                    "leg_a": {"book": "FANDUEL", "label": fd_side_a_label, "side": fd_side_a_code, "odds": fd_odds_a},
                                    "leg_b": {"book": "DRAFTKINGS", "label": dk_side_b_label, "side": dk_side_b_code, "odds": dk_odds_b},
                                }
                            )
                        conv2 = evaluate_bonus_bet_conversion(
                            book_a="FANDUEL",
                            label_a=fd_side_a_label,
                            side_a=fd_side_a_code,
                            odds_a=fd_odds_a,
                            book_b="DRAFTKINGS",
                            label_b=dk_side_b_label,
                            side_b=dk_side_b_code,
                            odds_b=dk_odds_b,
                            bonus_amount=bonus_bet_size,
                        )
                        if conv2.retention_pct >= 0.62:
                            bonus_bet_list.append({**base_meta, "market_type": mkt_label, **conv2.to_dict()})

                    # 3. Optional DKeX <-> DK / FD fee-adjusted cross-arbs
                    if eff_dkex_cross and blended_yes_prob is not None and not is_live:
                        dkex_yes, dkex_no = _infer_dkex_ask_pair(
                            dk_yes_prob=dkex_yes_prob,
                            sharp_yes_prob=sharp_yes_prob,
                            blended_yes_prob=blended_yes_prob,
                            is_live=is_live,
                        )
                        cross_checks = [
                            ("DKEX", dk_side_a_label, dk_side_a_code, None, dkex_yes, "FANDUEL", fd_side_b_label, fd_side_b_code, fd_odds_b, None),
                            ("FANDUEL", fd_side_a_label, fd_side_a_code, fd_odds_a, None, "DKEX", dk_side_b_label, dk_side_b_code, None, dkex_no),
                            ("DKEX", dk_side_a_label, dk_side_a_code, None, dkex_yes, "DRAFTKINGS", dk_side_b_label, dk_side_b_code, dk_odds_b, None),
                            ("DRAFTKINGS", dk_side_a_label, dk_side_a_code, dk_odds_a, None, "DKEX", dk_side_b_label, dk_side_b_code, None, dkex_no),
                        ]
                        for ba, la, sa, oa, dka, bb, lb, sb, ob, dkb in cross_checks:
                            if (oa is None and dka is None) or (ob is None and dkb is None):
                                continue
                            carb = evaluate_arbitrage_pair(
                                book_a=ba,  # type: ignore[arg-type]
                                label_a=la,
                                side_a=sa,
                                odds_a=oa,
                                dkex_ask_a=dka,
                                dkex_fee_a=eff_fee,
                                book_b=bb,  # type: ignore[arg-type]
                                label_b=lb,
                                side_b=sb,
                                odds_b=ob,
                                dkex_ask_b=dkb,
                                dkex_fee_b=eff_fee,
                                total_stake=arb_stake,
                                rounding_step=eff_rounding,
                                min_arb_roi=eff_min_arb,
                            )
                            if carb is not None:
                                arbitrage_list.append({**base_meta, "market_type": mkt_label, **carb.to_dict()})

                # -------------------------------------------------------------
                # 1. MONEYLINE (H2H)
                # -------------------------------------------------------------
                if market_filter.lower() in ("all", "game", "moneyline", "winner"):
                    sharp_hp = mkt.get("sharp_only_home_win_prob", mkt.get("sharp_home_win_prob", mkt.get("home_win_prob")))
                    has_real_ml = str(mkt.get("line_source", "")) != "Offline Fallback" and sharp_hp is not None
                    mkt_w = (0.68 if int(mkt.get("books_count", 0) or 0) >= 3 else 0.58) if is_live else (0.60 if has_real_ml else 0.35)
                    blended_hp = blend_probabilities(gpred.home_win_prob, sharp_hp, market_weight=mkt_w)

                    dk_h_ml = mkt.get("dk_home_ml")
                    dk_a_ml = mkt.get("dk_away_ml")
                    fd_h_ml = mkt.get("fd_home_ml")
                    fd_a_ml = mkt.get("fd_away_ml")

                    # Fallback reference DK odds from implied prob when offline fallback is active
                    if dk_h_ml is None and dk_a_ml is None and sharp_hp is not None and str(mkt.get("line_source", "")) in ("Offline Fallback", "Schedule Archive"):
                        dk_h_ml = prob_to_american_odds(clamp_prob(float(sharp_hp) * 1.022, 0.05))
                        dk_a_ml = prob_to_american_odds(clamp_prob((1.0 - float(sharp_hp)) * 1.022, 0.05))

                    ml_devig_spread = float(
                        mkt.get("sharp_only_devig_spread")
                        or mkt.get("h2h_devig_spread")
                        or 0.0
                    )
                    eff_sigma = self._estimate_effective_sigma(gpred, mkt)
                    sb_max_div = (
                        self.settings.max_consensus_divergence
                        if (has_real_ml and self.settings.max_consensus_divergence > 0.0)
                        else None
                    )
                    ml_evals: list[dict[str, Any]] = []
                    for bk, h_od, a_od in (
                        ("DRAFTKINGS", dk_h_ml, dk_a_ml),
                        ("FANDUEL", fd_h_ml, fd_a_ml),
                    ):
                        if h_od is None or a_od is None:
                            continue
                        if book_f != "all" and bk.lower() != book_f:
                            continue
                        for sd, od, p_side, sh_side, lbl in (
                            ("HOME", int(h_od), blended_hp, sharp_hp, f"{h} Moneyline"),
                            ("AWAY", int(a_od), 1.0 - blended_hp, (1.0 - sharp_hp) if sharp_hp is not None else None, f"{a} Moneyline"),
                        ):
                            ev_res = evaluate_sportsbook_side(
                                book=bk,  # type: ignore[arg-type]
                                side=sd,
                                side_true_prob=p_side,
                                american_odds=od,
                                bankroll=eff_bankroll,
                                kelly_multiplier=kelly_m,
                                max_bet_pct=self.settings.max_single_bet_pct,
                                min_ev_edge=eff_min_ev,
                                min_win_prob=eff_min_prob,
                                anchor_prob=sh_side,
                                uncertainty=0.13 if is_live else 0.10,
                                injury_clarity=clarity,
                                max_consensus_divergence=sb_max_div,
                                devig_uncertainty=ml_devig_spread,
                                model_error_sigma=eff_sigma if has_real_ml else None,
                            )
                            ml_evals.append({"eval": ev_res, "label": lbl, "sharp_side": sh_side})

                            # Profit Boost check
                            if boost_pct > 0 and not locked:
                                b_ev = evaluate_sportsbook_side(
                                    book=bk,  # type: ignore[arg-type]
                                    side=sd,
                                    side_true_prob=p_side,
                                    american_odds=od,
                                    bankroll=eff_bankroll,
                                    kelly_multiplier=kelly_m,
                                    max_bet_pct=self.settings.max_single_bet_pct,
                                    min_ev_edge=0.04,
                                    min_win_prob=0.25,
                                    anchor_prob=sh_side,
                                    profit_boost_pct=boost_pct,
                                )
                                if b_ev.ev_pct >= 0.06:
                                    profit_boost_list.append(
                                        {
                                            **base_meta,
                                            "market_type": "Live Moneyline" if is_live else "Moneyline",
                                            "selection_label": lbl,
                                            "base_ev_pct": ev_res.ev_pct,
                                            **b_ev.to_dict(),
                                        }
                                    )

                    if ml_evals:
                        best_item = max(
                            ml_evals,
                            key=lambda x: (
                                x["eval"].confidence_tier != "PASS",
                                x["eval"].ev_pct,
                                x["eval"].confidence_score,
                            ),
                        )
                        best_ev = best_item["eval"]
                        if locked:
                            best_ev = evaluate_sportsbook_side(
                                book=best_ev.book,
                                side=best_ev.side,
                                side_true_prob=best_ev.model_prob,
                                american_odds=best_ev.american_odds,
                                bankroll=0.0,
                                min_ev_edge=99.0,
                            )

                        # Compute line shopping gain vs opposing book on the SAME side
                        other_same = next(
                            (
                                x["eval"]
                                for x in ml_evals
                                if x["eval"].side == best_ev.side and x["eval"].book != best_ev.book
                            ),
                            None,
                        )
                        shop_gain = (
                            round(best_ev.ev_pct - other_same.ev_pct, 4)
                            if other_same is not None
                            else None
                        )
                        ml_prefixes: list[str] = []
                        if shop_gain is not None and shop_gain >= 0.005:
                            other_nm = "FanDuel" if other_same.book == "FANDUEL" else "DraftKings"
                            best_nm = "DraftKings" if best_ev.book == "DRAFTKINGS" else "FanDuel"
                            ml_prefixes.append(
                                f"{best_nm} offers better odds ({format_american(best_ev.american_odds)}) than {other_nm} ({format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                            )
                        drivers = _assemble_game_drivers(
                            gpred=gpred,
                            market_kind="MONEYLINE",
                            picked_side=best_ev.side,
                            side_prob=float(best_ev.model_prob),
                            safety_drivers=safety_drivers,
                            prefix_drivers=ml_prefixes,
                        )

                        picks_all.append(
                            {
                                **base_meta,
                                "pick_id": f"{slate_date}:{sp}:{ev_id}:sb:ml",
                                "market_type": "Live Moneyline" if is_live else "Moneyline",
                                "selection_label": best_item["label"],
                                "line_value": None,
                                "dk_line": None,
                                "fd_line": None,
                                "dk_odds": (dk_h_ml if best_ev.side == "HOME" else dk_a_ml),
                                "fd_odds": (fd_h_ml if best_ev.side == "HOME" else fd_a_ml),
                                "dk_pair": [dk_h_ml, dk_a_ml] if dk_h_ml is not None else None,
                                "fd_pair": [fd_h_ml, fd_a_ml] if fd_h_ml is not None else None,
                                "line_shopping_gain_pct": shop_gain,
                                "yes_true_prob": round(blended_hp, 4),
                                "drivers": drivers[:4],
                                **best_ev.to_dict(),
                            }
                        )

                    # Cross-book Arb, Low-Hold, Bonus Bet
                    _scan_cross_book_pair(
                        mkt_label="Live Moneyline" if is_live else "Moneyline",
                        dk_side_a_label=f"{h} ML",
                        dk_side_a_code="HOME",
                        dk_odds_a=dk_h_ml,
                        dk_side_b_label=f"{a} ML",
                        dk_side_b_code="AWAY",
                        dk_odds_b=dk_a_ml,
                        fd_side_a_label=f"{h} ML",
                        fd_side_a_code="HOME",
                        fd_odds_a=fd_h_ml,
                        fd_side_b_label=f"{a} ML",
                        fd_side_b_code="AWAY",
                        fd_odds_b=fd_a_ml,
                        dkex_yes_prob=mkt.get("dk_home_win_prob"),
                        sharp_yes_prob=sharp_hp,
                        blended_yes_prob=blended_hp,
                    )

                    # Steam / Lag detection against sharp-only consensus
                    sharp_only_hp = mkt.get("sharp_only_home_win_prob")
                    if sharp_only_hp is not None:
                        sharp_src = f"{int(mkt.get('sharp_books_count', 1))}-Book Sharp"
                        for bk, h_od, a_od, bk_hp in (
                            ("DRAFTKINGS", dk_h_ml, dk_a_ml, mkt.get("dk_home_win_prob")),
                            ("FANDUEL", fd_h_ml, fd_a_ml, mkt.get("fd_home_win_prob")),
                        ):
                            if h_od is None or a_od is None:
                                continue
                            for sd, od, b_p, s_p, lbl in (
                                ("HOME", h_od, bk_hp, float(sharp_only_hp), f"{h} ML"),
                                ("AWAY", a_od, (1.0 - bk_hp) if bk_hp is not None else None, 1.0 - float(sharp_only_hp), f"{a} ML"),
                            ):
                                alert = evaluate_steam_lag(
                                    book=bk,  # type: ignore[arg-type]
                                    side_label=lbl,
                                    side=sd,
                                    book_odds=od,
                                    book_devig_prob=b_p,
                                    sharp_prob=s_p,
                                    sharp_source=sharp_src,
                                )
                                if alert is not None:
                                    steam_list.append({**base_meta, "market_type": "Moneyline", **alert.to_dict()})

                # -------------------------------------------------------------
                # 2. SPREAD
                # -------------------------------------------------------------
                if market_filter.lower() in ("all", "game", "spread"):
                    dk_sp = mkt.get("dk_home_spread")
                    dk_h_sp_od = mkt.get("dk_home_spread_odds")
                    dk_a_sp_od = mkt.get("dk_away_spread_odds")
                    fd_sp = mkt.get("fd_home_spread")
                    fd_h_sp_od = mkt.get("fd_home_spread_odds")
                    fd_a_sp_od = mkt.get("fd_away_spread_odds")

                    if dk_sp is None and mkt.get("home_spread") is not None and str(mkt.get("line_source", "")) in ("Offline Fallback", "Schedule Archive"):
                        dk_sp = float(mkt["home_spread"])
                        dk_h_sp_od = -110
                        dk_a_sp_od = -110

                    sharp_sp = mkt.get("sharp_only_home_spread", mkt.get("sharp_home_spread", mkt.get("home_spread")))
                    sp_evals: list[dict[str, Any]] = []
                    for bk, sp_ln, h_od, a_od, bk_cov in (
                        ("DRAFTKINGS", dk_sp, dk_h_sp_od, dk_a_sp_od, mkt.get("dk_home_cover_prob")),
                        ("FANDUEL", fd_sp, fd_h_sp_od, fd_a_sp_od, mkt.get("fd_home_cover_prob")),
                    ):
                        if sp_ln is None or h_od is None or a_od is None:
                            continue
                        if book_f != "all" and bk.lower() != book_f:
                            continue
                        mod_cov = self._sb_spread_cover_prob(sp, gpred, float(sp_ln), is_live, rem_mins)
                        sh_anchor = (
                            clamp_prob(0.50 + (float(sp_ln) - float(sharp_sp)) * (0.032 if sp == "NFL" else 0.028))
                            if sharp_sp is not None
                            else (bk_cov if bk_cov is not None else 0.50)
                        )
                        blend_cov = blend_probabilities(mod_cov, sh_anchor, market_weight=0.62 if sharp_sp is not None else 0.35)
                        for sd, od, p_s, sh_s, lbl, eff_ln in (
                            ("HOME", int(h_od), blend_cov, sh_anchor, f"{h} {float(sp_ln):+.1f}", float(sp_ln)),
                            ("AWAY", int(a_od), 1.0 - blend_cov, 1.0 - sh_anchor, f"{a} {-float(sp_ln):+.1f}", -float(sp_ln)),
                        ):
                            ev_res = evaluate_sportsbook_side(
                                book=bk,  # type: ignore[arg-type]
                                side=sd,
                                side_true_prob=p_s,
                                american_odds=od,
                                bankroll=eff_bankroll,
                                kelly_multiplier=kelly_m,
                                max_bet_pct=self.settings.max_single_bet_pct,
                                min_ev_edge=eff_min_ev,
                                min_win_prob=eff_min_prob,
                                anchor_prob=sh_s,
                                uncertainty=0.14 if is_live else 0.12,
                                injury_clarity=clarity,
                                max_neg_clv=0.0 if sharp_sp is not None else 0.015,
                            )
                            sp_evals.append({"eval": ev_res, "label": lbl, "line": eff_ln, "home_sp": float(sp_ln), "blend_home": blend_cov})

                    if sp_evals:
                        best_item = max(
                            sp_evals,
                            key=lambda x: (
                                x["eval"].confidence_tier != "PASS",
                                x["eval"].ev_pct,
                                x["eval"].confidence_score,
                            ),
                        )
                        best_ev = best_item["eval"]
                        if locked:
                            best_ev = evaluate_sportsbook_side(
                                book=best_ev.book,
                                side=best_ev.side,
                                side_true_prob=best_ev.model_prob,
                                american_odds=best_ev.american_odds,
                                bankroll=0.0,
                                min_ev_edge=99.0,
                            )
                        other_item = next(
                            (
                                x
                                for x in sp_evals
                                if x["eval"].side == best_ev.side and x["eval"].book != best_ev.book
                            ),
                            None,
                        )
                        other_same = other_item["eval"] if other_item is not None else None
                        shop_gain = (
                            round(best_ev.ev_pct - other_same.ev_pct, 4)
                            if other_same is not None
                            else None
                        )
                        sp_prefixes: list[str] = []
                        if shop_gain is not None and shop_gain >= 0.005 and other_item is not None:
                            other_nm = "FanDuel" if other_same.book == "FANDUEL" else "DraftKings"
                            best_nm = "DraftKings" if best_ev.book == "DRAFTKINGS" else "FanDuel"
                            if abs(float(best_item["line"]) - float(other_item["line"])) >= 0.25:
                                sp_prefixes.append(
                                    f"{best_nm} offers a better spread ({best_item['line']:+.1f} at {format_american(best_ev.american_odds)}) than {other_nm} ({other_item['line']:+.1f} at {format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                            else:
                                sp_prefixes.append(
                                    f"{best_nm} offers better odds ({format_american(best_ev.american_odds)}) than {other_nm} ({format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                        drivers = _assemble_game_drivers(
                            gpred=gpred,
                            market_kind="SPREAD",
                            picked_side=best_ev.side,
                            side_prob=float(best_ev.model_prob),
                            safety_drivers=safety_drivers,
                            prefix_drivers=sp_prefixes,
                            home_spread_line=float(best_item["home_sp"]),
                        )
                        picks_all.append(
                            {
                                **base_meta,
                                "pick_id": f"{slate_date}:{sp}:{ev_id}:sb:spread",
                                "market_type": "Live Spread" if is_live else "Spread",
                                "selection_label": best_item["label"],
                                "line_value": best_item["line"],
                                "dk_line": (float(dk_sp) if best_ev.side == "HOME" else -float(dk_sp)) if dk_sp is not None else None,
                                "fd_line": (float(fd_sp) if best_ev.side == "HOME" else -float(fd_sp)) if fd_sp is not None else None,
                                "dk_odds": (dk_h_sp_od if best_ev.side == "HOME" else dk_a_sp_od),
                                "fd_odds": (fd_h_sp_od if best_ev.side == "HOME" else fd_a_sp_od),
                                "line_shopping_gain_pct": shop_gain,
                                "yes_true_prob": round(best_item["blend_home"], 4),
                                "drivers": drivers[:4],
                                **best_ev.to_dict(),
                            }
                        )

                    # Spread Arb + Low-Hold + Bonus Bet (only when opposing lines don't leave an unhedged hole!)
                    if dk_sp is not None and fd_sp is not None:
                        _scan_cross_book_pair(
                            mkt_label="Live Spread" if is_live else "Spread",
                            dk_side_a_label=f"{h} {float(dk_sp):+.1f}",
                            dk_side_a_code="HOME",
                            dk_odds_a=dk_h_sp_od,
                            dk_side_b_label=f"{a} {-float(dk_sp):+.1f}",
                            dk_side_b_code="AWAY",
                            dk_odds_b=dk_a_sp_od,
                            fd_side_a_label=f"{h} {float(fd_sp):+.1f}",
                            fd_side_a_code="HOME",
                            fd_odds_a=fd_h_sp_od,
                            fd_side_b_label=f"{a} {-float(fd_sp):+.1f}",
                            fd_side_b_code="AWAY",
                            fd_odds_b=fd_a_sp_od,
                            allow_dk_a_vs_fd_b=(float(dk_sp) >= float(fd_sp)),
                            allow_fd_a_vs_dk_b=(float(fd_sp) >= float(dk_sp)),
                            is_freeroll_a=(float(dk_sp) > float(fd_sp)),
                            is_freeroll_b=(float(fd_sp) > float(dk_sp)),
                            dkex_yes_prob=mkt.get("dk_home_cover_prob"),
                            sharp_yes_prob=mkt.get("home_cover_prob"),
                            blended_yes_prob=gpred.home_cover_prob,
                        )

                        # Spread Middle Detector
                        if abs(float(dk_sp) - float(fd_sp)) >= 0.5 and dk_h_sp_od and dk_a_sp_od and fd_h_sp_od and fd_a_sp_od:
                            if float(dk_sp) > float(fd_sp):
                                hb, hln, hod = "DRAFTKINGS", float(dk_sp), int(dk_h_sp_od)
                                ab, aln, aod = "FANDUEL", float(fd_sp), int(fd_a_sp_od)
                            else:
                                hb, hln, hod = "FANDUEL", float(fd_sp), int(fd_h_sp_od)
                                ab, aln, aod = "DRAFTKINGS", float(dk_sp), int(dk_a_sp_od)
                            lo_m, hi_m = -hln, -aln
                            if hi_m > lo_m:
                                p_bw, p_pa, p_pb = self._sb_margin_interval_probs(sp, gpred, lo_m, hi_m, is_live, rem_mins)
                                keys = (
                                    [k for k in NFL_KEY_NUMBERS if (lo_m <= k <= hi_m) or (lo_m <= -k <= hi_m)]
                                    if sp == "NFL"
                                    else []
                                )
                                mid_obj = evaluate_middle_opportunity(
                                    book_a=hb,  # type: ignore[arg-type]
                                    label_a=f"{h} {hln:+.1f}",
                                    side_a="HOME",
                                    line_a=hln,
                                    odds_a=hod,
                                    book_b=ab,  # type: ignore[arg-type]
                                    label_b=f"{a} {-aln:+.1f}",
                                    side_b="AWAY",
                                    line_b=-aln,
                                    odds_b=aod,
                                    middle_window_label=f"{h} margin between {lo_m:g} and {hi_m:g}",
                                    middle_width=hi_m - lo_m,
                                    p_both_win=p_bw,
                                    p_push_a_win_b=p_pa,
                                    p_push_b_win_a=p_pb,
                                    key_numbers_crossed=keys,
                                    total_stake=arb_stake,
                                )
                                middles_list.append({**base_meta, "market_type": "Spread", **mid_obj.to_dict()})

                    # Spread Steam Lag
                    sharp_only_sp = mkt.get("sharp_only_home_spread")
                    if sharp_only_sp is not None:
                        sharp_src = f"{int(mkt.get('sharp_books_count', 1))}-Book Sharp"
                        for bk, sp_ln, h_od, a_od, b_cov in (
                            ("DRAFTKINGS", dk_sp, dk_h_sp_od, dk_a_sp_od, mkt.get("dk_home_cover_prob")),
                            ("FANDUEL", fd_sp, fd_h_sp_od, fd_a_sp_od, mkt.get("fd_home_cover_prob")),
                        ):
                            if sp_ln is None or h_od is None or a_od is None:
                                continue
                            sh_p_h = clamp_prob(0.50 + (float(sp_ln) - float(sharp_only_sp)) * (0.035 if sp == "NFL" else 0.030))
                            for sd, od, bp, sp_p, lbl, b_l, s_l in (
                                ("HOME", h_od, b_cov, sh_p_h, f"{h} {float(sp_ln):+.1f}", float(sp_ln), float(sharp_only_sp)),
                                ("AWAY", a_od, (1.0 - b_cov) if b_cov is not None else None, 1.0 - sh_p_h, f"{a} {-float(sp_ln):+.1f}", -float(sp_ln), -float(sharp_only_sp)),
                            ):
                                alert = evaluate_steam_lag(
                                    book=bk,  # type: ignore[arg-type]
                                    side_label=lbl,
                                    side=sd,
                                    book_odds=od,
                                    book_devig_prob=bp,
                                    sharp_prob=sp_p,
                                    book_line=b_l,
                                    sharp_line=s_l,
                                    sharp_source=sharp_src,
                                )
                                if alert is not None:
                                    steam_list.append({**base_meta, "market_type": "Spread", **alert.to_dict()})

                # -------------------------------------------------------------
                # 3. TOTAL (OVER / UNDER)
                # -------------------------------------------------------------
                if market_filter.lower() in ("all", "game", "total"):
                    dk_tot = mkt.get("dk_total_line")
                    dk_ov_od = mkt.get("dk_over_odds")
                    dk_un_od = mkt.get("dk_under_odds")
                    fd_tot = mkt.get("fd_total_line")
                    fd_ov_od = mkt.get("fd_over_odds")
                    fd_un_od = mkt.get("fd_under_odds")

                    if dk_tot is None and mkt.get("total_line") is not None and str(mkt.get("line_source", "")) in ("Offline Fallback", "Schedule Archive"):
                        dk_tot = float(mkt["total_line"])
                        dk_ov_od = -110
                        dk_un_od = -110

                    sharp_tot = mkt.get("sharp_only_total_line", mkt.get("sharp_total_line", mkt.get("total_line")))
                    tot_evals: list[dict[str, Any]] = []
                    for bk, t_ln, o_od, u_od, bk_op in (
                        ("DRAFTKINGS", dk_tot, dk_ov_od, dk_un_od, mkt.get("dk_over_prob")),
                        ("FANDUEL", fd_tot, fd_ov_od, fd_un_od, mkt.get("fd_over_prob")),
                    ):
                        if t_ln is None or o_od is None or u_od is None:
                            continue
                        if book_f != "all" and bk.lower() != book_f:
                            continue
                        mod_ov = self._sb_total_over_prob(sp, gpred, float(t_ln), is_live, rem_mins)
                        sh_ov = (
                            clamp_prob(0.50 + (float(sharp_tot) - float(t_ln)) * (0.026 if sp == "NFL" else 0.022))
                            if sharp_tot is not None
                            else (bk_op if bk_op is not None else 0.50)
                        )
                        sb_tot_mkt_w = (
                            0.48
                            if (
                                sharp_tot is not None
                                and not is_live
                                and sp == "NFL"
                                and getattr(gpred, "weather_underpriced_under", False)
                                and float(mod_ov) < 0.50
                            )
                            else (0.62 if sharp_tot is not None else 0.35)
                        )
                        blend_ov = blend_probabilities(mod_ov, sh_ov, market_weight=sb_tot_mkt_w)
                        for sd, od, p_s, sh_s, lbl in (
                            ("OVER", int(o_od), blend_ov, sh_ov, f"Over {float(t_ln):.1f}"),
                            ("UNDER", int(u_od), 1.0 - blend_ov, 1.0 - sh_ov, f"Under {float(t_ln):.1f}"),
                        ):
                            ev_res = evaluate_sportsbook_side(
                                book=bk,  # type: ignore[arg-type]
                                side=sd,
                                side_true_prob=p_s,
                                american_odds=od,
                                bankroll=eff_bankroll,
                                kelly_multiplier=kelly_m,
                                max_bet_pct=self.settings.max_single_bet_pct,
                                min_ev_edge=eff_min_ev,
                                min_win_prob=eff_min_prob,
                                anchor_prob=sh_s,
                                uncertainty=0.14 if is_live else 0.12,
                                injury_clarity=clarity,
                                max_neg_clv=0.0 if sharp_tot is not None else 0.015,
                            )
                            tot_evals.append({"eval": ev_res, "label": lbl, "line": float(t_ln), "blend_ov": blend_ov})

                    if tot_evals:
                        best_item = max(
                            tot_evals,
                            key=lambda x: (
                                x["eval"].confidence_tier != "PASS",
                                x["eval"].ev_pct,
                                x["eval"].confidence_score,
                            ),
                        )
                        best_ev = best_item["eval"]
                        if locked:
                            best_ev = evaluate_sportsbook_side(
                                book=best_ev.book,
                                side=best_ev.side,
                                side_true_prob=best_ev.model_prob,
                                american_odds=best_ev.american_odds,
                                bankroll=0.0,
                                min_ev_edge=99.0,
                            )
                        other_item = next(
                            (
                                x
                                for x in tot_evals
                                if x["eval"].side == best_ev.side and x["eval"].book != best_ev.book
                            ),
                            None,
                        )
                        other_same = other_item["eval"] if other_item is not None else None
                        shop_gain = (
                            round(best_ev.ev_pct - other_same.ev_pct, 4)
                            if other_same is not None
                            else None
                        )
                        tot_prefixes: list[str] = []
                        if shop_gain is not None and shop_gain >= 0.005 and other_item is not None:
                            other_nm = "FanDuel" if other_same.book == "FANDUEL" else "DraftKings"
                            best_nm = "DraftKings" if best_ev.book == "DRAFTKINGS" else "FanDuel"
                            if abs(float(best_item["line"]) - float(other_item["line"])) >= 0.25:
                                tot_prefixes.append(
                                    f"{best_nm} offers a better total ({best_item['line']:.1f} at {format_american(best_ev.american_odds)}) than {other_nm} ({other_item['line']:.1f} at {format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                            else:
                                tot_prefixes.append(
                                    f"{best_nm} offers better odds ({format_american(best_ev.american_odds)}) than {other_nm} ({format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                        drivers = _assemble_game_drivers(
                            gpred=gpred,
                            market_kind="TOTAL",
                            picked_side=best_ev.side,
                            side_prob=float(best_ev.model_prob),
                            safety_drivers=safety_drivers,
                            prefix_drivers=tot_prefixes,
                            total_line=float(best_item["line"]),
                        )
                        picks_all.append(
                            {
                                **base_meta,
                                "pick_id": f"{slate_date}:{sp}:{ev_id}:sb:total",
                                "market_type": "Live Total" if is_live else "Total",
                                "selection_label": best_item["label"],
                                "line_value": best_item["line"],
                                "dk_line": float(dk_tot) if dk_tot is not None else None,
                                "fd_line": float(fd_tot) if fd_tot is not None else None,
                                "dk_odds": (dk_ov_od if best_ev.side == "OVER" else dk_un_od),
                                "fd_odds": (fd_ov_od if best_ev.side == "OVER" else fd_un_od),
                                "line_shopping_gain_pct": shop_gain,
                                "yes_true_prob": round(best_item["blend_ov"], 4),
                                "drivers": drivers[:4],
                                **best_ev.to_dict(),
                            }
                        )

                    if dk_tot is not None and fd_tot is not None:
                        _scan_cross_book_pair(
                            mkt_label="Live Total" if is_live else "Total",
                            dk_side_a_label=f"Over {float(dk_tot):.1f}",
                            dk_side_a_code="OVER",
                            dk_odds_a=dk_ov_od,
                            dk_side_b_label=f"Under {float(dk_tot):.1f}",
                            dk_side_b_code="UNDER",
                            dk_odds_b=dk_un_od,
                            fd_side_a_label=f"Over {float(fd_tot):.1f}",
                            fd_side_a_code="OVER",
                            fd_odds_a=fd_ov_od,
                            fd_side_b_label=f"Under {float(fd_tot):.1f}",
                            fd_side_b_code="UNDER",
                            fd_odds_b=fd_un_od,
                            allow_dk_a_vs_fd_b=(float(dk_tot) <= float(fd_tot)),
                            allow_fd_a_vs_dk_b=(float(fd_tot) <= float(dk_tot)),
                            is_freeroll_a=(float(dk_tot) < float(fd_tot)),
                            is_freeroll_b=(float(fd_tot) < float(dk_tot)),
                            dkex_yes_prob=mkt.get("dk_over_prob"),
                            sharp_yes_prob=mkt.get("over_prob"),
                            blended_yes_prob=gpred.over_prob,
                        )

                        # Total Middle Detector (Over on LOWER line + Under on HIGHER line)
                        if abs(float(dk_tot) - float(fd_tot)) >= 0.5 and dk_ov_od and dk_un_od and fd_ov_od and fd_un_od:
                            if float(dk_tot) < float(fd_tot):
                                ob, oln, ood = "DRAFTKINGS", float(dk_tot), int(dk_ov_od)
                                ub, uln, uod = "FANDUEL", float(fd_tot), int(fd_un_od)
                            else:
                                ob, oln, ood = "FANDUEL", float(fd_tot), int(fd_ov_od)
                                ub, uln, uod = "DRAFTKINGS", float(dk_tot), int(dk_un_od)
                            p_bw, p_pa, p_pb = self._sb_total_interval_probs(sp, gpred, oln, uln, is_live, rem_mins)
                            mid_t = evaluate_middle_opportunity(
                                book_a=ob,  # type: ignore[arg-type]
                                label_a=f"Over {oln:.1f}",
                                side_a="OVER",
                                line_a=oln,
                                odds_a=ood,
                                book_b=ub,  # type: ignore[arg-type]
                                label_b=f"Under {uln:.1f}",
                                side_b="UNDER",
                                line_b=uln,
                                odds_b=uod,
                                middle_window_label=f"Total between {oln:g} and {uln:g}",
                                middle_width=uln - oln,
                                p_both_win=p_bw,
                                p_push_a_win_b=p_pa,
                                p_push_b_win_a=p_pb,
                                total_stake=arb_stake,
                            )
                            middles_list.append({**base_meta, "market_type": "Total", **mid_t.to_dict()})

                # -------------------------------------------------------------
                # 4. PLAYER PROPS (DK vs FD Line Shop, Prop Arbs, Prop Middles)
                # -------------------------------------------------------------
                for pp in prop_preds:
                    bmap = getattr(pp, "book_lines", None) or {}
                    dk_p = bmap.get("draftkings")
                    fd_p = bmap.get("fanduel")
                    if fd_p is not None:
                        has_any_fanduel = True

                    # Never fabricate fake -110 DraftKings odds on unpriced Model Ref Lines or non-DK/FD books
                    if dk_p is None and fd_p is None:
                        continue

                    pp_line_src = (
                        "DK + FD"
                        if (dk_p is not None and fd_p is not None)
                        else ("DraftKings" if dk_p is not None else "FanDuel")
                    )

                    # Cross-book consensus over probability when both DK & FD post the same line
                    same_ln_probs = [
                        float(e["over_prob"])
                        for e in (dk_p, fd_p)
                        if e and e.get("over_prob") is not None
                    ]
                    consensus_same_line = (
                        (sum(same_ln_probs) / len(same_ln_probs))
                        if (
                            dk_p is not None
                            and fd_p is not None
                            and abs(float(dk_p["line"]) - float(fd_p["line"])) < 0.01
                            and same_ln_probs
                        )
                        else None
                    )

                    pp_evals: list[dict[str, Any]] = []
                    for bk, entry in (("DRAFTKINGS", dk_p), ("FANDUEL", fd_p)):
                        if not entry:
                            continue
                        if book_f != "all" and bk.lower() != book_f:
                            continue
                        ln_v = float(entry["line"])
                        o_od = int(entry["over_odds"])
                        u_od = int(entry["under_odds"])
                        mod_ov = (
                            float(pp.over_prob)
                            if abs(ln_v - float(pp.line_value)) < 0.01
                            else prop_over_prob_for_line(sp, pp.prop_type, pp.projected_mean, pp.projected_std, ln_v)
                        )
                        mkt_ov = consensus_same_line if consensus_same_line is not None else entry.get("over_prob")
                        is_est_juice = bool(entry.get("odds_estimated"))
                        prop_mkt_w = 0.48 if (consensus_same_line is not None and not is_est_juice) else 0.40
                        blend_ov = (
                            blend_probabilities(mod_ov, float(mkt_ov), market_weight=prop_mkt_w)
                            if mkt_ov is not None
                            else mod_ov
                        )
                        for sd, od, p_s, sh_s, lbl in (
                            ("OVER", o_od, blend_ov, mkt_ov, f"{pp.player_name} ({pp.team}) Over {ln_v:.1f} {pp.prop_label}"),
                            ("UNDER", u_od, 1.0 - blend_ov, (1.0 - float(mkt_ov)) if mkt_ov is not None else None, f"{pp.player_name} ({pp.team}) Under {ln_v:.1f} {pp.prop_label}"),
                        ):
                            ev_res = evaluate_sportsbook_side(
                                book=bk,  # type: ignore[arg-type]
                                side=sd,
                                side_true_prob=p_s,
                                american_odds=od,
                                bankroll=eff_bankroll,
                                kelly_multiplier=kelly_m,
                                max_bet_pct=min(0.03, self.settings.max_single_bet_pct),
                                min_ev_edge=eff_min_ev,
                                min_win_prob=eff_min_prob,
                                anchor_prob=sh_s,
                                uncertainty=0.16,
                                injury_clarity=pp.injury_clarity,
                                max_neg_clv=0.055,
                            )
                            pp_evals.append({"eval": ev_res, "label": lbl, "line": ln_v, "blend_ov": blend_ov})

                    if pp_evals:
                        best_item = max(
                            pp_evals,
                            key=lambda x: (
                                x["eval"].confidence_tier != "PASS",
                                x["eval"].ev_pct,
                                x["eval"].confidence_score,
                            ),
                        )
                        best_ev = best_item["eval"]
                        if locked:
                            best_ev = evaluate_sportsbook_side(
                                book=best_ev.book,
                                side=best_ev.side,
                                side_true_prob=best_ev.model_prob,
                                american_odds=best_ev.american_odds,
                                bankroll=0.0,
                                min_ev_edge=99.0,
                            )
                        other_item = next(
                            (
                                x
                                for x in pp_evals
                                if x["eval"].side == best_ev.side and x["eval"].book != best_ev.book
                            ),
                            None,
                        )
                        other_same = other_item["eval"] if other_item is not None else None
                        shop_gain = (
                            round(best_ev.ev_pct - other_same.ev_pct, 4)
                            if other_same is not None
                            else None
                        )
                        shop_driver: str | None = None
                        if shop_gain is not None and shop_gain >= 0.005 and other_item is not None:
                            other_nm = "FanDuel" if other_same.book == "FANDUEL" else "DraftKings"
                            best_nm = "DraftKings" if best_ev.book == "DRAFTKINGS" else "FanDuel"
                            if abs(float(best_item["line"]) - float(other_item["line"])) >= 0.25:
                                shop_driver = (
                                    f"{best_nm} offers a better line ({best_item['line']:.1f} at {format_american(best_ev.american_odds)}) than {other_nm} ({other_item['line']:.1f} at {format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                            else:
                                shop_driver = (
                                    f"{best_nm} offers better odds ({format_american(best_ev.american_odds)}) than {other_nm} ({format_american(other_same.american_odds)}), adding {shop_gain*100:.1f}% in expected value."
                                )
                        slug = pp.player_name.lower().replace(" ", "_")
                        picks_all.append(
                            {
                                **base_meta,
                                "pick_id": f"{slate_date}:{sp}:{ev_id}:sb:prop:{slug}:{pp.prop_type}",
                                "market_type": f"{'Live ' if is_live else ''}Prop: {pp.prop_label}",
                                "selection_label": best_item["label"],
                                "player_name": pp.player_name,
                                "line_value": best_item["line"],
                                "dk_line": float(dk_p["line"]) if dk_p else None,
                                "fd_line": float(fd_p["line"]) if fd_p else None,
                                "dk_odds": (dk_p["over_odds"] if best_ev.side == "OVER" else dk_p["under_odds"]) if dk_p else None,
                                "fd_odds": (fd_p["over_odds"] if best_ev.side == "OVER" else fd_p["under_odds"]) if fd_p else None,
                                "line_shopping_gain_pct": shop_gain,
                                "yes_true_prob": round(best_item["blend_ov"], 4),
                                "line_source": pp_line_src,
                                "drivers": _assemble_prop_drivers(
                                    pp=pp,
                                    side=best_ev.side,
                                    line_val=float(best_item["line"]),
                                    side_prob=float(best_ev.model_prob),
                                    line_source=pp_line_src,
                                    safety_drivers=safety_drivers,
                                    shop_driver=shop_driver,
                                ),
                                **best_ev.to_dict(),
                            }
                        )

                    # Prop Arbitrage, Low-Hold, Bonus Bet & Prop Middles when both DK & FD post the prop
                    if dk_p and fd_p:
                        dk_ln, fd_ln = float(dk_p["line"]), float(fd_p["line"])
                        _scan_cross_book_pair(
                            mkt_label=f"Prop: {pp.prop_label}",
                            dk_side_a_label=f"{pp.player_name} Over {dk_ln:.1f} {pp.prop_label}",
                            dk_side_a_code="OVER",
                            dk_odds_a=int(dk_p["over_odds"]),
                            dk_side_b_label=f"{pp.player_name} Under {dk_ln:.1f} {pp.prop_label}",
                            dk_side_b_code="UNDER",
                            dk_odds_b=int(dk_p["under_odds"]),
                            fd_side_a_label=f"{pp.player_name} Over {fd_ln:.1f} {pp.prop_label}",
                            fd_side_a_code="OVER",
                            fd_odds_a=int(fd_p["over_odds"]),
                            fd_side_b_label=f"{pp.player_name} Under {fd_ln:.1f} {pp.prop_label}",
                            fd_side_b_code="UNDER",
                            fd_odds_b=int(fd_p["under_odds"]),
                            allow_dk_a_vs_fd_b=(dk_ln <= fd_ln),
                            allow_fd_a_vs_dk_b=(fd_ln <= dk_ln),
                            is_freeroll_a=(dk_ln < fd_ln),
                            is_freeroll_b=(fd_ln < dk_ln),
                        )
                        if abs(dk_ln - fd_ln) >= 0.5:
                            if dk_ln < fd_ln:
                                ob, oln, ood = "DRAFTKINGS", dk_ln, int(dk_p["over_odds"])
                                ub, uln, uod = "FANDUEL", fd_ln, int(fd_p["under_odds"])
                            else:
                                ob, oln, ood = "FANDUEL", fd_ln, int(fd_p["over_odds"])
                                ub, uln, uod = "DRAFTKINGS", dk_ln, int(dk_p["under_odds"])
                            p_bw, p_pa, p_pb = self._sb_prop_interval_probs(pp, oln, uln)
                            mid_p = evaluate_middle_opportunity(
                                book_a=ob,  # type: ignore[arg-type]
                                label_a=f"{pp.player_name} Over {oln:.1f} {pp.prop_label}",
                                side_a="OVER",
                                line_a=oln,
                                odds_a=ood,
                                book_b=ub,  # type: ignore[arg-type]
                                label_b=f"{pp.player_name} Under {uln:.1f} {pp.prop_label}",
                                side_b="UNDER",
                                line_b=uln,
                                odds_b=uod,
                                middle_window_label=f"{pp.player_name} {pp.prop_label} ({oln:g}, {uln:g})",
                                middle_width=uln - oln,
                                p_both_win=p_bw,
                                p_push_a_win_b=p_pa,
                                p_push_b_win_a=p_pb,
                                total_stake=arb_stake,
                            )
                            middles_list.append({**base_meta, "market_type": f"Prop: {pp.prop_label}", **mid_p.to_dict()})

        # Sort each strategy feed cleanly
        picks_all.sort(
            key=lambda x: (
                x["confidence_tier"] != "PASS",
                x["ev_pct"],
                x["confidence_score"],
            ),
            reverse=True,
        )
        # Apply same-game dollar cap on qualifying +EV sportsbook picks
        max_game_dollars = max(eff_bankroll * self.settings.max_same_game_pct, 5.0)
        used_game: dict[str, float] = {}
        for p in picks_all:
            if p["confidence_tier"] == "PASS" or float(p["recommended_stake"]) <= 0:
                continue
            eid = str(p["event_id"])
            rem = max(0.0, max_game_dollars - used_game.get(eid, 0.0))
            if float(p["recommended_stake"]) > rem:
                if rem < 1.0:
                    p["recommended_stake"] = 0.0
                    p["confidence_tier"] = "PASS"
                else:
                    p["recommended_stake"] = round(rem, 2)
                    p["ev_dollars"] = round(rem * float(p["ev_pct"]), 2)
            used_game[eid] = used_game.get(eid, 0.0) + float(p["recommended_stake"])

        for p in picks_all:
            p["action_plan"] = build_sportsbook_action_plan(p)

        arbitrage_list.sort(
            key=lambda x: (x["is_guaranteed_after_rounding"], x["min_roi_pct"], x["exact_roi_pct"]),
            reverse=True,
        )
        middles_list.sort(
            key=lambda x: (x["is_positive_ev"], x["ev_roi_pct"], len(x["key_numbers_crossed"])),
            reverse=True,
        )
        low_hold_list.sort(key=lambda x: x["hold_pct"])
        bonus_bet_list.sort(key=lambda x: x["retention_pct"], reverse=True)
        profit_boost_list.sort(key=lambda x: x["ev_pct"], reverse=True)
        steam_list.sort(key=lambda x: (x["ev_vs_sharp_pct"], x["prob_lag"]), reverse=True)

        visible_picks = (
            picks_all
            if include_passes
            else [p for p in picks_all if p["confidence_tier"] != "PASS"]
        )

        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "slate_date": clean_date,
            "games_count": len(games_seen),
            **self.get_slate_diagnostics(),
            "total_candidates": len(picks_all),
            "count": len(visible_picks),
            "live_count": sum(1 for p in visible_picks if p.get("game_state") == "LIVE"),
            "high_confidence_count": sum(1 for p in visible_picks if p["confidence_tier"] in ("A+", "A")),
            "odds_api_connected": bool(self.settings.the_odds_api_keys),
            "odds_api_keys_count": len(self.settings.the_odds_api_keys),
            "has_fanduel_odds": has_any_fanduel,
            "odds_quota": self.odds.get_quota_status(),
            "prop_diagnostics": prop_diag,
            "picks": visible_picks,
            "arbitrage": arbitrage_list[:40],
            "middles": middles_list[:30],
            "promos": {
                "low_hold": low_hold_list[:25],
                "bonus_bet": bonus_bet_list[:25],
                "profit_boost": profit_boost_list[:20],
            },
            "steam": steam_list[:30],
            "strategy_counts": {
                "arbitrage": len(arbitrage_list),
                "middles_ev": sum(1 for m in middles_list if m["is_positive_ev"]),
                "middles_total": len(middles_list),
                "low_hold": len(low_hold_list),
                "bonus_bet_70plus": sum(1 for b in bonus_bet_list if b["retention_pct"] >= 0.70),
                "profit_boost": len(profit_boost_list),
                "steam": len(steam_list),
            },
        }

    def reevaluate_sportsbook_bet(
        self,
        *,
        true_prob: float | None = None,
        sharp_odds_side: float | None = None,
        sharp_odds_opp: float | None = None,
        dk_odds: float | None = None,
        fd_odds: float | None = None,
        bankroll: float | None = None,
        profit_boost_pct: float = 0.0,
        is_live: bool = False,
    ) -> dict[str, Any]:
        """Interactive Traditional Sportsbooks +EV, Line-Shop, & Profit Boost Analyzer."""
        if true_prob is None:
            if sharp_odds_side is None or sharp_odds_opp is None:
                raise ValueError("Provide either true_prob or both sharp_odds_side and sharp_odds_opp.")
            p_side, _ = devig_american_pair(float(sharp_odds_side), float(sharp_odds_opp))
            anchor = p_side
        else:
            p_side = clamp_prob(float(true_prob))
            anchor = (
                devig_american_pair(float(sharp_odds_side), float(sharp_odds_opp))[0]
                if (sharp_odds_side is not None and sharp_odds_opp is not None)
                else None
            )

        bk_val = bankroll if bankroll is not None else self.settings.bankroll
        kelly_m = self.settings.kelly_fraction * (0.80 if is_live else 1.0)

        results: dict[str, Any] = {
            "true_prob": round(p_side, 4),
            "fair_american_odds": prob_to_american_odds(p_side),
            "profit_boost_pct": round(max(0.0, float(profit_boost_pct)), 4),
            "books": {},
        }
        evals: list[dict[str, Any]] = []
        for book_key, odds_val in (("DRAFTKINGS", dk_odds), ("FANDUEL", fd_odds)):
            if odds_val is None:
                continue
            ev = evaluate_sportsbook_side(
                book=book_key,  # type: ignore[arg-type]
                side="SELECTED",
                side_true_prob=p_side,
                american_odds=float(odds_val),
                bankroll=bk_val,
                kelly_multiplier=kelly_m,
                max_bet_pct=self.settings.max_single_bet_pct,
                min_ev_edge=self.settings.min_sb_ev_edge,
                anchor_prob=anchor,
                uncertainty=0.14 if is_live else 0.10,
                profit_boost_pct=profit_boost_pct,
            ).to_dict()
            results["books"][book_key] = ev
            evals.append(ev)

        if not evals:
            raise ValueError("Provide at least one of dk_odds or fd_odds.")

        evals.sort(key=lambda x: x["ev_pct"], reverse=True)
        results["best"] = evals[0]
        if len(evals) == 2:
            results["line_shopping_gain_pct"] = round(evals[0]["ev_pct"] - evals[1]["ev_pct"], 4)
        else:
            results["line_shopping_gain_pct"] = None
        return results

    def calculate_arb_or_hedge(
        self,
        *,
        book_a: str = "DRAFTKINGS",
        odds_a: float | None = None,
        dkex_ask_a: float | None = None,
        dkex_fee_a: float | None = None,
        book_b: str = "FANDUEL",
        odds_b: float | None = None,
        dkex_ask_b: float | None = None,
        dkex_fee_b: float | None = None,
        total_stake: float = 100.0,
        fixed_stake_a: float | None = None,
        rounding_step: float | None = None,
    ) -> dict[str, Any]:
        """Interactive 2-Way Arbitrage & Hedge Calculator (supports DK<->FD and DKeX<->DK/FD)."""
        ba = "DKEX" if book_a.upper() == "DKEX" or dkex_ask_a is not None else (
            "FANDUEL" if "FAN" in book_a.upper() or book_a.upper() == "FD" else "DRAFTKINGS"
        )
        bb = "DKEX" if book_b.upper() == "DKEX" or dkex_ask_b is not None else (
            "FANDUEL" if "FAN" in book_b.upper() or book_b.upper() == "FD" else "DRAFTKINGS"
        )
        fee_a = dkex_fee_a if dkex_fee_a is not None else self.settings.default_fee_dollars
        fee_b = dkex_fee_b if dkex_fee_b is not None else self.settings.default_fee_dollars
        step = rounding_step if rounding_step is not None else self.settings.arb_stake_rounding

        dec_a = (
            (1.0 / max(0.01, min(0.999, float(dkex_ask_a) + fee_a)))
            if ba == "DKEX" and dkex_ask_a is not None
            else american_to_decimal(float(odds_a if odds_a is not None else -110))
        )
        dec_b = (
            (1.0 / max(0.01, min(0.999, float(dkex_ask_b) + fee_b)))
            if bb == "DKEX" and dkex_ask_b is not None
            else american_to_decimal(float(odds_b if odds_b is not None else -110))
        )

        # If user provides a fixed Leg A stake (e.g., hedging an existing open bet), derive total stake for equal payout
        eff_total = float(total_stake)
        if fixed_stake_a is not None and float(fixed_stake_a) > 0:
            hedge_b = float(fixed_stake_a) * dec_a / dec_b
            eff_total = float(fixed_stake_a) + hedge_b

        imp_sum = (1.0 / dec_a) + (1.0 / dec_b)
        arb = evaluate_arbitrage_pair(
            book_a=ba,  # type: ignore[arg-type]
            label_a="Leg A",
            side_a="SIDE_A",
            odds_a=odds_a if ba != "DKEX" else None,
            dkex_ask_a=dkex_ask_a if ba == "DKEX" else None,
            dkex_fee_a=fee_a,
            book_b=bb,  # type: ignore[arg-type]
            label_b="Leg B",
            side_b="SIDE_B",
            odds_b=odds_b if bb != "DKEX" else None,
            dkex_ask_b=dkex_ask_b if bb == "DKEX" else None,
            dkex_fee_b=fee_b,
            total_stake=eff_total,
            rounding_step=step,
            min_arb_roi=-1.0,  # Always evaluate even if hold > 0 for hedge math!
        )
        if arb is not None:
            return {"is_arb": True, "hold_pct": round(imp_sum - 1.0, 5), **arb.to_dict()}

        # Non-arb hedge math (imp_sum >= 1.0)
        stake_a = round(eff_total * ((1.0 / dec_a) / imp_sum), 2)
        stake_b = round(eff_total - stake_a, 2)
        payout = round(stake_a * dec_a, 2)
        net = round(payout - eff_total, 2)
        return {
            "is_arb": False,
            "hold_pct": round(imp_sum - 1.0, 5),
            "implied_sum": round(imp_sum, 5),
            "exact_roi_pct": round(net / eff_total, 5) if eff_total > 0 else 0.0,
            "exact_total_stake": round(eff_total, 2),
            "exact_guaranteed_profit": net,
            "rounded_total_stake": round(stake_a + stake_b, 2),
            "min_guaranteed_profit": net,
            "max_profit": net,
            "min_roi_pct": round(net / eff_total, 5) if eff_total > 0 else 0.0,
            "is_guaranteed_after_rounding": False,
            "leg_a": {
                "book": ba,
                "american_odds": decimal_to_american(dec_a),
                "decimal_odds": round(dec_a, 4),
                "exact_stake": stake_a,
                "rounded_stake": stake_a,
                "payout_if_wins_exact": payout,
                "payout_if_wins_rounded": payout,
            },
            "leg_b": {
                "book": bb,
                "american_odds": decimal_to_american(dec_b),
                "decimal_odds": round(dec_b, 4),
                "exact_stake": stake_b,
                "rounded_stake": stake_b,
                "payout_if_wins_exact": round(stake_b * dec_b, 2),
                "payout_if_wins_rounded": round(stake_b * dec_b, 2),
            },
        }

    @staticmethod
    def calculate_bonus_bet_conversion(
        *,
        bonus_book: str = "DRAFTKINGS",
        bonus_odds: float = 350.0,
        hedge_book: str = "FANDUEL",
        hedge_odds: float = -400.0,
        bonus_amount: float = 50.0,
    ) -> dict[str, Any]:
        bb = "FANDUEL" if "FAN" in bonus_book.upper() or bonus_book.upper() == "FD" else "DRAFTKINGS"
        hb = "FANDUEL" if "FAN" in hedge_book.upper() or hedge_book.upper() == "FD" else "DRAFTKINGS"
        conv = evaluate_bonus_bet_conversion(
            book_a=bb,  # type: ignore[arg-type]
            label_a="Bonus Bet Leg",
            side_a="BONUS",
            odds_a=bonus_odds,
            book_b=hb,  # type: ignore[arg-type]
            label_b="Cash Hedge Leg",
            side_b="HEDGE",
            odds_b=hedge_odds,
            bonus_amount=bonus_amount,
        )
        return conv.to_dict()

    @staticmethod
    def _dict_to_parlay_leg(raw: dict[str, Any], idx: int = 0) -> ParlayLeg:
        leg_id = str(raw.get("leg_id") or raw.get("pick_id") or f"leg_{idx}")
        side_raw = raw.get("side") or raw.get("recommended_side") or "YES"
        book_raw = raw.get("book") or raw.get("venue")
        book_norm: Any = None
        if book_raw:
            b_u = str(book_raw).strip().upper()
            if b_u in ("DK", "DRAFTKINGS"):
                book_norm = "DRAFTKINGS"
            elif b_u in ("FD", "FANDUEL"):
                book_norm = "FANDUEL"
            elif b_u == "DKEX":
                book_norm = "DKEX"

        is_live = bool(raw.get("is_live")) or str(raw.get("game_state") or "").upper() == "LIVE"
        ev_name = str(raw.get("event_name") or raw.get("short_name") or "Custom Event")
        short_name = str(raw.get("short_name") or ev_name)

        return ParlayLeg(
            leg_id=leg_id,
            sport=str(raw.get("sport") or "NBA").upper(),
            event_id=str(raw.get("event_id") or short_name),
            event_name=ev_name,
            short_name=short_name,
            market_type=str(raw.get("market_type") or "Moneyline"),
            selection_label=str(raw.get("selection_label") or f"Leg {idx + 1}"),
            side=str(side_raw).upper(),
            model_prob=float(raw.get("model_prob", 0.55)),
            conservative_prob=(
                float(raw["conservative_prob"])
                if raw.get("conservative_prob") is not None
                else None
            ),
            anchor_prob=(
                float(raw["anchor_prob"])
                if raw.get("anchor_prob") is not None
                else (float(raw["market_prob"]) if raw.get("market_prob") is not None else None)
            ),
            player_name=raw.get("player_name"),
            line_value=(
                float(raw["line_value"]) if raw.get("line_value") is not None else None
            ),
            contract_price=(
                float(raw["contract_price"]) if raw.get("contract_price") is not None else None
            ),
            fee_per_contract=(
                float(raw["fee_per_contract"])
                if raw.get("fee_per_contract") is not None
                else None
            ),
            book=book_norm,
            american_odds=(
                int(round(float(raw["american_odds"])))
                if raw.get("american_odds") is not None
                else None
            ),
            dk_odds=(
                int(round(float(raw["dk_odds"]))) if raw.get("dk_odds") is not None else None
            ),
            fd_odds=(
                int(round(float(raw["fd_odds"]))) if raw.get("fd_odds") is not None else None
            ),
            is_live=is_live,
        )

    def evaluate_parlay(
        self,
        *,
        mode: str,
        legs: list[dict[str, Any]],
        pricing_structure: ParlayPricingStructure = "COMBO_CONTRACT",
        fee_per_contract: float | None = None,
        custom_combo_ask: float | None = None,
        contracts_override: int | None = None,
        book: str = "BEST",
        profit_boost_pct: float = 0.0,
        is_bonus_bet: bool = False,
        custom_parlay_odds: float | None = None,
        stake_override: float | None = None,
        bankroll: float | None = None,
        correlation_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a multi-leg parlay in either Predictions (DKeX) or Sportsbooks (DK/FD) mode."""
        eff_bankroll = bankroll if bankroll is not None else self.settings.bankroll
        eff_fee = fee_per_contract if fee_per_contract is not None else self.settings.default_fee_dollars
        parsed_legs = [self._dict_to_parlay_leg(lg, idx) for idx, lg in enumerate(legs)]
        norm_mode = str(mode or "predictions").strip().lower()

        if norm_mode == "sportsbook":
            result = evaluate_sportsbook_parlay(
                parsed_legs,
                book=book,
                profit_boost_pct=profit_boost_pct,
                is_bonus_bet=is_bonus_bet,
                custom_parlay_odds=custom_parlay_odds,
                stake_override=stake_override,
                bankroll=eff_bankroll,
                kelly_multiplier=self.settings.kelly_fraction,
                max_bet_pct=self.settings.max_single_bet_pct,
                min_ev_edge=self.settings.min_sb_ev_edge,
                correlation_overrides=correlation_overrides,
            )
        else:
            result = evaluate_predictions_parlay(
                parsed_legs,
                pricing_structure=pricing_structure,
                fee_per_contract=eff_fee,
                custom_combo_ask=custom_combo_ask,
                contracts_override=contracts_override,
                bankroll=eff_bankroll,
                kelly_multiplier=self.settings.kelly_fraction,
                max_bet_pct=self.settings.max_single_bet_pct,
                min_net_edge=min(self.settings.min_net_edge, 0.015),
                correlation_overrides=correlation_overrides,
            )

        result["summary_label"] = format_parlay_summary_label(result["legs"])
        result["ledger_notes"] = format_parlay_notes(result)
        return result

    def suggest_parlays(
        self,
        *,
        mode: str,
        num_legs: int = 2,
        allow_same_game: bool = False,
        max_results: int = 6,
        sport: str = "all",
        market_filter: str = "all",
        timing_mode: str = "all",
        book: str = "BEST",
        target_date: str | None = None,
        pricing_structure: ParlayPricingStructure = "COMBO_CONTRACT",
        fee_per_contract: float | None = None,
        profit_boost_pct: float = 0.0,
        is_bonus_bet: bool = False,
        bankroll: float | None = None,
        live_props: bool = True,
        legs_pool: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Auto-build optimal +EV N-leg parlays from either a provided legs pool or the active slate."""
        eff_bankroll = bankroll if bankroll is not None else self.settings.bankroll
        eff_fee = fee_per_contract if fee_per_contract is not None else self.settings.default_fee_dollars
        norm_mode = "sportsbook" if str(mode or "").strip().lower() == "sportsbook" else "predictions"

        if legs_pool is not None:
            raw_pool = legs_pool
        elif norm_mode == "sportsbook":
            slate = self.generate_sportsbook_slate(
                sport=sport,
                market_filter=market_filter,
                mode=timing_mode,
                book_filter="all" if book.upper() == "BEST" else book.lower(),
                target_date=target_date,
                bankroll=eff_bankroll,
                include_passes=True,
                live_props=live_props,
            )
            raw_pool = slate.get("picks", [])
        else:
            raw_pool = self.generate_picks(
                sport=sport,
                market_filter=market_filter,
                mode=timing_mode,
                target_date=target_date,
                fee_per_contract=eff_fee,
                bankroll=eff_bankroll,
                include_passes=True,
                live_props=live_props,
            )

        parsed_pool = [self._dict_to_parlay_leg(p, idx) for idx, p in enumerate(raw_pool)]
        suggestions = suggest_optimal_parlays(
            parsed_pool,
            mode=norm_mode,  # type: ignore[arg-type]
            num_legs=num_legs,
            allow_same_game=allow_same_game,
            max_results=max_results,
            bankroll=eff_bankroll,
            kelly_multiplier=self.settings.kelly_fraction,
            max_bet_pct=self.settings.max_single_bet_pct,
            pricing_structure=pricing_structure,
            fee_per_contract=eff_fee,
            book=book,
            profit_boost_pct=profit_boost_pct,
            is_bonus_bet=is_bonus_bet,
        )
        for s in suggestions:
            s["summary_label"] = format_parlay_summary_label(s["legs"])
            s["ledger_notes"] = format_parlay_notes(s)

        return {
            "mode": norm_mode,
            "num_legs": max(2, min(4, int(num_legs))),
            "allow_same_game": allow_same_game,
            "candidates_scanned": len(parsed_pool),
            "count": len(suggestions),
            "suggestions": suggestions,
        }


