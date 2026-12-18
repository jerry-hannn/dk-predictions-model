"""Strict chronological walk-forward validation, Train/Val/Holdout split, & DKeX fee-adjusted ROI backtester."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from src.config import get_settings
from src.data.espn_client import TEAM_NAME_TO_ABBR
from src.data.nba_loader import NBALoader
from src.data.nfl_loader import NFLLoader
from src.engine.dk_math import clamp_prob, evaluate_two_way_contract, inv_logit
from src.models.nba_game import NBAGameModel
from src.models.nfl_game import NFLGameModel
from src.storage.db import Database


def compute_calibration_bins(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 5
) -> list[dict[str, Any]]:
    edges = np.linspace(0.50, 0.90, n_bins + 1)
    # Orient predictions toward the predicted favorite (>= 0.50)
    fav_probs = np.where(probs >= 0.5, probs, 1.0 - probs)
    fav_hits = np.where(probs >= 0.5, outcomes, 1 - outcomes)

    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (fav_probs >= lo) & (fav_probs < hi if i < n_bins - 1 else fav_probs <= 1.0)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bins.append(
                {
                    "bin_label": f"{int(lo*100)}%-{int(hi*100)}%",
                    "count": cnt,
                    "predicted_prob": round(float(np.mean(fav_probs[mask])), 4),
                    "actual_win_rate": round(float(np.mean(fav_hits[mask])), 4),
                }
            )
    return bins


def _load_archived_closing_map(sport: str) -> dict[tuple[str, str, str], float]:
    """
    Load real pre-start archived closing h2h probabilities from SQLite `odds_history`
    keyed by `(gameday_yyyy_mm_dd, home_abbr, away_abbr)`.
    """
    try:
        db = Database()
        with db._session() as conn:
            rows = conn.execute(
                "SELECT home_team, away_team, commence_time, book_key, is_sharp, "
                "devig_prob_a, recorded_at "
                "FROM odds_history WHERE sport = ? AND market_type = 'h2h' "
                "ORDER BY recorded_at ASC",
                (sport.upper(),),
            ).fetchall()
    except Exception:
        return {}

    if not rows:
        return {}

    from src.data.odds_client import BOOK_SHARPNESS_WEIGHTS

    grouped: dict[tuple[str, str, str], list[tuple[float, str, int, float]]] = {}
    for r in rows:
        h_name = str(r["home_team"] or "").strip()
        a_name = str(r["away_team"] or "").strip()
        h_abbr = TEAM_NAME_TO_ABBR.get(h_name.lower(), h_name.upper()[:3])
        a_abbr = TEAM_NAME_TO_ABBR.get(a_name.lower(), a_name.upper()[:3])
        c_str = str(r["commence_time"] or "").strip()
        gday = c_str[:10] if len(c_str) >= 10 else ""
        if not gday or not h_abbr or not a_abbr:
            continue
        grouped.setdefault((gday, h_abbr, a_abbr), []).append(
            (float(r["recorded_at"]), str(r["book_key"]).lower(), int(r["is_sharp"]), float(r["devig_prob_a"]))
        )

    out: dict[tuple[str, str, str], float] = {}
    for key, entries in grouped.items():
        latest_ts = max(e[0] for e in entries)
        latest = [e for e in entries if e[0] >= latest_ts - 5.0]
        sharp = [e for e in latest if e[2] == 1]
        pool = sharp if sharp else latest
        num = sum(BOOK_SHARPNESS_WEIGHTS.get(e[1], 1.0) * e[3] for e in pool)
        den = sum(BOOK_SHARPNESS_WEIGHTS.get(e[1], 1.0) for e in pool)
        if den > 0:
            out[key] = round(clamp_prob(num / den), 4)
    return out


def _one_sided_stats(returns: list[float]) -> tuple[float | None, float | None, float | None]:
    """Compute (return_std, t_stat, one_sided_p_value) for testing mean(returns) > 0."""
    n = len(returns)
    if n < 3:
        return None, None, None
    arr = np.array(returns, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std < 1e-9:
        if mean > 0:
            return 0.0, 99.0, 0.0
        return 0.0, 0.0, 0.5
    t_stat = mean / (std / math.sqrt(n))
    p_val = 0.5 * math.erfc(t_stat / math.sqrt(2.0))
    return round(std, 4), round(t_stat, 2), round(p_val, 4)


def _simulate_dk_contracts(
    *,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    outcomes: np.ndarray,
    prob_sigmas: np.ndarray | None = None,
    fee_per_contract: float = 0.015,
    starting_bankroll: float = 1000.0,
    min_win_prob: float = 0.60,
    min_net_edge: float = 0.025,
    ev_first_mode: bool = False,
    max_consensus_divergence: float = 0.10,
) -> dict[str, Any]:
    bankroll = starting_bankroll
    peak = bankroll
    max_drawdown = 0.0
    total_outlay = 0.0
    total_pnl = 0.0
    unit_returns: list[float] = []
    clv_shifts: list[float] = []
    tier_stats: dict[str, dict[str, float]] = {
        "A+": {"bets": 0, "wins": 0, "outlay": 0.0, "pnl": 0.0},
        "A": {"bets": 0, "wins": 0, "outlay": 0.0, "pnl": 0.0},
        "B": {"bets": 0, "wins": 0, "outlay": 0.0, "pnl": 0.0},
    }

    sigmas_iter = (
        prob_sigmas if prob_sigmas is not None else np.full(len(model_probs), np.nan, dtype=float)
    )
    for p_mod, p_mkt, y, sig_val in zip(model_probs, market_probs, outcomes, sigmas_iter):
        # Simulated retail P2P exchange ask near market implied prob + 0.5c half-spread
        yes_ask = round(clamp_prob(float(p_mkt) + 0.005, 0.03), 2)
        no_ask = round(clamp_prob((1.0 - float(p_mkt)) + 0.005, 0.03), 2)
        sigma_arg = float(sig_val) if np.isfinite(sig_val) else None

        best, _, _ = evaluate_two_way_contract(
            yes_true_prob=float(p_mod),
            yes_ask_price=yes_ask,
            no_ask_price=no_ask,
            fee_per_contract=fee_per_contract,
            bankroll=bankroll,
            kelly_multiplier=0.25,
            max_bet_pct=0.04,
            min_win_prob=min_win_prob,
            min_net_edge=min_net_edge,
            yes_anchor_prob=float(p_mkt),
            ev_first_mode=ev_first_mode,
            max_consensus_divergence=max_consensus_divergence if max_consensus_divergence > 0 else None,
            model_error_sigma=sigma_arg,
        )
        if best.confidence_tier == "PASS" or best.recommended_contracts <= 0:
            continue

        won = (int(y) == 1) if best.side == "YES" else (int(y) == 0)
        outlay = best.recommended_outlay
        payout = best.recommended_contracts * 1.0 if won else 0.0
        pnl = payout - outlay
        mkt_side_p = float(p_mkt) if best.side == "YES" else (1.0 - float(p_mkt))
        clv_shifts.append(mkt_side_p - best.all_in_cost)
        if outlay > 0:
            unit_returns.append(pnl / outlay)

        bankroll += pnl
        peak = max(peak, bankroll)
        dd = (peak - bankroll) / peak if peak > 0 else 0.0
        max_drawdown = max(max_drawdown, dd)

        total_outlay += outlay
        total_pnl += pnl
        ts = tier_stats[best.confidence_tier]
        ts["bets"] += 1
        ts["wins"] += int(won)
        ts["outlay"] += outlay
        ts["pnl"] += pnl

    total_bets = int(sum(v["bets"] for v in tier_stats.values()))
    total_wins = int(sum(v["wins"] for v in tier_stats.values()))
    roi_pct = round(total_pnl / total_outlay, 4) if total_outlay > 0 else 0.0
    ret_std, t_stat, p_val = _one_sided_stats(unit_returns)
    eff_sigma = ret_std if (ret_std is not None and len(unit_returns) >= 5) else 0.89
    ref_edge = roi_pct if roi_pct > 0.005 else 0.03
    req_bets_1pct = int(math.ceil((2.3263 * eff_sigma / ref_edge) ** 2))
    sample_adequacy_pct = round(min(100.0, (total_bets / req_bets_1pct) * 100.0), 1) if req_bets_1pct > 0 else 0.0

    formatted_tiers = {}
    for tier, v in tier_stats.items():
        b = int(v["bets"])
        formatted_tiers[tier] = {
            "bets": b,
            "wins": int(v["wins"]),
            "win_rate": round(v["wins"] / b, 4) if b > 0 else None,
            "roi_pct": round(v["pnl"] / v["outlay"], 4) if v["outlay"] > 0 else 0.0,
            "net_pnl": round(v["pnl"], 2),
        }

    return {
        "total_bets": total_bets,
        "wins": total_wins,
        "hit_rate": round(total_wins / total_bets, 4) if total_bets > 0 else 0.0,
        "total_outlay": round(total_outlay, 2),
        "net_pnl": round(total_pnl, 2),
        "roi_pct": roi_pct,
        "ending_bankroll": round(bankroll, 2),
        "max_drawdown_pct": round(max_drawdown, 4),
        "avg_clv_prob_shift": round(float(np.mean(clv_shifts)), 4) if clv_shifts else None,
        "pnl_t_stat": t_stat,
        "pnl_p_value": p_val,
        "required_bets_1pct": req_bets_1pct,
        "sample_adequacy_pct": sample_adequacy_pct,
        "by_tier": formatted_tiers,
    }


def _evaluate_slice(
    *,
    p_arr: np.ndarray,
    m_arr: np.ndarray,
    y_arr: np.ndarray,
    sig_arr: np.ndarray,
    fee_per_contract: float,
    ev_first_mode: bool = False,
    max_consensus_divergence: float = 0.10,
) -> dict[str, Any]:
    """Compute calibration, market skill (Brier/Log-Loss vs market), and DKeX simulation for an OOS slice."""
    if len(y_arr) == 0:
        return {
            "oos_games": 0,
            "brier_score": None,
            "log_loss": None,
            "market_brier_score": None,
            "market_log_loss": None,
            "brier_skill_vs_market": None,
            "log_loss_skill_vs_market": None,
            "raw_accuracy_60plus": None,
            "calibration_bins": [],
            "simulation": _simulate_dk_contracts(
                model_probs=p_arr,
                market_probs=m_arr,
                outcomes=y_arr,
                fee_per_contract=fee_per_contract,
                ev_first_mode=ev_first_mode,
                max_consensus_divergence=max_consensus_divergence,
            ),
        }

    p_clip = np.clip(p_arr, 1e-4, 1.0 - 1e-4)
    m_clip = np.clip(m_arr, 1e-4, 1.0 - 1e-4)
    mod_brier = float(brier_score_loss(y_arr, p_clip))
    mkt_brier = float(brier_score_loss(y_arr, m_clip))
    mod_ll = float(log_loss(y_arr, p_clip, labels=[0, 1]))
    mkt_ll = float(log_loss(y_arr, m_clip, labels=[0, 1]))

    has_60 = bool(np.any(np.maximum(p_clip, 1.0 - p_clip) >= 0.60))
    acc_60 = (
        round(
            float(
                np.mean(
                    np.where(p_clip >= 0.5, y_arr, 1 - y_arr)[
                        np.maximum(p_clip, 1.0 - p_clip) >= 0.60
                    ]
                )
            ),
            4,
        )
        if has_60
        else None
    )

    return {
        "oos_games": int(len(y_arr)),
        "brier_score": round(mod_brier, 4),
        "log_loss": round(mod_ll, 4),
        "market_brier_score": round(mkt_brier, 4),
        "market_log_loss": round(mkt_ll, 4),
        # Positive skill means the model outperforms the market reference on out-of-sample outcomes
        "brier_skill_vs_market": round(mkt_brier - mod_brier, 5),
        "log_loss_skill_vs_market": round(mkt_ll - mod_ll, 5),
        "raw_accuracy_60plus": acc_60,
        "calibration_bins": compute_calibration_bins(p_clip, y_arr),
        "simulation": _simulate_dk_contracts(
            model_probs=p_clip,
            market_probs=m_clip,
            outcomes=y_arr,
            prob_sigmas=sig_arr,
            fee_per_contract=fee_per_contract,
            ev_first_mode=ev_first_mode,
            max_consensus_divergence=max_consensus_divergence,
        ),
    }


def run_walk_forward_backtest(
    sport: str = "all",
    fee_per_contract: float = 0.015,
    save_artifact: bool = True,
    ev_first_mode: bool = False,
) -> dict[str, Any]:
    """
    Strict 3-way chronological walk-forward evaluation for NFL and NBA:
      - Train: initial 55% of chronological games (expanding window)
      - Validation: middle 25% (55% -> 80%, for threshold & calibration diagnostics)
      - Locked Holdout: final 20% (80% -> 100%, examined strictly out-of-sample)

    Uses real historical closing lines whenever available (NFL `home_spread` + SQLite `odds_history`),
    never injecting artificial synthetic edge (`b2b_lag`) against the model's own predictions.
    """
    sp = sport.lower()
    results: dict[str, Any] = {}

    if sp in ("all", "nfl"):
        nfl_sched = NFLLoader().load_schedules()
        model = NFLGameModel()
        feat_df, _ = model.build_chronological_features(nfl_sched)
        done = feat_df.dropna(subset=["home_score", "away_score"]).copy()
        done = done[done["home_score"] != done["away_score"]].reset_index(drop=True)

        archived_nfl = _load_archived_closing_map("NFL")
        train_end = int(len(done) * 0.55)
        val_end = int(len(done) * 0.80)

        oos_probs: list[float] = []
        oos_mkt: list[float] = []
        oos_y: list[int] = []
        oos_sig: list[float] = []
        oos_is_holdout: list[bool] = []
        real_line_matches = 0

        # Expanding window refits every ~64 games (~4 NFL weeks)
        step = 64
        for start in range(train_end, len(done), step):
            end = min(len(done), start + step)
            train_slice = nfl_sched[
                nfl_sched["gameday"] < str(done.iloc[start]["gameday"])
            ]
            if len(train_slice.dropna(subset=["home_score"])) < 60:
                train_slice = nfl_sched.iloc[:start]
            fold_model = NFLGameModel()
            fold_model.fit(train_slice)

            test_slice = done.iloc[start:end]
            X_test = test_slice[NFLGameModel.FEATURE_COLS].to_numpy(dtype=float)
            assert fold_model.win_clf is not None
            assert fold_model.margin_reg is not None
            preds = fold_model.win_clf.predict_proba(X_test)[:, 1]
            margins = fold_model.margin_reg.predict(X_test)

            for pos_idx, (idx_r, p, em) in enumerate(zip(test_slice.index, preds, margins)):
                r = done.loc[idx_r]
                abs_pos = start + pos_idx
                gday = str(r["gameday"])[:10]
                h_t = str(r["home_team"]).upper()
                a_t = str(r["away_team"]).upper()

                # Strictly real historical line: archived sharp close -> real NFL spread -> causal Elo fallback
                arch_p = archived_nfl.get((gday, h_t, a_t))
                sp_line = r.get("home_spread")
                if arch_p is not None:
                    mkt_p = clamp_prob(arch_p)
                    real_line_matches += 1
                elif pd.notna(sp_line):
                    mkt_p = clamp_prob(inv_logit(-float(sp_line) * 0.145))
                    real_line_matches += 1
                else:
                    # Causal Elo-only proxy (zero synthetic edge, independent of fold_model.win_clf)
                    mkt_p = clamp_prob(inv_logit(float(r["elo_diff"]) * 0.145 + 0.18))

                from scipy.stats import norm as _norm

                m_wp = float(1.0 - _norm.cdf(0.0, loc=float(em), scale=fold_model.residual_std))
                sig_p = round(
                    min(0.10, max(0.012, math.hypot(fold_model.calibration_se, 0.5 * abs(float(p) - m_wp)))),
                    4,
                )

                oos_probs.append(float(p))
                oos_mkt.append(mkt_p)
                oos_y.append(int(float(r["home_score"]) > float(r["away_score"])))
                oos_sig.append(sig_p)
                oos_is_holdout.append(abs_pos >= val_end)

        p_arr = np.array(oos_probs, dtype=float)
        m_arr = np.array(oos_mkt, dtype=float)
        y_arr = np.array(oos_y, dtype=int)
        s_arr = np.array(oos_sig, dtype=float)
        ho_mask = np.array(oos_is_holdout, dtype=bool)
        val_mask = ~ho_mask

        overall = _evaluate_slice(
            p_arr=p_arr,
            m_arr=m_arr,
            y_arr=y_arr,
            sig_arr=s_arr,
            fee_per_contract=fee_per_contract,
            ev_first_mode=ev_first_mode,
        )
        results["nfl"] = {
            **overall,
            "split_protocol": {
                "train_games": train_end,
                "validation_games": int(np.sum(val_mask)),
                "holdout_games": int(np.sum(ho_mask)),
                "train_frac": 0.55,
                "validation_frac": 0.25,
                "holdout_frac": 0.20,
            },
            "market_price_source": (
                "REAL_CLOSING_LINES"
                if real_line_matches >= max(1, int(len(y_arr) * 0.5))
                else "PROXY_BASELINE"
            ),
            "real_closing_lines_matched": real_line_matches,
            "backtest_warning": (
                None
                if real_line_matches >= max(1, int(len(y_arr) * 0.5))
                else "Historical closing lines were sparse; benchmarked partially against causal Elo baseline."
            ),
            "validation": _evaluate_slice(
                p_arr=p_arr[val_mask],
                m_arr=m_arr[val_mask],
                y_arr=y_arr[val_mask],
                sig_arr=s_arr[val_mask],
                fee_per_contract=fee_per_contract,
                ev_first_mode=ev_first_mode,
            ),
            "holdout": _evaluate_slice(
                p_arr=p_arr[ho_mask],
                m_arr=m_arr[ho_mask],
                y_arr=y_arr[ho_mask],
                sig_arr=s_arr[ho_mask],
                fee_per_contract=fee_per_contract,
                ev_first_mode=ev_first_mode,
            ),
        }

    if sp in ("all", "nba"):
        nba_games = NBALoader().load_games()
        model_nba = NBAGameModel()
        feat_df, _ = model_nba.build_chronological_features(nba_games)
        done = feat_df.dropna(subset=["home_score", "away_score"]).copy()
        done = done[done["home_score"] != done["away_score"]].reset_index(drop=True)

        archived_nba = _load_archived_closing_map("NBA")
        train_end = int(len(done) * 0.55)
        val_end = int(len(done) * 0.80)

        oos_probs_nba: list[float] = []
        oos_mkt_nba: list[float] = []
        oos_y_nba: list[int] = []
        oos_sig_nba: list[float] = []
        oos_is_holdout_nba: list[bool] = []
        real_line_matches_nba = 0

        step = 120
        for start in range(train_end, len(done), step):
            end = min(len(done), start + step)
            cutoff_day = str(done.iloc[start]["gameday"])
            train_slice = nba_games[nba_games["gameday"] < cutoff_day]
            if len(train_slice) < 80:
                train_slice = nba_games.iloc[:start]
            fold_model = NBAGameModel()
            fold_model.fit(train_slice)

            test_slice = done.iloc[start:end]
            X_test = test_slice[NBAGameModel.FEATURE_COLS].to_numpy(dtype=float)
            assert fold_model.win_clf is not None
            assert fold_model.margin_reg is not None
            preds = fold_model.win_clf.predict_proba(X_test)[:, 1]
            margins = fold_model.margin_reg.predict(X_test)

            from scipy.stats import t as _student_t

            for pos_idx, (idx_r, p, em) in enumerate(zip(test_slice.index, preds, margins)):
                r = done.loc[idx_r]
                abs_pos = start + pos_idx
                gday = str(r["gameday"])[:10]
                h_t = str(r["home_team"]).upper()
                a_t = str(r["away_team"]).upper()

                # Strictly real archived closing line first; otherwise causal NetRtg-only baseline
                # (zero artificial B2B lag or model-derived synthetic market pricing!).
                arch_p = archived_nba.get((gday, h_t, a_t))
                if arch_p is not None:
                    mkt_p = clamp_prob(arch_p)
                    real_line_matches_nba += 1
                else:
                    mkt_p = clamp_prob(inv_logit(0.115 * float(r["net_rtg_diff"]) + 0.14))

                d_wp = float(
                    1.0 - _student_t.cdf(0.0, df=12, loc=float(em), scale=fold_model.margin_scale * 0.92)
                )
                sig_p = round(
                    min(0.10, max(0.012, math.hypot(fold_model.calibration_se, 0.5 * abs(float(p) - d_wp)))),
                    4,
                )

                oos_probs_nba.append(float(p))
                oos_mkt_nba.append(mkt_p)
                oos_y_nba.append(int(float(r["home_score"]) > float(r["away_score"])))
                oos_sig_nba.append(sig_p)
                oos_is_holdout_nba.append(abs_pos >= val_end)

        p_arr = np.array(oos_probs_nba, dtype=float)
        m_arr = np.array(oos_mkt_nba, dtype=float)
        y_arr = np.array(oos_y_nba, dtype=int)
        s_arr = np.array(oos_sig_nba, dtype=float)
        ho_mask = np.array(oos_is_holdout_nba, dtype=bool)
        val_mask = ~ho_mask

        has_real_nba = real_line_matches_nba >= max(1, int(len(y_arr) * 0.5))
        overall = _evaluate_slice(
            p_arr=p_arr,
            m_arr=m_arr,
            y_arr=y_arr,
            sig_arr=s_arr,
            fee_per_contract=fee_per_contract,
            ev_first_mode=ev_first_mode,
        )
        results["nba"] = {
            **overall,
            "split_protocol": {
                "train_games": train_end,
                "validation_games": int(np.sum(val_mask)),
                "holdout_games": int(np.sum(ho_mask)),
                "train_frac": 0.55,
                "validation_frac": 0.25,
                "holdout_frac": 0.20,
            },
            "market_price_source": (
                "REAL_CLOSING_LINES" if has_real_nba else "PROXY_BASELINE_NO_REAL_NBA_LINES"
            ),
            "real_closing_lines_matched": real_line_matches_nba,
            "backtest_warning": (
                None
                if has_real_nba
                else "nba_games.csv lacks historical sportsbook closing lines; NBA ROI is benchmarked against a zero-leakage NetRtg baseline until real closes accumulate in odds_history."
            ),
            "validation": _evaluate_slice(
                p_arr=p_arr[val_mask],
                m_arr=m_arr[val_mask],
                y_arr=y_arr[val_mask],
                sig_arr=s_arr[val_mask],
                fee_per_contract=fee_per_contract,
                ev_first_mode=ev_first_mode,
            ),
            "holdout": _evaluate_slice(
                p_arr=p_arr[ho_mask],
                m_arr=m_arr[ho_mask],
                y_arr=y_arr[ho_mask],
                sig_arr=s_arr[ho_mask],
                fee_per_contract=fee_per_contract,
                ev_first_mode=ev_first_mode,
            ),
        }

    if save_artifact:
        out_path: Path = get_settings().models_dir / "backtest_metrics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def run_traditional_sportsbook_backtest(
    sport: str = "all",
    *,
    regime: str = "standard",
    arb_rounding: float = 1.0,
    include_dkex_cross: bool = True,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper executing the full Traditional DK/FD strategy walk-forward backtest."""
    from src.backtest.sportsbook_backtest import run_sportsbook_backtest

    return run_sportsbook_backtest(
        sport=sport,
        regime=regime,
        arb_rounding=arb_rounding,
        include_dkex_cross=include_dkex_cross,
        save_artifact=save_artifact,
    )
