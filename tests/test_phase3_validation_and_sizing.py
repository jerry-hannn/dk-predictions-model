"""Tests for Phase 3 (Empirical sigma_p error-band gating, correlated same-game sizing, compounded combo margin, and Train/Val/Holdout walk-forward backtest)."""

from __future__ import annotations

from pathlib import Path

from src.backtest.walk_forward import run_walk_forward_backtest
from src.config import Settings
from src.data.nba_loader import NBALoader
from src.data.nfl_loader import NFLLoader
from src.engine.dk_math import evaluate_single_side
from src.engine.parlay_math import (
    ParlayLeg,
    compute_correlated_same_game_scales,
    evaluate_predictions_parlay,
    evaluate_sportsbook_parlay,
)
from src.engine.recommender import ModelHub
from src.engine.sportsbook_math import evaluate_sportsbook_side
from src.models.nba_game import NBAGameModel
from src.models.nfl_game import NFLGameModel
from src.storage.db import Database


def test_empirical_prob_sigma_widens_with_injury_uncertainty() -> None:
    """NFL & NBA models emit bounded empirical prob_sigma that widens when star status is Questionable."""
    nfl_sched = NFLLoader.generate_synthetic_nfl_schedules(seed=42)
    nfl_m = NFLGameModel()
    fit_nfl = nfl_m.fit(nfl_sched)
    assert 0.010 <= fit_nfl["calibration_se"] <= 0.050

    clean_pred = nfl_m.predict_matchup(home_team="KC", away_team="BUF", spread_line=-2.5, total_line=48.5)
    uncertain_pred = nfl_m.predict_matchup(
        home_team="KC",
        away_team="BUF",
        spread_line=-2.5,
        total_line=48.5,
        injuries_by_team={"KC": [{"player_name": "Patrick Mahomes", "position": "QB", "status": "Questionable"}]},
    )
    assert 0.010 <= clean_pred.prob_sigma <= 0.12
    assert uncertain_pred.prob_sigma > clean_pred.prob_sigma

    nba_games = NBALoader.generate_synthetic_nba_games(seed=99)
    nba_logs = NBALoader.generate_synthetic_nba_player_logs(seed=99)
    nba_m = NBAGameModel()
    fit_nba = nba_m.fit(nba_games, player_logs=nba_logs)
    assert 0.010 <= fit_nba["calibration_se"] <= 0.050
    nba_pred = nba_m.predict_matchup(home_team="BOS", away_team="LAL", spread_line=-4.5, total_line=224.5)
    assert 0.010 <= nba_pred.prob_sigma <= 0.12


def test_empirical_error_band_gate_blocks_noise_and_passes_signal() -> None:
    """Section 03 error-band gate blocks edges inside sigma_p and passes edges outside sigma_p."""
    # Gap (+3.0pp) sits INSIDE a wide 4.5pp error band -> blocked
    wide_err = evaluate_single_side(
        side="YES",
        side_true_prob=0.665,
        contract_price=0.62,
        fee_per_contract=0.015,
        bankroll=1000.0,
        anchor_prob=0.64,
        model_error_sigma=0.045,
        error_band_z=1.0,
    )
    assert wide_err.error_band_blocked is True
    assert wide_err.confidence_tier == "PASS"
    assert wide_err.recommended_contracts == 0
    assert wide_err.edge_z_score is not None and wide_err.edge_z_score < 1.0

    # Same +3.0pp gap sits OUTSIDE a tight 1.8pp error band -> qualifies
    tight_err = evaluate_single_side(
        side="YES",
        side_true_prob=0.665,
        contract_price=0.62,
        fee_per_contract=0.015,
        bankroll=1000.0,
        anchor_prob=0.64,
        model_error_sigma=0.018,
        error_band_z=1.0,
    )
    assert tight_err.error_band_blocked is False
    assert tight_err.confidence_tier != "PASS"
    assert tight_err.recommended_contracts > 0
    assert tight_err.edge_z_score is not None and tight_err.edge_z_score > 1.5

    # Sportsbook error-band gate
    sb_wide = evaluate_sportsbook_side(
        book="DRAFTKINGS",
        side="HOME",
        side_true_prob=0.58,
        american_odds=-120,  # implied 54.55% -> +3.45pp prob_edge
        anchor_prob=0.56,
        model_error_sigma=0.045,
        error_band_z=1.0,
    )
    assert sb_wide.error_band_blocked is True
    assert sb_wide.confidence_tier == "PASS"
    assert sb_wide.recommended_stake == 0.0


def test_correlated_same_game_sizing_and_open_ledger_awareness(tmp_path: Path) -> None:
    """Strongly correlated ML+Spread tightens more than near-orthogonal ML+Total, and respects open ledger exposure."""
    ml_leg = ParlayLeg(
        leg_id="ev1:ml",
        sport="NBA",
        event_id="ev1",
        event_name="LAL @ BOS",
        short_name="LAL @ BOS",
        market_type="Moneyline",
        selection_label="BOS to Win",
        side="YES",
        model_prob=0.68,
    )
    spread_leg = ParlayLeg(
        leg_id="ev1:sp",
        sport="NBA",
        event_id="ev1",
        event_name="LAL @ BOS",
        short_name="LAL @ BOS",
        market_type="Spread",
        selection_label="BOS -4.5 Cover",
        side="YES",
        model_prob=0.63,
    )
    total_leg = ParlayLeg(
        leg_id="ev1:tot",
        sport="NBA",
        event_id="ev1",
        event_name="LAL @ BOS",
        short_name="LAL @ BOS",
        market_type="Total",
        selection_label="Over 224.5 Total Points",
        side="YES",
        model_prob=0.62,
    )

    # $40 + $40 on same game with $60 budget:
    # ML + same-team Spread (rho=+0.78) has much higher effective risk -> smaller scale factor
    scale_corr, diag_corr = compute_correlated_same_game_scales(
        [ml_leg, spread_leg], [40.0, 40.0], max_game_dollars=60.0
    )
    scale_orth, diag_orth = compute_correlated_same_game_scales(
        [ml_leg, total_leg], [40.0, 40.0], max_game_dollars=60.0
    )
    assert diag_corr["max_pair_correlation"] > 0.70
    assert scale_corr < scale_orth
    assert diag_corr["effective_risk_after"] <= 60.05

    # Open ledger position on ev1 reduces remaining budget for new picks in ModelHub._apply_same_game_caps
    db = Database(tmp_path / "corr_cap.sqlite3")
    db.log_trade(
        created_at="2026-12-17 12:00",
        sport="NBA",
        event_name="LAL @ BOS",
        event_id="ev1",
        market_type="Moneyline",
        selection_label="BOS to Win",
        side="YES",
        entry_price=0.585,
        fee_per_contract=0.015,
        contracts=100,  # $60.00 already open on ev1 (hits full 6% of $1,000 bankroll!)
        model_prob=0.68,
        fair_exit_price=0.68,
    )
    hub = ModelHub(settings=Settings(bankroll=1000.0, db_path=db.db_path), db=db)
    picks = [
        {
            "pick_id": "2026-12-17:NBA:ev1:spread",
            "sport": "NBA",
            "event_id": "ev1",
            "event_name": "LAL @ BOS",
            "short_name": "LAL @ BOS",
            "market_type": "Spread",
            "selection_label": "BOS -4.5 Cover",
            "recommended_side": "YES",
            "model_prob": 0.64,
            "all_in_cost": 0.58,
            "recommended_contracts": 50,
            "recommended_outlay": 29.0,
            "confidence_tier": "A",
            "drivers": ["Test driver"],
        }
    ]
    hub._apply_same_game_caps(picks, bankroll=1000.0)
    assert picks[0]["recommended_contracts"] == 0
    assert picks[0]["confidence_tier"] == "PASS"
    assert picks[0]["same_game_corr_scale"] == 0.0


def test_compounded_combo_margin_matches_section_07_formula() -> None:
    """3 fair 50% legs priced at -120 (decimal 1.8333) compound to ~23.0% house margin."""
    legs = [
        ParlayLeg(
            leg_id=f"leg_{i}",
            sport="NBA",
            event_id=f"ev_{i}",
            event_name=f"Game {i}",
            market_type="Spread",
            selection_label=f"Team {i} -2.5",
            side="HOME",
            model_prob=0.50,
            anchor_prob=0.50,
            american_odds=-120,
            contract_price=0.53,
            fee_per_contract=0.015,
        )
        for i in range(3)
    ]
    sb_res = evaluate_sportsbook_parlay(legs, bankroll=1000.0)
    # 1 - (0.5 * 1.83333)^3 = 1 - 0.91667^3 = 0.2297 (~23.0%)
    assert abs(sb_res["compounded_margin_pct"] - 0.2297) < 0.005

    dk_res = evaluate_predictions_parlay(legs, bankroll=1000.0)
    assert dk_res["compounded_margin_pct"] > 0.20


def test_walk_forward_backtest_has_train_val_holdout_and_real_line_disclosure(
    tmp_path: Path, monkeypatch
) -> None:
    """Walk-forward backtest produces Train/Val/Holdout splits, market skill scores, and honest NBA disclosure."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "wf.sqlite3"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))

    res = run_walk_forward_backtest(sport="all", save_artifact=False)
    for lg in ("nfl", "nba"):
        info = res[lg]
        assert info["oos_games"] > 50
        assert info["split_protocol"]["holdout_games"] > 0
        assert info["split_protocol"]["validation_games"] > 0
        assert info["holdout"]["oos_games"] == info["split_protocol"]["holdout_games"]
        assert info["validation"]["oos_games"] == info["split_protocol"]["validation_games"]
        assert info["brier_skill_vs_market"] is not None
        assert info["log_loss_skill_vs_market"] is not None
        assert info["simulation"]["required_bets_1pct"] > 0

    # NFL uses real historical spreads; NBA explicitly discloses proxy baseline when no archived lines exist
    assert res["nfl"]["market_price_source"] == "REAL_CLOSING_LINES"
    assert res["nba"]["market_price_source"] == "PROXY_BASELINE_NO_REAL_NBA_LINES"
    assert res["nba"]["backtest_warning"] is not None


def test_human_actionable_dkex_and_sportsbook_plans() -> None:
    """Action plans give plain-English entry, walk-away, and mathematically exact take-profit/hedge targets."""
    from src.engine.dk_math import build_dkex_action_plan
    from src.engine.sportsbook_math import american_to_decimal, build_sportsbook_action_plan

    # DKeX actionable BET
    dk_eval = evaluate_single_side(
        side="YES",
        side_true_prob=0.68,
        contract_price=0.60,
        fee_per_contract=0.015,
        bankroll=1000.0,
        anchor_prob=0.66,
        model_error_sigma=0.020,
    ).to_dict()
    dk_plan = build_dkex_action_plan(dk_eval)
    assert dk_plan["verdict"] == "BET"
    assert "Buy " in dk_plan["how_to_bet"]
    assert "limit ≤" in dk_plan["how_to_bet"]
    assert dk_plan["early_take_profit_price"] > dk_eval["all_in_cost"] + 0.015
    assert dk_plan["early_take_profit_roi_pct"] > 0.0
    assert dk_plan["live_lock_price"] >= dk_plan["early_take_profit_price"]

    # DKeX divergence-blocked PASS explains why to wait
    div_eval = evaluate_single_side(
        side="YES",
        side_true_prob=0.78,
        contract_price=0.60,
        fee_per_contract=0.015,
        anchor_prob=0.58,
        max_consensus_divergence=0.10,
    ).to_dict()
    div_plan = build_dkex_action_plan(div_eval)
    assert div_plan["verdict"] == "PASS"
    assert "injury or lineup news" in div_plan["how_to_bet"].lower()

    # Sportsbook actionable BET: verify live profit-lock hedge pays identical guaranteed profit on both outcomes
    sb_eval = evaluate_sportsbook_side(
        book="DRAFTKINGS",
        side="HOME",
        side_true_prob=0.59,
        american_odds=-110,
        bankroll=1000.0,
        anchor_prob=0.58,
        model_error_sigma=0.020,
    ).to_dict()
    sb_plan = build_sportsbook_action_plan(sb_eval)
    assert sb_plan["verdict"] == "BET"
    assert "DraftKings" in sb_plan["how_to_bet"]
    assert "hedge $" in sb_plan["take_profit"]

    stake = sb_eval["recommended_stake"]
    d_orig = american_to_decimal(sb_eval["american_odds"])
    d_hedge = american_to_decimal(sb_plan["profit_lock_hedge_odds"])
    h_stake = sb_plan["profit_lock_hedge_stake"]
    profit_if_orig_wins = stake * d_orig - (stake + h_stake)
    profit_if_hedge_wins = h_stake * d_hedge - (stake + h_stake)
    assert profit_if_orig_wins > 0
    assert profit_if_hedge_wins > 0
    # American-odds integer rounding keeps both sides within ~$0.30 of target locked profit
    assert abs(profit_if_orig_wins - sb_plan["profit_lock_dollars"]) < 0.35
    assert abs(profit_if_hedge_wins - sb_plan["profit_lock_dollars"]) < 0.35

