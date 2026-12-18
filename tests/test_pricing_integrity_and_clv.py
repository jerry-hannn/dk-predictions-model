"""Tests for Phase 1 (Pricing Integrity) and Phase 2 (Odds Archiving, Automated CLV & Significance)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.data.odds_client import (
    OddsClient,
    SHARP_BOOK_KEYS,
    devig_american_pair,
    devig_american_pair_conservative,
    devig_pair_diagnostics,
)
from src.engine.dk_math import evaluate_single_side, evaluate_two_way_contract
from src.engine.recommender import ModelHub
from src.engine.sportsbook_math import evaluate_sportsbook_side
from src.storage.db import Database
from src.web.app import app


def test_sharp_book_allowlist_excludes_soft_retail_books() -> None:
    """True sharp-only consensus must exclude BetMGM/Caesars when Pinnacle/LowVig exist."""
    odds_events = [
        {
            "id": "evt_sharp_1",
            "home_team": "Boston Celtics",
            "away_team": "Miami Heat",
            "commence_time": "2026-12-20T00:00:00Z",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -200},
                                {"name": "Miami Heat", "price": 176},
                            ],
                        }
                    ],
                },
                {
                    "key": "betmgm",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -120},
                                {"name": "Miami Heat", "price": 100},
                            ],
                        }
                    ],
                },
                {
                    "key": "draftkings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -175},
                                {"name": "Miami Heat", "price": 150},
                            ],
                        }
                    ],
                },
            ],
        }
    ]
    cons = OddsClient.extract_consensus(odds_events, "Boston Celtics", "Miami Heat")
    assert cons is not None
    assert cons["sharp_reference_tier"] == "SHARP"
    assert cons["true_sharp_books_count"] == 1
    assert cons["sharp_books_list"] == ["pinnacle"]
    # Pinnacle alone (-200/+176) de-vigs to ~65.4%, NOT pulled down by BetMGM (-120/+100 -> 53.5%)
    pin_p, _ = devig_american_pair(-200, 176, method="shin")
    assert abs(cons["sharp_only_home_win_prob"] - round(pin_p, 4)) < 1e-4
    assert cons["h2h_prob_dispersion"] > 0.03

    # Fallback when zero true sharp books are present
    retail_only = [
        {
            **odds_events[0],
            "bookmakers": [b for b in odds_events[0]["bookmakers"] if b["key"] not in SHARP_BOOK_KEYS],
        }
    ]
    cons_retail = OddsClient.extract_consensus(retail_only, "Boston Celtics", "Miami Heat")
    assert cons_retail is not None
    assert cons_retail["sharp_reference_tier"] == "RETAIL_EX_DKFD"
    assert cons_retail["true_sharp_books_count"] == 0
    assert cons_retail["sharp_books_list"] == []


def test_conservative_dual_shin_power_devig_on_lopsided_market() -> None:
    """On lopsided markets, conservative de-vig takes min(Shin, Power) per side."""
    # Balanced market: Shin and Power agree tightly
    eq_a, eq_b, eq_spread = devig_american_pair_conservative(-110, -110)
    assert abs(eq_a - 0.50) < 1e-4
    assert abs(eq_b - 0.50) < 1e-4
    assert eq_spread < 1e-4

    # Lopsided market (-450 / +340): Shin and Power diverge slightly; conservative uses lower bound
    shin_a, shin_b = devig_american_pair(-450, 340, method="shin")
    pow_a, pow_b = devig_american_pair(-450, 340, method="power")
    cons_a, cons_b, spread = devig_american_pair_conservative(-450, 340)
    assert spread > 0.0
    assert abs(cons_a - min(shin_a, pow_a)) < 1e-6
    assert abs(cons_b - min(shin_b, pow_b)) < 1e-6
    assert cons_a + cons_b < 1.0  # Intentional uncertainty cushion

    diag = devig_pair_diagnostics(0.8182, 0.2273)
    assert diag["is_lopsided"] is True
    assert float(diag["overround"]) > 0.04


def test_consensus_divergence_circuit_breaker_and_dkex_clv_guard() -> None:
    """Large disagreement with sharp consensus or negative CLV vs sharp must trigger PASS."""
    # Model claims 74% while sharp consensus is 60% (+14pp divergence > 10pp limit)
    blocked = evaluate_single_side(
        side="YES",
        side_true_prob=0.74,
        contract_price=0.62,
        fee_per_contract=0.015,
        anchor_prob=0.60,
        max_consensus_divergence=0.10,
    )
    assert blocked.divergence_blocked is True
    assert blocked.confidence_tier == "PASS"
    assert blocked.recommended_contracts == 0
    assert abs((blocked.consensus_divergence or 0.0) - 0.14) < 1e-4

    # Sharp-alignment CLV guard: paying 66.5c all-in when sharp anchor is 62% (-4.5pp CLV)
    clv_blocked = evaluate_single_side(
        side="YES",
        side_true_prob=0.70,
        contract_price=0.65,
        fee_per_contract=0.015,
        anchor_prob=0.62,
        max_consensus_divergence=0.10,
        max_neg_clv=0.02,
    )
    assert clv_blocked.clv_guard_blocked is True
    assert clv_blocked.confidence_tier == "PASS"
    assert clv_blocked.recommended_contracts == 0

    # Sportsbook mode consensus-divergence circuit breaker
    sb_blocked = evaluate_sportsbook_side(
        book="DRAFTKINGS",
        side="HOME",
        side_true_prob=0.72,
        american_odds=-140,
        anchor_prob=0.59,
        max_consensus_divergence=0.10,
    )
    assert sb_blocked.divergence_blocked is True
    assert sb_blocked.confidence_tier == "PASS"
    assert sb_blocked.recommended_stake == 0.0


def test_ev_first_mode_unlocks_positive_ev_underdogs() -> None:
    """EV-first mode allows +EV underdogs (15c-59c contracts) that 60% hit-rate mode rejects."""
    # Standard mode rejects 34% underdog even with +7.5c net edge (+28.3% ROI)
    std_eval = evaluate_single_side(
        side="YES",
        side_true_prob=0.34,
        contract_price=0.25,
        fee_per_contract=0.015,
        bankroll=1000.0,
        anchor_prob=0.31,
        ev_first_mode=False,
    )
    assert std_eval.confidence_tier == "PASS"
    assert std_eval.recommended_contracts == 0

    # EV-first mode scores by ROI + edge and sizes cleanly via Quarter-Kelly
    ev_eval = evaluate_single_side(
        side="YES",
        side_true_prob=0.34,
        contract_price=0.25,
        fee_per_contract=0.015,
        bankroll=1000.0,
        anchor_prob=0.31,
        ev_first_mode=True,
    )
    assert ev_eval.confidence_tier in ("A+", "A", "B")
    assert ev_eval.recommended_contracts > 0
    assert ev_eval.roi_pct > 0.25

    # Two-way contract in EV-first mode picks the +EV underdog side over an overpriced favorite
    best, yes_ev, no_ev = evaluate_two_way_contract(
        yes_true_prob=0.34,
        yes_ask_price=0.25,
        no_ask_price=0.76,
        fee_per_contract=0.015,
        bankroll=1000.0,
        yes_anchor_prob=0.31,
        ev_first_mode=True,
    )
    assert best.side == "YES"
    assert yes_ev.confidence_tier != "PASS"
    assert no_ev.confidence_tier == "PASS"


def test_odds_history_archiving_and_prestart_sharp_close(tmp_path: Path) -> None:
    """Archive multi-book snapshots and fetch strictly pre-start normalized sharp close."""
    db = Database(tmp_path / "clv.sqlite3")
    commence_ts = 1_800_000_000.0

    pre_payload = [
        {
            "id": "odds_ev_1",
            "home_team": "Kansas City Chiefs",
            "away_team": "Buffalo Bills",
            "commence_time": datetime.fromtimestamp(commence_ts, tz=timezone.utc).isoformat(),
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Kansas City Chiefs", "price": -150},
                                {"name": "Buffalo Bills", "price": 134},
                            ],
                        }
                    ],
                },
                {
                    "key": "draftkings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Kansas City Chiefs", "price": -130},
                                {"name": "Buffalo Bills", "price": 110},
                            ],
                        }
                    ],
                },
            ],
        }
    ]
    inserted = db.record_odds_snapshot(
        "NFL", pre_payload, recorded_at=commence_ts - 300.0, min_interval_seconds=60.0
    )
    assert inserted == 2

    # Throttled duplicate within 60s should insert 0 rows
    dup = db.record_odds_snapshot(
        "NFL", pre_payload, recorded_at=commence_ts - 280.0, min_interval_seconds=60.0
    )
    assert dup == 0

    # Post-start live movement must NOT contaminate the pre-start closing lookup
    live_payload = [
        {
            **pre_payload[0],
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Kansas City Chiefs", "price": -500},
                                {"name": "Buffalo Bills", "price": 400},
                            ],
                        }
                    ],
                }
            ],
        }
    ]
    db.record_odds_snapshot(
        "NFL", live_payload, recorded_at=commence_ts + 600.0, min_interval_seconds=60.0
    )

    pre_close = db.get_latest_prestart_sharp_close(
        sport="NFL",
        home_team="Kansas City Chiefs",
        away_team="Buffalo Bills",
        market_type="h2h",
        commence_cutoff_ts=commence_ts,
    )
    assert pre_close is not None
    assert pre_close["source_tier"] == "SHARP"
    expected_p, _ = devig_american_pair(-150, 134, method="shin")
    assert abs(pre_close["closing_prob_a"] - round(expected_p, 4)) < 1e-4

    stats = db.get_odds_history_stats()
    assert stats["total_snapshots"] == 3
    assert stats["events_tracked"] == 1
    assert stats["sharp_snapshots"] == 2


def test_automated_clv_capture_and_significance_metrics(tmp_path: Path) -> None:
    """Automated CLV stamps predictions & trades, and ledger computes t-stat & sample size."""
    db = Database(tmp_path / "ledger_clv.sqlite3")

    # Save a prediction snapshot
    db.save_predictions(
        [
            {
                "pick_id": "2026-12-17:NBA:evt100:winner",
                "slate_date": "2026-12-17",
                "sport": "NBA",
                "event_id": "evt100",
                "event_name": "Miami Heat @ Boston Celtics",
                "start_time": "2026-12-17T23:00:00Z",
                "market_type": "Moneyline",
                "selection_label": "BOS to Win (Outright)",
                "recommended_side": "YES",
                "contract_price": 0.56,
                "fee_per_contract": 0.015,
                "model_prob": 0.64,
                "market_prob": 0.58,
                "conservative_prob": 0.62,
                "net_edge": 0.065,
                "ev_per_contract": 0.065,
                "roi_pct": 0.113,
                "fair_entry_max_price": 0.60,
                "fair_midgame_exit_price": 0.648,
                "recommended_contracts": 20,
                "recommended_outlay": 11.5,
                "confidence_score": 85,
                "confidence_tier": "A+",
                "drivers": [],
            }
        ]
    )

    # Log 6 trades with consistent positive CLV so t-stat & significance can be verified
    for i in range(6):
        tr = db.log_trade(
            created_at="2026-12-17 12:00",
            sport="NBA",
            event_name="Miami Heat @ Boston Celtics" if i == 0 else f"Game {i}",
            event_id="evt100" if i == 0 else f"evt_{i}",
            market_type="Moneyline",
            selection_label="BOS to Win",
            side="YES",
            entry_price=0.55,
            fee_per_contract=0.015,
            contracts=10,
            model_prob=0.64,
            fair_exit_price=0.65,
            entry_anchor_prob=0.58,
        )
        if i > 0:
            db.update_trade(
                tr["id"],
                status="WON" if i % 2 == 1 else "LOST",
                closing_sharp_prob=0.61 + (i * 0.004),
            )

    # Trigger automated closing-line capture for evt100 (updates prediction + trade #1)
    cap = db.capture_closing_line_for_event(
        sport="NBA",
        event_id="evt100",
        event_name="Miami Heat @ Boston Celtics",
        home_abbr="BOS",
        away_abbr="MIA",
        sharp_home_win_prob=0.635,
    )
    assert cap["predictions_updated"] == 1
    assert cap["trades_updated"] == 1

    pred_clv = db.predictions_clv_summary(sport="NBA")
    assert pred_clv["captured_count"] == 1
    # 0.635 close - (0.56 + 0.015) all-in = +0.060 (+6.0c)
    assert abs(pred_clv["avg_clv_prob_shift"] - 0.06) < 1e-4
    assert pred_clv["positive_clv_rate"] == 1.0

    # Verify Shin-normalized closing odds pair in update_trade
    sb_trade = db.log_trade(
        created_at="2026-12-17 12:05",
        sport="NFL",
        event_name="Bills @ Chiefs",
        market_type="Moneyline",
        selection_label="Chiefs ML",
        side="HOME",
        venue="DRAFTKINGS",
        odds_american=-115,
        stake=50.0,
        model_prob=0.57,
    )
    settled_sb = db.update_trade(
        sb_trade["id"],
        status="WON",
        closing_odds_american=-125,
        closing_opp_odds_american=105,
    )
    assert settled_sb is not None
    expected_shin_close, _ = devig_american_pair(-125, 105, method="shin")
    assert abs(settled_sb["closing_sharp_prob"] - round(expected_shin_close, 4)) < 1e-4

    # Verify ledger statistical CLV & sample-size telemetry
    summary = db.ledger_summary(starting_bankroll=1000.0)
    assert summary["clv_sample_count"] == 7
    assert summary["avg_clv_net_cents"] > 0.0
    assert summary["avg_clv_price_ratio"] > 0.0
    assert summary["clv_t_stat"] is not None and summary["clv_t_stat"] > 2.0
    assert summary["clv_p_value"] is not None and summary["clv_p_value"] < 0.05
    assert summary["required_bets_1pct"] is not None and summary["required_bets_1pct"] > 0
    assert summary["sample_benchmarks"]["edge_3pct"] > summary["sample_benchmarks"]["edge_5pct"]


def test_api_phase1_config_and_clv_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /api/config persistence for Phase 1 flags and /api/clv/summary & /api/clv/capture."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "api_p12.sqlite3"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    client = TestClient(app)

    r_save = client.post(
        "/api/config",
        json={
            "include_sharp_eu_books": True,
            "ev_first_mode": True,
            "max_consensus_divergence": 0.08,
            "min_win_prob": 0.25,
        },
    )
    assert r_save.status_code == 200
    cfg = r_save.json()
    assert cfg["include_sharp_eu_books"] is True
    assert cfg["ev_first_mode"] is True
    assert abs(cfg["max_consensus_divergence"] - 0.08) < 1e-4
    assert abs(cfg["min_win_prob"] - 0.25) < 1e-4
    assert "odds_history_stats" in cfg

    # Verify /api/evaluate-contract respects EV-first mode on underdogs
    r_eval = client.post(
        "/api/evaluate-contract",
        json={
            "yes_true_prob": 0.35,
            "side": "YES",
            "contract_price": 0.26,
            "fee_per_contract": 0.015,
            "bankroll": 500.0,
            "min_win_prob": 0.25,
            "ev_first_mode": True,
        },
    )
    assert r_eval.status_code == 200
    ev_body = r_eval.json()
    assert ev_body["confidence_tier"] != "PASS"
    assert ev_body["recommended_contracts"] > 0

    # Verify /api/clv/summary endpoint
    r_clv = client.get("/api/clv/summary")
    assert r_clv.status_code == 200
    clv_body = r_clv.json()
    assert "ledger" in clv_body
    assert "predictions_clv" in clv_body
    assert "odds_history" in clv_body

    # Verify /api/clv/capture endpoint runs cleanly with mocked closing event
    soon_iso = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    monkeypatch.setattr(
        ModelHub,
        "capture_closing_lines",
        lambda self, sport="all", target_date=None, window_minutes=20.0: {
            "events_captured": 1,
            "predictions_updated": 1,
            "trades_updated": 0,
            "window": window_minutes,
            "checked_at": soon_iso,
        },
    )
    r_cap = client.post("/api/clv/capture?sport=nba")
    assert r_cap.status_code == 200
    assert r_cap.json()["captured"]["events_captured"] == 1
