"""DraftKings Predictions (DKeX) event-contract pricing, fee, and Kelly math."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal

Side = Literal["YES", "NO"]
Tier = Literal["A+", "A", "B", "PASS"]


def normalize_player_name(name: str) -> str:
    """Canonical ASCII player key stripping diacritics, punctuation, and generational suffixes."""
    folded = (
        unicodedata.normalize("NFKD", str(name or ""))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    cleaned = re.sub(r"[^a-z0-9\s]", " ", folded)
    tokens = [t for t in cleaned.split() if t not in ("jr", "sr", "ii", "iii", "iv", "v")]
    return " ".join(tokens)


def clamp_prob(p: float, eps: float = 1e-4) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def logit(p: float) -> float:
    p_c = clamp_prob(p)
    return math.log(p_c / (1.0 - p_c))


def inv_logit(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def american_to_implied_prob(american_odds: float) -> float:
    """Convert standard American odds (-150, +130) to raw implied probability."""
    if american_odds == 0:
        raise ValueError("American odds cannot be 0.")
    if american_odds < 0:
        return (-american_odds) / ((-american_odds) + 100.0)
    return 100.0 / (american_odds + 100.0)


def prob_to_american_odds(prob: float) -> int:
    """Convert probability (0, 1) or DKeX contract price ($0.01-$0.99) to American odds."""
    p = clamp_prob(prob, 0.005)
    if abs(p - 0.5) < 1e-6:
        return 100
    if p > 0.5:
        return -int(round((p / (1.0 - p)) * 100.0))
    return int(round(((1.0 - p) / p) * 100.0))


def shrink_probability(
    model_prob: float,
    anchor_prob: float | None = None,
    uncertainty: float = 0.12,
) -> float:
    """Shrink probability slightly toward anchor (or 0.50) for conservative Kelly sizing."""
    target = anchor_prob if anchor_prob is not None else 0.50
    u = max(0.0, min(0.50, uncertainty))
    return clamp_prob((1.0 - u) * model_prob + u * target)


def compute_confidence_score(
    *,
    win_prob: float,
    net_edge: float,
    agreement_score: float = 0.80,
    injury_clarity: float = 1.0,
    min_win_prob: float = 0.60,
    min_net_edge: float = 0.025,
    ev_first_mode: bool = False,
    roi_pct: float = 0.0,
) -> tuple[int, Tier]:
    """Compute a 0-100 composite confidence score and tier (A+, A, B, PASS)."""
    if ev_first_mode:
        # Price/EV-first mode: decouple hit-rate bias from valuation so mispriced underdogs
        # and 15c-59c contracts qualify purely on fee-adjusted ROI, edge, and agreement.
        roi_pts = max(0.0, min(48.0, (roi_pct / 0.12) * 48.0))
        edge_pts = max(0.0, min(24.0, (net_edge / 0.060) * 24.0))
        agree_pts = max(0.0, min(16.0, agreement_score * 16.0))
        inj_pts = max(0.0, min(12.0, injury_clarity * 12.0))
        score = max(0, min(100, int(round(roi_pts + edge_pts + agree_pts + inj_pts))))

        eff_min_prob = min(min_win_prob, 0.15)
        if win_prob < eff_min_prob or net_edge < min_net_edge or roi_pct < 0.03:
            return min(score, 59), "PASS"

        if score >= 76 and roi_pct >= 0.08 and net_edge >= 0.035:
            return max(score, 85), "A+"
        if score >= 66 and roi_pct >= 0.05 and net_edge >= 0.025:
            return max(score, 72), "A"
        return max(score, 60), "B"

    # Standard mode (high-win-rate + edge filter):
    # 1. Win probability strength (0 - 45 pts): 50% -> 10, 60% -> 26, 70% -> 38, 80% -> 45
    prob_pts = max(0.0, min(45.0, (win_prob - 0.45) / 0.35 * 45.0))
    # 2. Fee-adjusted net edge (0 - 35 pts): 0% -> 0, 2.5% -> 16, 5% -> 28, 8%+ -> 35
    edge_pts = max(0.0, min(35.0, (net_edge / 0.075) * 35.0))
    # 3. Model-market agreement & sample stability (0 - 12 pts)
    agree_pts = max(0.0, min(12.0, agreement_score * 12.0))
    # 4. Injury report clarity (0 - 8 pts)
    inj_pts = max(0.0, min(8.0, injury_clarity * 8.0))

    raw_score = int(round(prob_pts + edge_pts + agree_pts + inj_pts))
    score = max(0, min(100, raw_score))

    if win_prob < min_win_prob or net_edge < min_net_edge:
        return min(score, 59), "PASS"

    if score >= 78 and win_prob >= 0.65 and net_edge >= 0.040:
        return max(score, 85), "A+"
    if score >= 70 and win_prob >= 0.62 and net_edge >= 0.030:
        return max(score, 72), "A"
    return max(score, 60), "B"


@dataclass(frozen=True)
class ContractEvaluation:
    side: Side
    contract_price: float
    fee_per_contract: float
    all_in_cost: float
    breakeven_prob: float
    model_prob: float
    conservative_prob: float
    net_edge: float
    ev_per_contract: float
    roi_pct: float
    fair_entry_max_price: float
    fair_midgame_exit_price: float
    kelly_fraction_applied: float
    recommended_contracts: int
    recommended_outlay: float
    american_equivalent: int
    confidence_score: int
    confidence_tier: Tier
    consensus_divergence: float | None = None
    divergence_blocked: bool = False
    clv_guard_blocked: bool = False
    prob_sigma: float | None = None
    edge_z_score: float | None = None
    error_band_blocked: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_single_side(
    *,
    side: Side,
    side_true_prob: float,
    contract_price: float,
    fee_per_contract: float = 0.015,
    bankroll: float = 1000.0,
    kelly_multiplier: float = 0.25,
    max_bet_pct: float = 0.04,
    min_win_prob: float = 0.60,
    min_net_edge: float = 0.025,
    anchor_prob: float | None = None,
    uncertainty: float = 0.12,
    injury_clarity: float = 1.0,
    ev_first_mode: bool = False,
    max_consensus_divergence: float | None = None,
    max_neg_clv: float | None = None,
    devig_uncertainty: float = 0.0,
    model_error_sigma: float | None = None,
    error_band_z: float = 1.0,
) -> ContractEvaluation:
    """Evaluate a specific YES or NO DraftKings Predictions binary event contract ($1 payout)."""
    price = round(max(0.01, min(0.99, float(contract_price))), 4)
    fee = round(max(0.0, float(fee_per_contract)), 4)
    all_in_cost = round(price + fee, 4)
    p_true = round(clamp_prob(side_true_prob), 4)

    # Conservative probability shrunk toward anchor/50%, cushioned for Shin/Power de-vig spread
    # and empirical model probability error sigma_p when available.
    devig_pad = max(0.0, min(0.05, float(devig_uncertainty)))
    sigma_p = (
        round(max(0.005, min(0.15, float(model_error_sigma))), 4)
        if model_error_sigma is not None and float(model_error_sigma) > 0.0
        else None
    )
    shrunk_p = shrink_probability(p_true, anchor_prob=anchor_prob, uncertainty=uncertainty) - devig_pad
    if sigma_p is not None:
        shrunk_p = min(shrunk_p, p_true - 0.5 * sigma_p - devig_pad)
    p_cons = round(clamp_prob(shrunk_p), 4)

    # On a $1.00 binary contract, break-even win probability equals total cost basis
    breakeven_prob = round(min(1.0, all_in_cost), 4)
    net_edge = round(p_true - all_in_cost, 4)
    ev_per_contract = round(p_true * 1.0 - all_in_cost, 4)
    roi_pct = round(ev_per_contract / all_in_cost, 4) if all_in_cost > 0 else 0.0
    edge_z = round(net_edge / sigma_p, 2) if sigma_p is not None else None

    # Highest ask price where trade still clears min_net_edge + fee
    fair_max_entry = round(max(0.01, min(0.98, p_true - fee - min_net_edge)), 3)
    # Mid-game / pre-settlement target exit price where selling nets full fair EV after sell fee
    fair_exit = round(max(0.01, min(0.99, min(0.99, p_true + fee * 0.5))), 3)

    # Agreement score & divergence diagnostic between model and market anchor
    consensus_div: float | None = None
    if anchor_prob is not None:
        consensus_div = round(p_true - float(anchor_prob), 4)
        gap = abs(consensus_div)
        # Sweet spot: moderate edge (2-8%), penalize extreme divergence as potential stale news
        agreement = max(0.25, 1.0 - max(0.0, gap - 0.05) * 3.5)
    else:
        agreement = 0.72

    conf_score, conf_tier = compute_confidence_score(
        win_prob=p_true,
        net_edge=net_edge,
        agreement_score=agreement,
        injury_clarity=injury_clarity,
        min_win_prob=min_win_prob,
        min_net_edge=min_net_edge,
        ev_first_mode=ev_first_mode,
        roi_pct=roi_pct,
    )

    # Empirical model-error band gate (Section 03): pass when the fee-adjusted probability gap
    # sits inside the model's own estimation error (net_edge < error_band_z * sigma_p).
    error_band_blocked = False
    if sigma_p is not None and error_band_z > 0.0 and net_edge < (error_band_z * sigma_p):
        error_band_blocked = True
        conf_score = min(conf_score, 57)
        conf_tier = "PASS"

    # Consensus-divergence circuit breaker: large raw disagreement vs. sharp market is a signal
    # to audit missing lineup/injury info rather than size up.
    divergence_blocked = False
    if (
        consensus_div is not None
        and max_consensus_divergence is not None
        and max_consensus_divergence > 0.0
        and abs(consensus_div) > max_consensus_divergence
    ):
        divergence_blocked = True
        conf_score = min(conf_score, 54)
        conf_tier = "PASS"

    # Sharp-alignment CLV guard: avoid paying meaningfully above the sharp reference's fair value
    clv_guard_blocked = False
    if (
        anchor_prob is not None
        and max_neg_clv is not None
        and (float(anchor_prob) - all_in_cost) < -max_neg_clv
    ):
        clv_guard_blocked = True
        conf_score = min(conf_score, 58)
        conf_tier = "PASS"

    # Conservative lower bound must also clear all-in cost (error-band gate)
    if p_cons <= all_in_cost and conf_tier != "PASS":
        conf_score = min(conf_score, 59)
        conf_tier = "PASS"

    # Fractional Kelly position sizing using conservative probability:
    # Full Kelly on $1 binary contract costing C: f* = (p_cons - C) / (1 - C)
    if all_in_cost >= 0.995 or p_cons <= all_in_cost or conf_tier == "PASS":
        kelly_applied = 0.0
        contracts = 0
        outlay = 0.0
    else:
        full_kelly = (p_cons - all_in_cost) / (1.0 - all_in_cost)
        scaled_kelly = max(0.0, full_kelly * kelly_multiplier)
        kelly_applied = round(min(max_bet_pct, scaled_kelly), 5)
        target_dollars = bankroll * kelly_applied
        contracts = int(math.floor(target_dollars / all_in_cost))
        # For smaller bankrolls (e.g. $20-$75), ensure a qualifying A+/A/B play sizes at least
        # 1 whole contract ($0.50-$0.75) as long as 1 contract is <= 10% of bankroll.
        if contracts == 0 and bankroll >= all_in_cost and all_in_cost <= bankroll * 0.10:
            contracts = 1
        outlay = round(contracts * all_in_cost, 2)

    return ContractEvaluation(
        side=side,
        contract_price=price,
        fee_per_contract=fee,
        all_in_cost=all_in_cost,
        breakeven_prob=breakeven_prob,
        model_prob=p_true,
        conservative_prob=p_cons,
        net_edge=net_edge,
        ev_per_contract=ev_per_contract,
        roi_pct=roi_pct,
        fair_entry_max_price=fair_max_entry,
        fair_midgame_exit_price=fair_exit,
        kelly_fraction_applied=kelly_applied,
        recommended_contracts=contracts,
        recommended_outlay=outlay,
        american_equivalent=prob_to_american_odds(price),
        confidence_score=conf_score,
        confidence_tier=conf_tier,
        consensus_divergence=consensus_div,
        divergence_blocked=divergence_blocked,
        clv_guard_blocked=clv_guard_blocked,
        prob_sigma=sigma_p,
        edge_z_score=edge_z,
        error_band_blocked=error_band_blocked,
    )


def evaluate_two_way_contract(
    *,
    yes_true_prob: float,
    yes_ask_price: float,
    no_ask_price: float | None = None,
    exchange_spread: float = 0.01,
    fee_per_contract: float = 0.015,
    bankroll: float = 1000.0,
    kelly_multiplier: float = 0.25,
    max_bet_pct: float = 0.04,
    min_win_prob: float = 0.60,
    min_net_edge: float = 0.025,
    yes_anchor_prob: float | None = None,
    no_anchor_prob: float | None = None,
    uncertainty: float = 0.12,
    injury_clarity: float = 1.0,
    ev_first_mode: bool = False,
    max_consensus_divergence: float | None = None,
    max_neg_clv: float | None = None,
    devig_uncertainty: float = 0.0,
    model_error_sigma: float | None = None,
    error_band_z: float = 1.0,
) -> tuple[ContractEvaluation, ContractEvaluation, ContractEvaluation]:
    """
    Evaluate both YES and NO sides of a DraftKings Predictions event contract and return
    (best_evaluation, yes_evaluation, no_evaluation).
    """
    p_yes = clamp_prob(yes_true_prob)
    p_no = 1.0 - p_yes

    # On DKeX, if only the reference midpoint/ask of YES is known, NO ask typically sits at
    # (1 - yes_mid) + half-spread; if explicit no_ask_price is supplied, use it directly.
    inferred_no_ask = (
        no_ask_price
        if no_ask_price is not None
        else min(0.99, max(0.01, round(1.0 - yes_ask_price + exchange_spread, 3)))
    )

    yes_eval = evaluate_single_side(
        side="YES",
        side_true_prob=p_yes,
        contract_price=yes_ask_price,
        fee_per_contract=fee_per_contract,
        bankroll=bankroll,
        kelly_multiplier=kelly_multiplier,
        max_bet_pct=max_bet_pct,
        min_win_prob=min_win_prob,
        min_net_edge=min_net_edge,
        anchor_prob=yes_anchor_prob,
        uncertainty=uncertainty,
        injury_clarity=injury_clarity,
        ev_first_mode=ev_first_mode,
        max_consensus_divergence=max_consensus_divergence,
        max_neg_clv=max_neg_clv,
        devig_uncertainty=devig_uncertainty,
        model_error_sigma=model_error_sigma,
        error_band_z=error_band_z,
    )

    no_anchor = (
        no_anchor_prob
        if no_anchor_prob is not None
        else ((1.0 - yes_anchor_prob) if yes_anchor_prob is not None else None)
    )
    no_eval = evaluate_single_side(
        side="NO",
        side_true_prob=p_no,
        contract_price=inferred_no_ask,
        fee_per_contract=fee_per_contract,
        bankroll=bankroll,
        kelly_multiplier=kelly_multiplier,
        max_bet_pct=max_bet_pct,
        min_win_prob=min_win_prob,
        min_net_edge=min_net_edge,
        anchor_prob=no_anchor,
        uncertainty=uncertainty,
        injury_clarity=injury_clarity,
        ev_first_mode=ev_first_mode,
        max_consensus_divergence=max_consensus_divergence,
        max_neg_clv=max_neg_clv,
        devig_uncertainty=devig_uncertainty,
        model_error_sigma=model_error_sigma,
        error_band_z=error_band_z,
    )

    # Prefer a non-PASS side first; tie-break by confidence_score then ROI/net_edge
    if yes_eval.confidence_tier != "PASS" and no_eval.confidence_tier == "PASS":
        best = yes_eval
    elif no_eval.confidence_tier != "PASS" and yes_eval.confidence_tier == "PASS":
        best = no_eval
    elif ev_first_mode:
        if (yes_eval.roi_pct, yes_eval.net_edge, yes_eval.confidence_score) >= (
            no_eval.roi_pct,
            no_eval.net_edge,
            no_eval.confidence_score,
        ):
            best = yes_eval
        else:
            best = no_eval
    elif (yes_eval.confidence_score, yes_eval.net_edge, yes_eval.model_prob) >= (
        no_eval.confidence_score,
        no_eval.net_edge,
        no_eval.model_prob,
    ):
        best = yes_eval
    else:
        best = no_eval

    return best, yes_eval, no_eval


def build_dkex_action_plan(pick: dict) -> dict:
    """
    Build a concise, plain-English execution & take-profit plan for a DraftKings
    Predictions binary ($1.00) event contract.
    """
    side = str(pick.get("recommended_side") or pick.get("side") or "YES").upper()
    ask = float(pick.get("contract_price") or 0.50)
    fee = float(pick.get("fee_per_contract") if pick.get("fee_per_contract") is not None else 0.015)
    all_in = float(pick.get("all_in_cost") or (ask + fee))
    p_true = float(pick.get("model_prob") or 0.50)
    max_entry = float(pick.get("fair_entry_max_price") or max(0.01, p_true - fee - 0.025))
    fair_exit = float(pick.get("fair_midgame_exit_price") or min(0.99, p_true + fee * 0.5))
    tier = str(pick.get("confidence_tier") or "PASS").upper()
    qty = int(pick.get("recommended_contracts") or 0)
    outlay = float(pick.get("recommended_outlay") or 0.0)
    net_edge = float(pick.get("net_edge") or 0.0)
    div_blocked = bool(pick.get("divergence_blocked"))
    clv_blocked = bool(pick.get("clv_guard_blocked"))
    err_blocked = bool(pick.get("error_band_blocked"))
    sigma_p = pick.get("prob_sigma")
    cons_div = pick.get("consensus_divergence")
    corr_scale = pick.get("same_game_corr_scale")

    ask_c = int(round(ask * 100.0))
    max_c = int(round(max_entry * 100.0))

    # Take-profit target 1: Early / pre-game fair-value lock-in (bid clears true prob + sell fee)
    early_bid = round(min(0.97, max(fair_exit, p_true + fee, all_in + fee + 0.03)), 2)
    early_net = round(max(0.0, early_bid - fee - all_in), 4)
    early_roi = round((early_net / all_in) * 100.0, 1) if all_in > 0 else 0.0

    # Take-profit target 2: Strong live lead lock-in (avoid late-game bad beats)
    lead_bump = 0.14 if all_in < 0.76 else 0.07
    live_lock_bid = round(min(0.95, max(early_bid + 0.04, all_in + fee + lead_bump)), 2)
    live_lock_net = round(max(0.0, live_lock_bid - fee - all_in), 4)
    live_lock_roi = round((live_lock_net / all_in) * 100.0, 1) if all_in > 0 else 0.0

    settle_net_c = int(round(max(0.0, 1.0 - all_in) * 100.0))
    early_c = int(round(early_bid * 100.0))
    early_net_c = int(round(early_net * 100.0))
    lock_c = int(round(live_lock_bid * 100.0))
    lock_net_c = int(round(live_lock_net * 100.0))

    is_bet = tier != "PASS" and qty > 0
    if is_bet:
        verdict = "BET"
        corr_note = (
            " (same-game trimmed)"
            if corr_scale is not None and float(corr_scale) < 0.98
            else ""
        )
        how_to_bet = (
            f"Buy {qty}x {side} at {ask_c}¢ (limit ≤ {max_c}¢ · ${outlay:.2f} risk → "
            f"${float(qty):.2f} settle){corr_note}."
        )
        if early_c < lock_c and lock_c <= 95:
            take_profit = (
                f"Sell early if bid hits {early_c}¢+ (+{early_net_c}¢/ct · +{early_roi:.0f}% locked), "
                f"lock a live lead at {lock_c}¢+ (+{lock_net_c}¢/ct · +{live_lock_roi:.0f}%), "
                f"or hold to $1.00 (+{settle_net_c}¢/ct)."
            )
        else:
            take_profit = (
                f"Sell if bid reaches {early_c}¢+ (+{early_net_c}¢/ct · +{early_roi:.0f}% locked), "
                f"or hold to $1.00 settlement (+{settle_net_c}¢/ct)."
            )
        stop_or_avoid = (
            f"Walk away above {max_c}¢. Don't panic-sell normal game swings — "
            f"only exit early for a loss if breaking injury/news drops true win% below the live bid."
        )
    else:
        verdict = "PASS"
        if div_blocked:
            gap_pp = abs(float(cons_div or 0.0)) * 100.0
            how_to_bet = (
                f"WAIT / PASS — model disagrees with sharp market by {gap_pp:.1f}pp. "
                f"Check late injury or lineup news before betting."
            )
        elif clv_blocked:
            how_to_bet = (
                f"PASS at {ask_c}¢ — price is worse than sharp consensus. "
                f"Only buy if ask drops to ≤ {max_c}¢."
            )
        elif err_blocked and sigma_p is not None:
            how_to_bet = (
                f"PASS at {ask_c}¢ — net edge ({net_edge * 100:.1f}pp) is inside model noise "
                f"(±{float(sigma_p) * 100:.1f}pp). Wait for ask ≤ {max_c}¢."
            )
        else:
            how_to_bet = f"PASS at {ask_c}¢ — only becomes a bet if ask drops to ≤ {max_c}¢."

        take_profit = (
            f"If filled at ≤ {max_c}¢, take profit if bid reaches {early_c}¢+ or hold to $1.00."
        )
        stop_or_avoid = f"Do not chase above {max_c}¢ after the {fee * 100:.1f}¢ contract fee."

    return {
        "verdict": verdict,
        "how_to_bet": how_to_bet,
        "take_profit": take_profit,
        "stop_or_avoid": stop_or_avoid,
        "max_buy_price": round(max_entry, 3),
        "early_take_profit_price": early_bid,
        "early_take_profit_roi_pct": early_roi,
        "live_lock_price": live_lock_bid,
        "live_lock_roi_pct": live_lock_roi,
    }

