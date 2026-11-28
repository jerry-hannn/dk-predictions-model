"""Polarity-aware, plain-English reasoning builders for game lines and player props."""

from __future__ import annotations

from dataclasses import dataclass

_OPPOSITE_SIDE: dict[str, str] = {
    "HOME": "AWAY",
    "AWAY": "HOME",
    "OVER": "UNDER",
    "UNDER": "OVER",
}


@dataclass(frozen=True)
class ReasonFactor:
    """
    A single structured reasoning factor with explicit directional polarity.

    - `text`: standalone full sentence when this factor supports the picked side.
    - `clause`: lowercase gerund/noun phrase used when this factor is a headwind
      outweighed by positive factors (e.g. "CIN allowing 8% more passing yards...").
    - `supports`: "HOME" | "AWAY" | "OVER" | "UNDER" | "NEUTRAL".
    - `scope`: "SIDE" | "TOTAL" | "BOTH" | "PROP".
    - `weight`: relative importance used to rank the strongest factors first.
    """

    text: str
    clause: str
    supports: str
    scope: str
    weight: float = 1.0


def _scope_matches(factor_scope: str, target_scope: str) -> bool:
    fs = factor_scope.upper()
    ts = target_scope.upper()
    if ts == "PROP":
        return fs == "PROP"
    if ts == "SIDE":
        return fs in ("SIDE", "BOTH")
    if ts == "TOTAL":
        return fs in ("TOTAL", "BOTH")
    return True


def _format_outweighed_headwind(
    headwind: ReasonFactor,
    *,
    num_tailwinds: int,
    has_value_prefix: bool,
    fallback_subject: str,
) -> str:
    if num_tailwinds >= 2:
        subject = "Those factors"
        verb = "outweigh"
    elif num_tailwinds == 1:
        subject = "That edge"
        verb = "outweighs"
    elif has_value_prefix:
        subject = "The line value"
        verb = "outweighs"
    else:
        subject = fallback_subject
        verb = "outweigh" if subject.lower().startswith(("those ", "these ")) else "outweighs"
    clause = headwind.clause.strip().rstrip(".")
    return f"{subject} {verb} {clause}."


def assemble_side_aware_reasons(
    *,
    primary_reason: str | None,
    picked_side: str,
    scope: str,
    factors: list[ReasonFactor],
    safety_drivers: list[str] | None = None,
    prefix_drivers: list[str] | None = None,
    outweigh_subject: str = "The model's projection",
    max_items: int = 4,
) -> list[str]:
    """
    Assemble up to `max_items` reasons aligned with `picked_side`:
      1. Safety warnings (latency locks, stale quotes, off-board notices)
      2. Prefix drivers (live score status, line-shopping gain, off-market price lag)
      3. Side- and line-specific primary reason
      4. Supporting tailwinds (strongest first)
      5. At most one headwind, explicitly framed as outweighed by the positive factors
    """
    side_u = picked_side.upper()
    opp_side = _OPPOSITE_SIDE.get(side_u, "")

    relevant = [f for f in factors if _scope_matches(f.scope, scope)]
    tailwinds = sorted(
        [f for f in relevant if f.supports.upper() == side_u],
        key=lambda f: f.weight,
        reverse=True,
    )
    headwinds = sorted(
        [f for f in relevant if opp_side and f.supports.upper() == opp_side],
        key=lambda f: f.weight,
        reverse=True,
    )
    neutrals = sorted(
        [f for f in relevant if f.supports.upper() == "NEUTRAL"],
        key=lambda f: f.weight,
        reverse=True,
    )

    out: list[str] = []
    for s in safety_drivers or []:
        if s and s not in out:
            out.append(s)

    prefixes = [p for p in (prefix_drivers or []) if p]
    has_value_prefix = any(not p.startswith("Live (") for p in prefixes)
    for p in prefixes:
        if p not in out:
            out.append(p)

    if primary_reason and primary_reason not in out:
        out.append(primary_reason)

    # Reserve 1 slot for an outweighed headwind only if we have room and a real headwind exists
    remaining_slots = max(0, max_items - len(out))
    include_headwind = bool(headwinds) and remaining_slots >= 1
    tw_slots = (remaining_slots - 1) if (include_headwind and remaining_slots >= 2) else remaining_slots

    added_tw = 0
    for tw in tailwinds[: max(0, tw_slots)]:
        if tw.text not in out:
            out.append(tw.text)
            added_tw += 1

    # Add at most one top headwind, explicitly stating what outweighs it
    if include_headwind and len(out) < max_items:
        hw_sentence = _format_outweighed_headwind(
            headwinds[0],
            num_tailwinds=added_tw,
            has_value_prefix=has_value_prefix,
            fallback_subject=outweigh_subject,
        )
        if hw_sentence not in out:
            out.append(hw_sentence)

    # Fill any remaining slots with additional tailwinds or neutral context
    if len(out) < max_items:
        for tw in tailwinds[added_tw:]:
            if len(out) >= max_items:
                break
            if tw.text not in out:
                out.append(tw.text)
    if len(out) < max_items and not added_tw:
        for nf in neutrals:
            if len(out) >= max_items:
                break
            if nf.text not in out:
                out.append(nf.text)

    return out[:max_items]


def build_moneyline_primary_reason(
    *,
    picked_team: str,
    opponent_team: str,
    picked_side: str,
    expected_home_margin: float,
    side_prob: float,
) -> tuple[str, str]:
    """
    Build a side-aware primary moneyline reason plus the fallback `outweigh_subject`.
    Returns `(primary_sentence, outweigh_subject)`.
    """
    picked_margin = expected_home_margin if picked_side.upper() == "HOME" else -expected_home_margin
    if picked_margin >= 1.0 and side_prob >= 0.50:
        return (
            f"The model favors {picked_team} to win ({side_prob * 100:.0f}% chance), projecting them {picked_margin:.1f} points ahead of {opponent_team}.",
            f"{picked_team}'s projected edge",
        )
    if side_prob >= 0.50:
        return (
            f"The model gives {picked_team} a {side_prob * 100:.0f}% chance to edge out {opponent_team} in a close matchup.",
            f"{picked_team}'s win projection",
        )
    return (
        f"Even as an underdog, {picked_team}'s {side_prob * 100:.0f}% projected win chance beats the implied odds, making the payout attractive.",
        "The favorable underdog payout",
    )


def build_spread_primary_reason(
    *,
    home_team: str,
    away_team: str,
    picked_side: str,
    home_spread_line: float,
    expected_home_margin: float,
    side_prob: float,
) -> tuple[str, str]:
    """
    Build a side-aware spread primary reason that clearly explains covers for both
    favorites and underdogs taking points. Returns `(primary_sentence, outweigh_subject)`.
    """
    side_u = picked_side.upper()
    picked_team = home_team if side_u == "HOME" else away_team
    other_team = away_team if side_u == "HOME" else home_team
    picked_line = home_spread_line if side_u == "HOME" else -home_spread_line
    picked_margin = expected_home_margin if side_u == "HOME" else -expected_home_margin
    # Positive cover_cushion means the model projects picked_team to beat their spread by that many points
    cover_cushion = picked_margin + picked_line

    if cover_cushion >= 0.4:
        if picked_margin >= 0.3 and picked_line < 0:
            return (
                f"The model projects {picked_team} to win by {picked_margin:.1f} points, clearing the {picked_line:+.1f} spread by {cover_cushion:.1f} points.",
                f"The {cover_cushion:.1f}-point projected spread edge",
            )
        if picked_margin < -0.3 and picked_line > 0:
            return (
                f"Even though {other_team} is projected to win by {abs(picked_margin):.1f} points, {picked_team} {picked_line:+.1f} leaves a {cover_cushion:.1f}-point cushion to cover.",
                f"The {picked_line:+.1f} spread cushion",
            )
        if picked_margin >= 0.3 and picked_line > 0:
            return (
                f"The model projects {picked_team} to win outright by {picked_margin:.1f} points while also getting {picked_line:+.1f} on the spread.",
                f"{picked_team}'s projected margin and {picked_line:+.1f} cushion",
            )
        return (
            f"The model projects a tight matchup around {picked_team} {picked_line:+.1f}, giving {picked_team} a {cover_cushion:.1f}-point spread cushion.",
            f"The {cover_cushion:.1f}-point spread cushion",
        )

    return (
        f"The model projects a close margin near the {picked_team} {picked_line:+.1f} spread ({side_prob * 100:.0f}% cover chance), making the current price attractive.",
        "The favorable spread pricing",
    )


def build_total_primary_reason(
    *,
    picked_side: str,
    total_line: float,
    expected_total: float,
    side_prob: float,
) -> tuple[str, str]:
    """
    Build a side-aware Over/Under game total primary reason plus `outweigh_subject`.
    Returns `(primary_sentence, outweigh_subject)`.
    """
    side_u = picked_side.upper()
    diff = expected_total - total_line
    if side_u == "OVER":
        if diff >= 0.4:
            return (
                f"The model projects {expected_total:.1f} combined points, {diff:.1f} above the {total_line:.1f} total line.",
                f"The higher {expected_total:.1f}-point scoring projection",
            )
        if diff < -0.25 and side_prob >= 0.50:
            return (
                f"Blended with market consensus, the Over {total_line:.1f} carries a {side_prob * 100:.0f}% chance despite a {expected_total:.1f} standalone projection, making the price attractive.",
                "The market-blended Over edge",
            )
        return (
            f"The model projects {expected_total:.1f} combined points with a {side_prob * 100:.0f}% chance to clear {total_line:.1f}, making the Over price attractive.",
            "The favorable Over pricing",
        )
    # UNDER
    if diff <= -0.4:
        return (
            f"The model projects {expected_total:.1f} combined points, {abs(diff):.1f} below the {total_line:.1f} total line.",
            f"The lower {expected_total:.1f}-point scoring projection",
        )
    if diff > 0.25 and side_prob >= 0.50:
        return (
            f"Blended with market consensus, the Under {total_line:.1f} carries a {side_prob * 100:.0f}% chance despite a {expected_total:.1f} standalone projection, making the price attractive.",
            "The market-blended Under edge",
        )
    return (
        f"The model projects {expected_total:.1f} combined points with a {side_prob * 100:.0f}% chance to stay under {total_line:.1f}, making the Under price attractive.",
        "The favorable Under pricing",
    )
