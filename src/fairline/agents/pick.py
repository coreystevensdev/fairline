"""PickAgent node.

Claude works the slate over several turns, checking prices through tools, and
ends by calling `submit_picks`. pick_tools answers each turn. Once a submit is
accepted, build_candidates blends the sharp fair probability with any
simulation adjustment and computes edge vs. the best retail price quoted at
the sharp book's point.

Claude sees: game metadata, fair lines, and whatever the research nodes left on
the state: team_trends, game_weather, team_injuries, team_stats, steam_signal.
Each is read with a default, so a node that found nothing costs a prompt section
rather than the run.
Claude never sees: raw API responses, user PII, or financial balances.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import NamedTuple

import anthropic
from anthropic.types import Message

from fairline import cost
from fairline.agents.odds import book_points
from fairline.clients.odds_api import RETAIL_BOOKS
from fairline.sim import SCENARIOS
from fairline.steam import has_snapshots
from fairline.state import (
    FairLine,
    GameSnapshot,
    PickCandidate,
    SimLine,
    FairlineState,
    american_to_prob,
    blend_probability,
)

logger = logging.getLogger(__name__)

_MIN_EDGE_PCT = 0.02  # only surface picks with at least 2% edge

_MARKETS = ["h2h", "spreads", "totals"]

# Each turn is two graph steps (pick_agent, pick_tools), so a run makes at most 13
# loop steps. The turn cap is what ends a loop that never submits.
MAX_PICK_TURNS = 6
MAX_CALLS_PER_TURN = 8

_model_lock = asyncio.Lock()

_CLOSING = (
    "Use the tools to check what you need before you pick. Check a side with price_check before you submit it, "
    "and name each pick's side exactly as price_check prints it, inside the quotes.\n"
    "Any percentage or American price you quote in a rationale or risk flag has to appear in this brief "
    "or in a tool result, or the submit is rejected.\n"
    "No betting-split data exists here: nothing in this brief or the tools counts tickets or money by side, "
    "so a rationale or risk flag can say a line moved but not who bet it. "
    '"Sharp" here means the reference book, not sharp bettors.\n'
    "Call submit_picks once with all your picks. An empty list passes on the slate."
)


def _closed(properties: dict) -> dict:
    # strict tool use needs every property required and no extras on each object
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_GAME_AND_MARKET = {"game_id": {"type": "string"}, "market": {"type": "string", "enum": _MARKETS}}

PRICE_CHECK_TOOL = {
    "name": "price_check",
    "description": (
        "Price every side of one market at the sharp book's point: the sharp no-vig, sim and "
        "blended probabilities, the sim's gap from the sharp no-vig in percentage points, "
        "the best retail price at that point with its implied "
        "probability, the blended edge and EV, whether that edge clears the "
        f"{_MIN_EDGE_PCT:.0%} floor, the sharp-only edge, and the highest confidence the "
        "lower of the two edges allows."
    ),
    "strict": True,
    "input_schema": _closed(_GAME_AND_MARKET),
}

LINE_HISTORY_TOOL = {
    "name": "line_history",
    "description": (
        "How each book's line for one market moved across the stored snapshots, with the sharp "
        "book's no-vig probabilities at the first and last snapshot."
    ),
    "strict": True,
    "input_schema": _closed(_GAME_AND_MARKET),
}

SIMULATE_TOOL = {
    "name": "simulate",
    "description": (
        "The sim's home win, home cover and over probabilities for one game with one input "
        "removed (injuries, rest or weather), each with its change from as_reported and, when "
        "that change is not zero, the side the reported input favors."
    ),
    "strict": True,
    "input_schema": _closed(
        {"game_id": {"type": "string"}, "scenario": {"type": "string", "enum": list(SCENARIOS)}}
    ),
}

SUBMIT_PICKS_TOOL = {
    "name": "submit_picks",
    "description": (
        "Submit your picks and end the analysis. Name each side exactly as price_check prints "
        "it, with a confidence no higher than price_check allows for it. A side whose blended "
        f"edge is below the {_MIN_EDGE_PCT:.0%} floor, or that no retail book prices, is "
        "rejected. An empty picks list passes on the slate."
    ),
    "strict": True,
    "input_schema": _closed(
        {
            "picks": {
                "type": "array",
                "items": _closed(
                    {
                        **_GAME_AND_MARKET,
                        "side": {"type": "string"},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                        "rationale": {"type": "string"},
                        "risk_flags": {"type": "array", "items": {"type": "string"}},
                    }
                ),
            },
        }
    ),
}

TOOLS_BY_NAME = {
    tool["name"]: tool
    for tool in (PRICE_CHECK_TOOL, LINE_HISTORY_TOOL, SIMULATE_TOOL, SUBMIT_PICKS_TOOL)
}


def offered_tools(state: FairlineState, has_history: bool) -> list[str]:
    names = ["price_check"]
    if has_history:
        names.append("line_history")
    if state.get("sim_scenarios"):
        names.append("simulate")
    return [*names, "submit_picks"]


_DEFAULT_SIM_WEIGHT = 0.25  # sharp-dominant until the sim proves CLV on disagreements


def _sim_weight() -> float:
    try:
        return float(os.environ.get("FAIRLINE_SIM_WEIGHT", _DEFAULT_SIM_WEIGHT))
    except ValueError:
        return _DEFAULT_SIM_WEIGHT


def _sim_probability(
    sim_lines: list[SimLine], game: GameSnapshot, market: str, outcome_name: str
) -> float | None:
    """Caller-supplied sim probability for this game/market/side, or None."""
    for sl in sim_lines:
        if (
            sl.home_team == game.home_team
            and sl.away_team == game.away_team
            and sl.market == market
            and (sl.selection == outcome_name or sl.selection.startswith(outcome_name + " "))
        ):
            return sl.probability
    return None


def _side_sim_probability(
    sim_lines: list[SimLine], game: GameSnapshot, market: str, outcomes: list[str], idx: int
) -> float | None:
    own = _sim_probability(sim_lines, game, market, outcomes[idx])
    if own is None and len(outcomes) == 2:
        other = _sim_probability(sim_lines, game, market, outcomes[1 - idx])
        return None if other is None else 1 - other
    return own


def _best_retail_price(
    game: GameSnapshot, market_key: str, outcome_name: str, point: float | None
) -> tuple[str, int] | None:
    """Best American price for the outcome at exactly this point (None for h2h)."""
    best_book, best_price = None, None
    for bm in game.bookmakers:
        if bm.key not in RETAIL_BOOKS:
            continue
        mkt = next((m for m in bm.markets if m.key == market_key), None)
        if not mkt:
            continue
        for outcome in mkt.outcomes:
            if outcome.name == outcome_name and outcome.point == point:
                # Higher American odds = better price
                if best_price is None or outcome.price > best_price:
                    best_book = bm.key
                    best_price = outcome.price
    if best_book and best_price is not None:
        return best_book, best_price
    return None


def _selection_label(market: str, outcome: str, point: float | None) -> str:
    if point is None:
        return outcome
    return f"{outcome} {point:g}" if market == "totals" else f"{outcome} {point:+g}"


class SidePrice(NamedTuple):
    outcome: str
    point: float | None
    label: str
    sharp_prob: float
    sim_prob: float | None
    blended_prob: float
    book: str | None
    price: int | None
    implied_prob: float | None
    edge: float | None
    ev: float | None

    @property
    def clears_floor(self) -> bool:
        return self.edge is not None and self.edge >= _MIN_EDGE_PCT


def price_side(game: GameSnapshot, fl: FairLine, idx: int, sim_lines: list[SimLine]) -> SidePrice:
    outcome = fl.outcomes[idx]
    point = book_points(game, fl.market, fl.source_book).get(outcome)
    sharp_prob = fl.fair_probs[idx]
    sim_prob = _side_sim_probability(sim_lines, game, fl.market, fl.outcomes, idx)
    blended_prob = blend_probability(sharp_prob, sim_prob, _sim_weight())
    label = _selection_label(fl.market, outcome, point)

    # A spread or total with no sharp point has nothing to match a quote against.
    retail = None if point is None and fl.market != "h2h" else _best_retail_price(game, fl.market, outcome, point)
    if retail is None:
        return SidePrice(outcome, point, label, sharp_prob, sim_prob, blended_prob,
                         None, None, None, None, None)
    book, price = retail
    implied_prob = american_to_prob(price)
    return SidePrice(outcome, point, label, sharp_prob, sim_prob, blended_prob, book, price,
                     implied_prob, blended_prob - implied_prob, _compute_ev(blended_prob, price))


def _compute_ev(blended_prob: float, american_price: int) -> float:
    """EV = blended_prob * win_amount - (1 - blended_prob) * 1.0 (per unit wagered)."""
    if american_price > 0:
        win_amount = american_price / 100
    else:
        win_amount = 100 / abs(american_price)
    return blended_prob * win_amount - (1 - blended_prob) * 1.0


def _format_trends(team_trends: dict, team: str) -> str:
    t = team_trends.get(team)
    if not t:
        return ""
    line = f"{team}: {t['su']} SU, {t['ats']} ATS, {t['ou']} O/U (last {t['n']})"
    if t.get("rest_days") is not None:
        line += f", {'B2B' if t.get('b2b') else str(t['rest_days']) + 'd rest'}"
        if t.get("games_last_7", 0) >= 3:
            line += f", {t['games_last_7']} games in 7d"
    return line


def _format_team_stats(team_stats: dict, team: str) -> str:
    """Up to 6 numeric fields, sorted by key so output is deterministic across
    the four sports' very different stat schemas (no per-sport field mapping)."""
    stats = team_stats.get(team)
    if not stats:
        return ""
    numeric = {k: v for k, v in stats.items() if isinstance(v, (int, float))}
    if not numeric:
        return ""
    top = sorted(numeric.items())[:6]
    return f"{team}: " + ", ".join(f"{k}={v}" for k, v in top)


def _format_steam(steam_signal: dict, game_id: str) -> str:
    events = steam_signal.get(game_id)
    if not events:
        return ""
    return "\n  Steam moves: " + "; ".join(events)


def _build_prompt(
    games: list[GameSnapshot],
    fair_lines: list[FairLine],
    team_trends: dict | None = None,
    game_weather: dict | None = None,
    team_injuries: dict | None = None,
    team_stats: dict | None = None,
    steam_signal: dict | None = None,
) -> str:
    lines_by_game: dict[str, list[FairLine]] = {}
    for fl in fair_lines:
        lines_by_game.setdefault(fl.game_id, []).append(fl)
    team_trends = team_trends or {}
    game_weather = game_weather or {}
    team_injuries = team_injuries or {}
    team_stats = team_stats or {}
    steam_signal = steam_signal or {}

    sections = []
    for game in games:
        fl_list = lines_by_game.get(game.game_id, [])
        if not fl_list:
            continue
        fl_text = "\n".join(
            f"  {fl.market}: {', '.join(f'{o}={p:.1%}' for o, p in zip(fl.outcomes, fl.fair_probs))} (source: {fl.source_book})"
            for fl in fl_list
        )
        trend_lines = [
            _format_trends(team_trends, t)
            for t in (game.home_team, game.away_team)
            if _format_trends(team_trends, t)
        ]
        trend_text = ("\n  Recent form: " + "; ".join(trend_lines)) if trend_lines else ""
        inj_lines = []
        for team in (game.home_team, game.away_team):
            inj = team_injuries.get(team)
            if inj:
                inj_lines.append(f"{team}: " + ", ".join(inj["notes"][:4]))
        inj_text = ("\n  Injuries: " + " | ".join(inj_lines)) if inj_lines else ""
        stats_lines = [
            _format_team_stats(team_stats, t)
            for t in (game.home_team, game.away_team)
            if _format_team_stats(team_stats, t)
        ]
        stats_text = ("\n  Season stats: " + "; ".join(stats_lines)) if stats_lines else ""
        steam_text = _format_steam(steam_signal, game.game_id)
        wx = game_weather.get(game.game_id)
        wx_text = ""
        if wx:
            wx_text = f"\n  Weather: wind {wx['wind_mph']:.0f} mph"
            if wx.get("temp_f") is not None:
                wx_text += f", {wx['temp_f']:.0f}F"
            if wx.get("precip_prob") is not None:
                wx_text += f", precip {wx['precip_prob']}%"
        sections.append(
            f"GAME: {game.away_team} @ {game.home_team} -- {game.commence_time.strftime('%a %b %d %I:%M %p UTC')}\n"
            f"  game_id: {game.game_id}\n"
            f"  Markets with a sharp no-vig line: {', '.join(fl.market for fl in fl_list)}\n"
            f"  Sharp no-vig probabilities:\n{fl_text}{trend_text}{stats_text}{wx_text}{inj_text}{steam_text}"
        )

    return (
        "You are a sports betting analyst. Review the following games and their sharp no-vig probabilities, "
        "the sharp book's prices with the vig removed. Identify the highest-edge betting opportunities.\n\n"
        "For each recommended pick:\n"
        "- Market types: h2h (moneyline), spreads (against the spread), totals (over/under)\n"
        "- Confidence follows the lower of the blended edge and the sharp-only edge, so the sim can lower "
        "confidence but never raise it: high above 5%, medium 3-5%, low below 3%. price_check prints the "
        "highest confidence each side allows, and submit_picks rejects a pick whose confidence is above it.\n"
        f"- submit_picks rejects a side whose blended edge is below the {_MIN_EDGE_PCT:.0%} floor, or that "
        "no retail book prices, whatever its confidence.\n"
        "- Risk flags: injury uncertainty, weather, divisional game variance, scheduling spots.\n"
        "- Rationale must explain WHY this line has edge, not just describe the matchup.\n"
        "- Only recommend picks where there is genuine reason to believe the market is mispriced.\n\n"
        "Games:\n" + "\n\n".join(sections) + "\n\n"
    )


def _brief(state: FairlineState) -> str:
    return (
        _build_prompt(
            state["games"],
            state["fair_lines"],
            state.get("team_trends"),
            state.get("game_weather"),
            state.get("team_injuries"),
            state.get("team_stats"),
            state.get("steam_signal"),
        )
        + _CLOSING
    )


def _model() -> str:
    return os.environ.get("CLAUDE_MODEL") or "claude-sonnet-4-6"


def _call_model(request: dict) -> Message:
    """Split out so the guard around it can be tested without a live key."""
    # Any api_key argument, even "", turns off the SDK's own lookup, and with
    # it an `ant auth login` sign-in.
    client = anthropic.Anthropic()
    return client.messages.create(
        model=_model(),
        max_tokens=cost.MAX_OUTPUT_TOKENS,
        tool_choice={"type": "auto"},
        **request,
    )


def build_candidates(
    state: FairlineState,
    games: list[GameSnapshot],
    fair_lines: list[FairLine],
    raw_picks: list[dict],
) -> list[PickCandidate]:
    """Price the model's selections.

    Claude chooses the game, market and side and writes the rationale.
    Every number here is computed from the book prices instead: the no-vig
    sharp probability, the simulation blend, the implied probability of the
    retail price, and the edge and EV that follow, including the minimum-edge
    filter that drops a selection the prices do not support. check_submit
    refuses those first, so the filter only fires for a demo recording the
    gate never saw.

    Separate from pick_agent so the demo route can price a recorded selection
    through this exact path rather than restating figures it did not compute.
    """
    game_map = {g.game_id: g for g in games}
    fair_map: dict[tuple[str, str], FairLine] = {(fl.game_id, fl.market): fl for fl in fair_lines}

    candidates: list[PickCandidate] = []
    for rp in raw_picks:
        game_id = rp.get("game_id", "")
        market = rp.get("market", "")
        side_name = rp.get("side", "")

        game = game_map.get(game_id)
        fl = fair_map.get((game_id, market))
        if not game or not fl:
            continue

        if side_name not in fl.outcomes:
            continue
        idx = fl.outcomes.index(side_name)
        side = price_side(game, fl, idx, state.get("sim_lines", []))
        if not side.clears_floor:
            if side.edge is None:
                logger.debug("pick_agent: skipping %s, no retail price at the sharp point", side.label)
            else:
                logger.debug("pick_agent: skipping %s edge=%.1f%% < threshold", side.label, side.edge * 100)
            continue

        candidates.append(
            PickCandidate(
                pick_id=str(uuid.uuid4()),
                game_id=game_id,
                sport=game.sport,
                home_team=game.home_team,
                away_team=game.away_team,
                commence_time=game.commence_time,
                market=market,
                selection=side.label,
                best_book=side.book,
                best_price=side.price,
                sharp_probability=side.sharp_prob,
                sim_probability=side.sim_prob,
                blended_probability=side.blended_prob,
                implied_probability=side.implied_prob,
                edge_pct=side.edge,
                ev_pct=side.ev,
                confidence=rp.get("confidence", "low"),
                rationale=rp.get("rationale", ""),
                risk_flags=rp.get("risk_flags", []),
            )
        )

    candidates.sort(key=lambda p: p.edge_pct, reverse=True)
    return candidates


_REFUSED = {
    "monthly-budget": "Monthly model budget is spent",
    "absolute-ceiling": "This model call could cost more than the limit for one call",
    "rolling-median": "This model call could cost far more than recent ones",
}


async def pick_agent(state: FairlineState, session_factory=None) -> dict:
    """One model turn. pick_tools answers it and the graph comes back until a submit is accepted."""
    games = state.get("games", [])
    fair_lines = state.get("fair_lines", [])

    if not games or not fair_lines:
        logger.info("pick_agent: no games or fair lines -- skipping")
        return {"candidates": [], "error": None}

    turns = state.get("pick_turns", 0)
    if turns >= MAX_PICK_TURNS:
        return {
            "candidates": [],
            "error": f"Claude reached the {MAX_PICK_TURNS}-turn limit without an accepted submit_picks, so no picks were generated.",
        }

    if turns == 0:
        has_history = session_factory is not None and await has_snapshots(
            session_factory, [g.game_id for g in games]
        )
        names = offered_tools(state, has_history)
        transcript = [{"role": "user", "content": _brief(state)}]
    else:
        names = state["pick_tool_names"]
        transcript = state["pick_messages"]

    request = {"tools": [TOOLS_BY_NAME[n] for n in names], "messages": transcript}

    # One model call at a time per process keeps the cap exact, and the cap is per process anyway.
    async with _model_lock:
        # Estimated, not probed with zero: the budget layer tests spend + cost, so a
        # zero probe cannot refuse until the budget is already overspent.
        verdict = cost.generation_cap.check(cost.worst_case(request))
        if not verdict.allowed:
            logger.warning("pick_agent: refused, cap tripped on %s (spent %.4f)",
                           verdict.trip, verdict.monthly_spend)
            return {
                "candidates": [],
                "error": (
                    f"{_REFUSED[verdict.trip]}, so no picks were generated. "
                    "Research from this run is still in state."
                ),
            }

        resp = await asyncio.to_thread(_call_model, request)

        # Reached for directly. A missing usage block should take the run down, not
        # quietly skip the ledger write and leave the cap counting a budget nobody
        # is spending from.
        decision = cost.generation_cap.evaluate(
            cost.call_cost(resp.usage.input_tokens, resp.usage.output_tokens)
        )
        if not decision.allowed:
            logger.warning("pick_agent: that call tripped %s at %.4f",
                           decision.trip, decision.observed)

    turn = {"role": "assistant", "content": [b.model_dump(mode="json", exclude_none=True) for b in resp.content]}
    out = {
        "pick_messages": [*transcript, turn],
        "pick_turns": turns + 1,
        "pick_tool_names": names,
        "error": None,
    }
    if resp.stop_reason not in ("tool_use", "end_turn"):
        out["candidates"] = []
        out["error"] = (
            f"Claude's turn ended with stop_reason {resp.stop_reason}, "
            "so nothing from it ran and no picks were generated."
        )
    return out
