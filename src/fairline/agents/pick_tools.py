"""The gate a submit_picks call passes before anything is priced."""

from __future__ import annotations

import math

from fairline.agents.odds import best_sharp_book, book_points
from fairline.agents.pick import (
    _MIN_EDGE_PCT,
    MAX_CALLS_PER_TURN,
    MAX_PICK_TURNS,
    SidePrice,
    _side_sim_probability,
    build_candidates,
    price_side,
)
from fairline.figures import untraced_figures
from fairline.sim import SCENARIOS
from fairline.state import FairLine, FairlineState, GameSnapshot, PickCandidate, american_to_prob
from fairline.steam import SideHistory, _confidence, market_history, moved_toward

CONFIDENCES = ("high", "medium", "low")


def _band(side: SidePrice) -> str:
    # takes a priced side only; the sim can pull a label down, never up
    return _confidence(min(side.edge, side.sharp_prob - side.implied_prob))


def _figure_sources(messages: list[dict]) -> list[str]:
    sources = [messages[0]["content"]]
    for message in messages[1:]:
        if message["role"] != "user":
            continue
        sources += [
            block["content"]
            for block in message["content"]
            if block["type"] == "tool_result" and not block["is_error"]
        ]
    return sources


def pick_trail(messages: list[dict]) -> list[dict]:
    answers = {
        block["tool_use_id"]: block
        for message in messages[1:]
        if message["role"] == "user"
        for block in message["content"]
        if block["type"] == "tool_result"
    }
    return [
        {
            "tool": block["name"],
            "input": block["input"],
            "result": answers[block["id"]]["content"],
            "is_error": answers[block["id"]]["is_error"],
        }
        for message in messages[1:]
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "tool_use" and block["id"] in answers
    ]


def check_submit(state: FairlineState, picks: list[dict]) -> tuple[list[PickCandidate], list[str]]:
    games = {g.game_id: g for g in state["games"]}
    lines = {(fl.game_id, fl.market): fl for fl in state["fair_lines"]}
    sources = _figure_sources(state["pick_messages"])

    errors: list[str] = []
    first_seen: dict[tuple[str, str, str], int] = {}
    for i, pick in enumerate(picks, 1):
        game_id = pick.get("game_id", "")
        market = pick.get("market", "")
        side = pick.get("side", "")

        if game_id not in games:
            errors.append(f'pick {i}: unknown game_id "{game_id}"')
            continue
        line = lines.get((game_id, market))
        if line is None:
            errors.append(f"pick {i}: no {market} line for {game_id}")
            continue
        if side not in line.outcomes:
            sides = ", ".join(f'"{o}"' for o in line.outcomes)
            errors.append(f'pick {i}: {game_id} {market} has no side "{side}". Sides: {sides}')
            continue
        priced = price_side(games[game_id], line, line.outcomes.index(side), state.get("sim_lines", []))
        # one reason per side that cannot be submitted, since its confidence and figures stop mattering
        if priced.price is None:
            at = f" at {_point_text(market, priced.point)}" if priced.point is not None else ""
            errors.append(f"pick {i}: no retail book prices this side{at}")
            continue
        if not priced.clears_floor:
            errors.append(f"pick {i}: blended edge {priced.edge:+.1%} is below the {_MIN_EDGE_PCT:.0%} floor")
            continue

        earlier = first_seen.setdefault((game_id, market, side), i)
        if earlier != i:
            errors.append(f"pick {i}: duplicate of pick {earlier}")
        confidence = pick.get("confidence", "")
        band = _band(priced)
        if confidence not in CONFIDENCES:
            errors.append(f'pick {i}: confidence "{confidence}" is not one of {", ".join(CONFIDENCES)}')
        elif CONFIDENCES.index(confidence) < CONFIDENCES.index(band):
            errors.append(f'pick {i}: confidence "{confidence}" is above "{band}", the highest price_check allows for this side')
        cited = " | ".join([pick.get("rationale", ""), *pick.get("risk_flags", [])])
        if untraced := untraced_figures(cited, sources):
            errors.append(f"pick {i}: cites {', '.join(untraced)}, not found in the brief or any tool result")

    if errors:
        return [], errors
    return build_candidates(state, state["games"], state["fair_lines"], picks), []


SIM_MARKETS = ("h2h", "spreads", "totals")


def _find_game(state: FairlineState, game_id: str) -> tuple[GameSnapshot | None, str]:
    game = next((g for g in state["games"] if g.game_id == game_id), None)
    if game is None:
        slate = ", ".join(f"{g.game_id} ({g.away_team} @ {g.home_team})" for g in state["games"])
        return None, f'unknown game_id "{game_id}". Games on this slate: {slate}'
    return game, ""


def _find_line(state: FairlineState, game_id: str, market: str) -> tuple[FairLine | None, str]:
    lines = [fl for fl in state["fair_lines"] if fl.game_id == game_id]
    line = next((fl for fl in lines if fl.market == market), None)
    if line is None:
        names = ", ".join(fl.market for fl in lines) or "none"
        return None, f"no {market} line for {game_id}. Markets with a sharp no-vig line: {names}"
    return line, ""


def _point_text(market: str, point: float | None) -> str:
    if point is None:
        return ""
    return f"{point:+g}" if market == "spreads" else f"{point:g}"


def price_check(state: FairlineState, game_id: str, market: str) -> tuple[str, bool]:
    game, error = _find_game(state, game_id)
    if game is None:
        return error, True
    fl, error = _find_line(state, game_id, market)
    if fl is None:
        return error, True

    out = [f"{game.away_team} @ {game.home_team}, {market}, sharp book {fl.source_book}"]
    for idx in range(len(fl.outcomes)):
        side = price_side(game, fl, idx, state["sim_lines"])
        at = f" at {_point_text(market, side.point)}" if side.point is not None else ""
        if side.sim_prob is None:
            sim = "none"
        else:
            # rounded first, since the figure check only traces a gap equal to the printed figures' difference
            gap = round(side.sim_prob * 100, 1) - round(side.sharp_prob * 100, 1)
            sim = f"{side.sim_prob:.1%} ({gap:+.1f} pp vs sharp)"
        text = (
            f'side "{side.outcome}"{at}: sharp {side.sharp_prob:.1%}, sim {sim}, '
            f"blended {side.blended_prob:.1%}"
        )
        if side.price is None:
            text += f" | no retail book prices this side{at}"
        else:
            floor = "clears" if side.clears_floor else "below"
            text += (
                f" | best retail {side.book} {side.price:+d}, implied {side.implied_prob:.1%}"
                f" | blended edge {side.edge:+.1%}, EV {side.ev:+.1%} | {floor} the {_MIN_EDGE_PCT:.0%} floor"
                f" | sharp-only edge {side.sharp_prob - side.implied_prob:+.1%} | confidence at most {_band(side)}"
            )
        out.append(text)
    return "\n".join(out), False


async def line_history(
    state: FairlineState, session_factory, game_id: str, market: str
) -> tuple[str, bool]:
    game, error = _find_game(state, game_id)
    if game is None:
        return error, True
    fl, error = _find_line(state, game_id, market)
    if fl is None:
        return error, True

    history = await market_history(session_factory, game_id, market, fl.source_book)
    if not history.sides:
        return f"no line snapshots for {market} on {game_id}", False

    out = []
    for s in history.sides:
        first = f"{_point_text(market, s.first_point)} {s.first_price:+d}".strip()
        last = f"{_point_text(market, s.last_point)} {s.last_price:+d}".strip()
        hours, minutes = divmod(int((s.last_at - s.first_at).total_seconds()) // 60, 60)
        at = f" at {_point_text(market, s.last_point)}" if s.last_point is not None else ""
        count = f"{s.snapshots} snapshot{'' if s.snapshots == 1 else 's'}"
        out.append(
            f'{s.book} "{s.outcome}": {first} -> {last} over {hours}h {minutes}m, {_move(s)}; '
            f"{count}{at}, low {s.low_price:+d}, high {s.high_price:+d}"
        )

    sharp_sides = {s.outcome: s for s in history.sides if s.book == fl.source_book}
    moves = []
    for o in sorted(history.sharp_open.keys() & history.sharp_now.keys()):
        opened, now = f"{history.sharp_open[o]:.1%}", f"{history.sharp_now[o]:.1%}"
        s = sharp_sides[o]
        if s.first_point != s.last_point:
            # two numbers price two different bets, so the probabilities say which number they're at
            opened += f" at {_point_text(market, s.first_point)}"
            now += f" at {_point_text(market, s.last_point)}"
        moves.append(f'"{o}" {opened} -> {now}')
    out.append(f"sharp {fl.source_book} no-vig: {', '.join(moves) or 'not available'}")
    return "\n".join(out), False


def _move(s: SideHistory) -> str:
    # a new number decides, since a price at another number prices a different bet
    if s.first_point != s.last_point:
        if moved_toward(s.outcome, s.first_point, s.last_point):
            return f'moved toward "{s.outcome}" (harder to win)'
        return f'moved away from "{s.outcome}" (easier to win)'
    before, after = american_to_prob(s.first_price), american_to_prob(s.last_price)
    if after == before:
        return "no net move"
    if after > before:
        return f'moved toward "{s.outcome}" (shorter price)'
    return f'moved away from "{s.outcome}" (longer price)'


def _sim_label(game: GameSnapshot, market: str) -> str:
    if market == "h2h":
        return "home win"
    points = book_points(game, market, best_sharp_book(game))
    if market == "spreads":
        return f"home cover at {points[game.home_team]:+g}"
    return f"over {points['Over']:g}"


_FAVORS = {
    "without_injuries": "the reported injuries favor",
    "without_rest": "the reported rest favors",
    "without_weather": "the reported weather favors",
}


def simulate(state: FairlineState, game_id: str, scenario: str) -> tuple[str, bool]:
    game, error = _find_game(state, game_id)
    if game is None:
        return error, True
    if scenario not in SCENARIOS:
        return f'unknown scenario "{scenario}". Scenarios: {", ".join(SCENARIOS)}', True
    scenarios = state.get("sim_scenarios", {}).get(game_id)
    if not scenarios:
        return f"no sim for {game_id}", False

    base = scenarios["as_reported"]
    probs = scenarios[scenario]
    markets = sorted(probs, key=SIM_MARKETS.index)
    parts, flags = [], []
    for n, market in enumerate(markets):
        # rounded first, since the figure check only traces a change equal to the printed figures' difference
        change = round(probs[market] * 100, 1) - round(base[market] * 100, 1)
        note = " vs as_reported" if n == 0 else ""
        if change:
            # an input that helped the home side or the Over lowers its number when removed
            home, away = ("the Over", "the Under") if market == "totals" else (game.home_team, game.away_team)
            note += f"; {_FAVORS[scenario]} {home if change < 0 else away} by {abs(change):.1f} pp"
        parts.append(f"{_sim_label(game, market)} {probs[market]:.1%} ({change:+.1f} pp{note})")

        sides = ["Over", "Under"] if market == "totals" else [game.home_team, game.away_team]
        caller = _side_sim_probability(state["sim_lines"], game, market, sides, 0)
        if caller is not None and not math.isclose(caller, base[market]):
            flags.append(f" | pricing uses a caller-supplied sim of {caller:.1%} for {market}")
    head = f"{game.away_team} @ {game.home_team}, {scenario}: "
    return head + " | ".join(parts) + "".join(flags), False


REJECTED = "Nothing from this submit_picks was accepted; correct it and call submit_picks again."
REPROMPT = (
    "Your last turn called no tool. Call submit_picks with your picks; "
    "an empty list means you are passing on this slate."
)
LAST_TURN = "This is your last turn. Call submit_picks now; an empty list passes."
NARROW = f"Not run: a turn may make at most {MAX_CALLS_PER_TURN} tool calls. Narrow the request and call again."
SECOND_SUBMIT = "Not run: one submit_picks per turn, and an earlier one in this turn was rejected."


async def _run_call(state: FairlineState, session_factory, name: str, args: dict) -> tuple[str, bool]:
    game_id = args.get("game_id", "")
    if name == "line_history":
        return await line_history(state, session_factory, game_id, args.get("market", ""))
    executors = {
        "price_check": lambda: price_check(state, game_id, args.get("market", "")),
        "simulate": lambda: simulate(state, game_id, args.get("scenario", "")),
    }
    return executors[name]()


async def pick_tools(state: FairlineState, session_factory=None) -> dict:
    messages = state["pick_messages"]
    calls = [b for b in messages[-1]["content"] if b["type"] == "tool_use"]
    submit = next((c for c in calls if c["name"] == "submit_picks"), None)

    rejection = ""
    if submit is not None:
        candidates, errors = check_submit(state, submit["input"]["picks"])
        if not errors:
            return {"candidates": candidates, "error": None}
        rejection = "\n".join([*errors, REJECTED])

    names = state["pick_tool_names"]
    blocks: list[dict] = []
    for n, call in enumerate(calls):
        if call["name"] == "submit_picks":
            text, is_error = (rejection if call is submit else SECOND_SUBMIT), True
        elif n >= MAX_CALLS_PER_TURN:
            text, is_error = NARROW, True
        elif call["name"] not in names:
            text, is_error = f"{call['name']} is not available on this run. Tools: {', '.join(names)}.", True
        else:
            text, is_error = await _run_call(state, session_factory, call["name"], call["input"])
        blocks.append({"type": "tool_result", "tool_use_id": call["id"], "content": text, "is_error": is_error})

    if not calls:
        blocks.append({"type": "text", "text": REPROMPT})
    if state["pick_turns"] == MAX_PICK_TURNS - 1:
        blocks.append({"type": "text", "text": LAST_TURN})
    return {"pick_messages": [*messages, {"role": "user", "content": blocks}]}
