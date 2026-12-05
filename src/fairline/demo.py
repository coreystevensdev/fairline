"""A public walkthrough of the approval gate, with no vendor calls.

The three read pages show what the pipeline produced. They cannot show the one
thing the footer claims, which is that a human approves every pick before it
ships, because every API route needs a key and the gate lives behind one.

So this stages a real run. The graph here is the real `_hitl_review` node and
the real `validate_agent`, compiled with LangGraph's interrupt primitive, and
approving really resumes a paused state machine. Only the inputs are fixed.

The honesty rule is the one `seed.py` already set: nothing here states a number
the app would have computed. The inputs are fixed: three games with book
prices, plus the history, weather and injuries behind them. The pick step is
one recorded run of the real tool loop, replayed from `demo_run.json`, so the
page shows what Claude checked and what it submitted, in its own words. Every
probability, edge and EV is computed at render by `fair_lines_for` and
`build_candidates`, the same functions `odds_agent` and `pick_agent` call. A
reader checking the arithmetic is checking the real implementation.

A submitted pick the 2% edge floor refuses is shown with its rationale, because
the pipeline declining something the model asked for is worth seeing. Whether
a given recording has one depends on what the model chose that day.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from fairline import cost
from fairline.agents.odds import fair_lines_for
from fairline.agents.pick import TOOLS_BY_NAME, _brief, _model, build_candidates, offered_tools, pick_agent, price_side
from fairline.agents.pick_tools import pick_tools
from fairline.agents.validate import validate_agent
from fairline.db.models import GameResult, LineSnapshot
from fairline.graph import _hitl_review, _route_after_pick_agent, _route_after_pick_tools, checkpoint_serde
from fairline.injuries import injury_margin_adjustment
from fairline.sim import sim_agent
from fairline.steam import has_snapshots
from fairline.trends import trends_agent
from fairline.state import (
    BookmakerOdds,
    FairlineState,
    GameSnapshot,
    MarketOdds,
    Outcome,
    PickCandidate,
    SimLine,
)

logger = logging.getLogger(__name__)

# Kickoffs are relative to load time so the page never shows a game in the past.
# The prices are what matters and they are fixed.
_FIRST_KICKOFF_HOURS = 2

# One MemorySaver per staged run, held in a bounded map. The production graph's
# checkpointer is also in-process, so a staged interrupt cannot outlive a
# restart either way; what this bounds is a visitor opening the page a thousand
# times. Oldest out first, and a visitor whose run was evicted gets a 404 and
# starts another.
_MAX_LIVE_RUNS = 64
_runs: OrderedDict[str, object] = OrderedDict()


def _game(
    game_id: str,
    home: str,
    away: str,
    kickoff: datetime,
    sharp: tuple[int, int],
    retail: list[tuple[str, str, int, int]],
    totals: tuple[float, dict[str, tuple[int, int]]] | None = None,
) -> GameSnapshot:
    books = [
        BookmakerOdds(
            key="pinnacle",
            title="Pinnacle",
            markets=[
                MarketOdds(
                    key="h2h",
                    outcomes=[
                        Outcome(name=home, price=sharp[0]),
                        Outcome(name=away, price=sharp[1]),
                    ],
                )
            ],
        )
    ]
    for key, title, home_price, away_price in retail:
        books.append(
            BookmakerOdds(
                key=key,
                title=title,
                markets=[
                    MarketOdds(
                        key="h2h",
                        outcomes=[
                            Outcome(name=home, price=home_price),
                            Outcome(name=away, price=away_price),
                        ],
                    )
                ],
            )
        )
    if totals is not None:
        line, prices = totals
        for key, (over, under) in prices.items():
            next(b for b in books if b.key == key).markets.append(
                MarketOdds(
                    key="totals",
                    outcomes=[
                        Outcome(name="Over", price=over, point=line),
                        Outcome(name="Under", price=under, point=line),
                    ],
                )
            )
    return GameSnapshot(
        game_id=game_id,
        sport="americanfootball_nfl",
        home_team=home,
        away_team=away,
        commence_time=kickoff,
        bookmakers=books,
    )


def demo_games(anchor: datetime | None = None) -> list[GameSnapshot]:
    """Three games as the odds feed would have returned them.

    Kickoffs count from the anchor, or from now when there is none.
    """
    start = anchor or datetime.now(timezone.utc)
    return [
        _game(
            "demo-nfl-kc-buf",
            "Kansas City Chiefs",
            "Buffalo Bills",
            start + timedelta(hours=_FIRST_KICKOFF_HOURS),
            sharp=(-130, 115),
            retail=[("draftkings", "DraftKings", -125, 105), ("fanduel", "FanDuel", -128, 140)],
        ),
        _game(
            "demo-nfl-dal-phi",
            "Dallas Cowboys",
            "Philadelphia Eagles",
            start + timedelta(hours=_FIRST_KICKOFF_HOURS + 3),
            sharp=(105, -125),
            retail=[("draftkings", "DraftKings", 135, -130), ("betmgm", "BetMGM", 120, -135)],
        ),
        _game(
            "demo-nfl-sea-sf",
            "Seattle Seahawks",
            "San Francisco 49ers",
            start + timedelta(hours=_FIRST_KICKOFF_HOURS + 6),
            sharp=(145, -165),
            retail=[("fanduel", "FanDuel", 150, -170), ("draftkings", "DraftKings", 148, -168)],
            # the only outdoor game on the slate, so the only one the wind reaches
            totals=(41.5, {"pinnacle": (-108, -112), "draftkings": (-105, -115), "fanduel": (-110, -110)}),
        ),
    ]


def load_recording(path: Path | None = None) -> dict:
    return json.loads((path or RECORDING_PATH).read_text(encoding="utf-8"))


def submitted_picks(rec: dict) -> list[dict]:
    if rec["error"] is not None:
        return []
    last = rec["messages"][-1]
    submit = next(b for b in last["content"] if b["type"] == "tool_use" and b["name"] == "submit_picks")
    return submit["input"]["picks"]


def priced_recording(
    rec: dict, games: list[GameSnapshot] | None = None
) -> tuple[list[PickCandidate], list[dict]]:
    """Price what the recorded run submitted, with the real pricing path.

    Returns the candidates that cleared the edge floor and the submitted picks
    that did not, each with a reason: no retail price at the sharp book's point,
    or an edge under the floor.
    """
    if games is None:
        games = demo_games()
    fair_lines = fair_lines_for(games)
    sim_lines = [SimLine.model_validate(sl) for sl in rec["sim_lines"]]
    state: FairlineState = {"games": games, "fair_lines": fair_lines, "sim_lines": sim_lines}  # type: ignore[typeddict-item]
    picks = submitted_picks(rec)
    candidates = build_candidates(state, games, fair_lines, picks)
    dropped = []
    for pick in picks:
        if build_candidates(state, games, fair_lines, [pick]):
            continue
        game = next(g for g in games if g.game_id == pick["game_id"])
        fl = next(f for f in fair_lines if (f.game_id, f.market) == (pick["game_id"], pick["market"]))
        side = price_side(game, fl, fl.outcomes.index(pick["side"]), sim_lines)
        dropped.append({**pick, "reason": "no_price" if side.edge is None else "under_floor"})
    return candidates, dropped


def _build_demo_graph(checkpointer):
    """The approval gate and the step after it, nothing upstream.

    Both nodes are the production functions. validate_agent runs with no
    session factory, so it takes its own no-database branch and writes nothing:
    a visitor approving here must not add rows to the record page.
    """
    g = StateGraph(FairlineState)
    g.add_node("hitl_review", _hitl_review)
    g.add_node("validate_agent", validate_agent)
    g.set_entry_point("hitl_review")
    g.add_edge("hitl_review", "validate_agent")
    g.add_edge("validate_agent", END)
    return g.compile(checkpointer=checkpointer)


async def start_run(run_id: str) -> list[dict]:
    """Stage a paused run and return the candidates awaiting approval."""
    candidates, _ = priced_recording(load_recording())
    checkpointer = MemorySaver(serde=checkpoint_serde())
    graph = _build_demo_graph(checkpointer)

    while len(_runs) >= _MAX_LIVE_RUNS:
        evicted, _ = _runs.popitem(last=False)
        logger.info("demo: evicted staged run %s", evicted)
    _runs[run_id] = graph

    state: FairlineState = {  # type: ignore[typeddict-item]
        "run_id": run_id,
        "user_id": "demo",
        "candidates": candidates,
        "approved_picks": [],
    }
    await graph.ainvoke(state, config={"configurable": {"thread_id": run_id}})
    return [c.model_dump(mode="json") for c in candidates]


async def resume_run(run_id: str, approved_ids: list[str]) -> list[dict]:
    """Resume a paused run with the ids the visitor approved.

    Raises KeyError when the run is unknown, which is what an evicted or
    restarted run looks like from here.
    """
    graph = _runs.get(run_id)
    if graph is None:
        raise KeyError(run_id)

    config = {"configurable": {"thread_id": run_id}}
    await graph.ainvoke(Command(resume=approved_ids), config=config)
    values = (await graph.aget_state(config)).values
    _runs.pop(run_id, None)
    return [
        {
            "selection": ap.pick.selection,
            "book": ap.pick.best_book,
            "price": ap.pick.best_price,
            "edge_pct": ap.pick.edge_pct,
            "approved_at": ap.approved_at.isoformat(),
        }
        for ap in values.get("approved_picks", [])
    ]


# The recorded pick step. Everything below is fixed input: the same slate, history,
# weather and injuries on any day, so a recording stays comparable to a replay.
DEMO_ANCHOR = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
RECORDING_PATH = Path(__file__).with_name("demo_run.json")

_NFL = "americanfootball_nfl"

DEMO_WEATHER = {"demo-nfl-sea-sf": {"wind_mph": 22.0, "temp_f": 41.0, "precip_prob": 30}}

# Made-up players. Positions are ones the NFL table prices.
DEMO_INJURY_ENTRIES: dict[str, list[dict]] = {
    "Buffalo Bills": [
        {"player": "Marcus Veldt", "position": "WR", "status": "Out"},
        {"player": "Tyrell Oakes", "position": "RB", "status": "Questionable"},
    ],
    "Kansas City Chiefs": [{"player": "Dale Pruitt", "position": "TE", "status": "Questionable"}],
    "Seattle Seahawks": [{"player": "Wes Harlan", "position": "RB", "status": "Out"}],
}


def demo_injuries() -> dict:
    out = {}
    for team, entries in DEMO_INJURY_ENTRIES.items():
        adjustment, notes = injury_margin_adjustment(_NFL, entries)
        out[team] = {"adjustment": adjustment, "notes": notes}
    return out


# Sharp and retail books earlier in the day. Pinnacle moved on kc-buf and DraftKings
# followed. FanDuel never did, which is the stale number the trail should find.
_EARLIER_PRICES = {
    ("demo-nfl-kc-buf", "pinnacle", "Kansas City Chiefs"): -140,
    ("demo-nfl-kc-buf", "pinnacle", "Buffalo Bills"): 125,
    ("demo-nfl-kc-buf", "draftkings", "Kansas City Chiefs"): -135,
    ("demo-nfl-kc-buf", "draftkings", "Buffalo Bills"): 115,
}


def demo_snapshots() -> list[dict]:
    rows = []
    for stamp in (DEMO_ANCHOR - timedelta(hours=2), DEMO_ANCHOR):
        for game in demo_games(DEMO_ANCHOR):
            for book in game.bookmakers:
                for market in book.markets:
                    for o in market.outcomes:
                        price = o.price
                        if stamp < DEMO_ANCHOR:
                            price = _EARLIER_PRICES.get((game.game_id, book.key, o.name), price)
                        rows.append(
                            {
                                "game_id": game.game_id,
                                "sport": game.sport,
                                "book": book.key,
                                "market": market.key,
                                "outcome": o.name,
                                "price": price,
                                "point": o.point,
                                "captured_at": stamp,
                            }
                        )
    return rows


# offset from the anchor, home, away, home score, away score, home spread, total.
# Buffalo's last game is four days before kc-buf kicks off, every other team's is a week out.
_BUFFALO_LAST = timedelta(hours=_FIRST_KICKOFF_HOURS) - timedelta(days=4)
_RESULTS = [
    (timedelta(days=-35), "Buffalo Bills", "Kansas City Chiefs", 27, 24, -1.5, 47.5),
    (timedelta(days=-35), "Seattle Seahawks", "Philadelphia Eagles", 24, 20, -2.5, 43.5),
    (timedelta(days=-35), "Dallas Cowboys", "Seattle Seahawks", 17, 21, -3.0, 44.5),
    (timedelta(days=-28), "Kansas City Chiefs", "Seattle Seahawks", 27, 20, -6.5, 45.5),
    (timedelta(days=-28), "Buffalo Bills", "Dallas Cowboys", 31, 17, -7.0, 46.5),
    (timedelta(days=-28), "Philadelphia Eagles", "San Francisco 49ers", 23, 20, -1.5, 44.5),
    (timedelta(days=-21), "Seattle Seahawks", "Dallas Cowboys", 17, 24, -1.0, 43.5),
    (timedelta(days=-21), "San Francisco 49ers", "Kansas City Chiefs", 24, 21, -2.0, 47.5),
    (timedelta(days=-21), "Philadelphia Eagles", "Buffalo Bills", 20, 27, 1.5, 48.5),
    (timedelta(days=-14), "Dallas Cowboys", "San Francisco 49ers", 28, 24, -1.5, 46.5),
    (timedelta(days=-14), "Kansas City Chiefs", "Philadelphia Eagles", 31, 17, -4.0, 46.5),
    (timedelta(days=-14), "Seattle Seahawks", "Buffalo Bills", 14, 24, 3.0, 44.5),
    (timedelta(days=-7), "Dallas Cowboys", "Kansas City Chiefs", 20, 23, 2.5, 47.5),
    (timedelta(days=-7), "Philadelphia Eagles", "Seattle Seahawks", 27, 24, -3.5, 45.5),
    (timedelta(days=-7), "San Francisco 49ers", "Arizona Cardinals", 30, 13, -9.5, 44.5),
    (_BUFFALO_LAST, "Buffalo Bills", "Miami Dolphins", 28, 14, -4.5, 46.5),
]


def demo_results() -> list[dict]:
    return [
        {
            "game_id": f"demo-result-{n:02d}",
            "sport": _NFL,
            "home_team": home,
            "away_team": away,
            "commence_time": DEMO_ANCHOR + offset,
            "home_score": home_score,
            "away_score": away_score,
            "closing_spread_home": spread,
            "closing_total": total,
        }
        for n, (offset, home, away, home_score, away_score, spread, total) in enumerate(_RESULTS, 1)
    ]


async def load_demo_history(session_factory) -> None:
    async with session_factory() as session:
        session.add_all(LineSnapshot(**row) for row in demo_snapshots())
        session.add_all(GameResult(**row) for row in demo_results())
        await session.commit()


async def demo_research(session_factory) -> dict:
    """The state the pick step starts from, built the way the graph builds it."""
    games = demo_games(DEMO_ANCHOR)
    state: dict = {
        "sport": _NFL,
        "games": games,
        "fair_lines": fair_lines_for(games),
        "game_weather": DEMO_WEATHER,
        "team_injuries": demo_injuries(),
        "sim_lines": [],
    }
    state.update(await trends_agent(state, session_factory))
    state.update(await sim_agent(state, session_factory))
    return state


async def record_run(session_factory, previous: dict | None = None) -> dict:
    """Run the real pick loop on the demo research and return it as a recording."""
    state = await demo_research(session_factory)
    has_history = await has_snapshots(session_factory, [g.game_id for g in state["games"]])
    names = offered_tools(state, has_history)
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "brief": _brief(state),
                "tools": [TOOLS_BY_NAME[n] for n in names],
                "history": demo_snapshots(),
                "weather": DEMO_WEATHER,
                "injuries": DEMO_INJURY_ENTRIES,
            },
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()
    attempt = previous.get("attempt", 0) + 1 if previous and previous.get("fingerprint") == fingerprint else 1

    spent_before = cost.generation_cap.monthly_spend
    # The graph's loop, minus the graph: each node returns the whole transcript and the last value wins.
    try:
        while True:
            state.update(await pick_agent(state, session_factory))
            if _route_after_pick_agent(state) != "pick_tools":
                break
            state.update(await pick_tools(state, session_factory))
            if _route_after_pick_tools(state) != "pick_agent":
                break
    except anthropic.APIError as exc:
        # the turns before this one are already paid for, so keep them and count the attempt
        turn = state.get("pick_turns", 0) + 1
        state["error"] = f"the model call failed on turn {turn}: {type(exc).__name__}: {' '.join(str(exc).split())}"

    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "model": _model(),
        "attempt": attempt,
        "fingerprint": fingerprint,
        "tool_names": names,
        "sim_lines": [sl.model_dump(mode="json") for sl in state["sim_lines"]],
        "messages": state.get("pick_messages", []),
        "error": state.get("error"),
        "cost_usd": cost.generation_cap.monthly_spend - spent_before,
    }
