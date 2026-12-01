"""A public walkthrough of the approval gate, with no vendor calls.

The three read pages show what the pipeline produced. They cannot show the one
thing the footer claims, which is that a human approves every pick before it
ships, because every API route needs a key and the gate lives behind one.

So this stages a real run. The graph here is the real `_hitl_review` node and
the real `validate_agent`, compiled with LangGraph's interrupt primitive, and
approving really resumes a paused state machine. Only the inputs are fixed.

The honesty rule is the one `seed.py` already set: nothing here states a number
the app would have computed. The fixture below carries book prices, which is
what The Odds API would have returned, and the selections Claude made, which is
what the model would have chosen. Every probability, edge and EV comes from
`fair_lines_for` and `build_candidates`, the same functions `odds_agent` and
`pick_agent` call. A reader checking the arithmetic is checking the real
implementation.

Three selections go in and two come out. The third is dropped by the 2% edge
floor in `build_candidates`, because the best retail price on it implies a
higher probability than the no-vig line does. That is the pipeline declining a
pick the model asked for, and it is the most useful thing on the page.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command

from fairline.agents.odds import fair_lines_for
from fairline.graph import _hitl_review, checkpoint_serde
from fairline.agents.pick import build_candidates
from fairline.agents.validate import validate_agent
from fairline.state import (
    BookmakerOdds,
    FairlineState,
    GameSnapshot,
    MarketOdds,
    Outcome,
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
    hours: int,
    sharp: tuple[int, int],
    retail: list[tuple[str, str, int, int]],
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
    return GameSnapshot(
        game_id=game_id,
        sport="americanfootball_nfl",
        home_team=home,
        away_team=away,
        commence_time=datetime.now(timezone.utc) + timedelta(hours=hours),
        bookmakers=books,
    )


def demo_games() -> list[GameSnapshot]:
    """Three games as the odds feed would have returned them."""
    return [
        _game(
            "demo-nfl-kc-buf",
            "Kansas City Chiefs",
            "Buffalo Bills",
            _FIRST_KICKOFF_HOURS,
            sharp=(-130, 115),
            retail=[("draftkings", "DraftKings", -125, 105), ("fanduel", "FanDuel", -128, 140)],
        ),
        _game(
            "demo-nfl-dal-phi",
            "Dallas Cowboys",
            "Philadelphia Eagles",
            _FIRST_KICKOFF_HOURS + 3,
            sharp=(105, -125),
            retail=[("draftkings", "DraftKings", 135, -130), ("betmgm", "BetMGM", 120, -135)],
        ),
        _game(
            "demo-nfl-sea-sf",
            "Seattle Seahawks",
            "San Francisco 49ers",
            _FIRST_KICKOFF_HOURS + 6,
            sharp=(145, -165),
            retail=[("fanduel", "FanDuel", 150, -170), ("draftkings", "DraftKings", 148, -168)],
        ),
    ]


# What the model returned from submit_picks: a game, a market, a selection, and
# its own words. No figures, because it does not produce any.
DEMO_SELECTIONS: list[dict] = [
    {
        "game_id": "demo-nfl-kc-buf",
        "market": "h2h",
        "selection": "Buffalo Bills",
        "confidence": "medium",
        "rationale": "FanDuel is slower than the sharp book here and still has the Bills at +140.",
        "risk_flags": ["short rest for Buffalo"],
    },
    {
        "game_id": "demo-nfl-dal-phi",
        "market": "h2h",
        "selection": "Dallas Cowboys",
        "confidence": "low",
        "rationale": "Dallas is a coin flip on the no-vig line and DraftKings is paying +135 for it.",
        "risk_flags": [],
    },
    {
        "game_id": "demo-nfl-sea-sf",
        "market": "h2h",
        "selection": "Seattle Seahawks",
        "confidence": "low",
        "rationale": "Seattle at home off a bye, and the retail price looks generous.",
        "risk_flags": ["divisional game"],
    },
]


def priced_selections() -> tuple[list, list]:
    """Run the fixture through the real pricing path.

    Returns the candidates that cleared the edge floor and the selections that
    did not, so the page can show both. The second list is the point: a
    selection the model asked for and the prices refused.
    """
    games = demo_games()
    fair_lines = fair_lines_for(games)
    state: FairlineState = {"games": games, "fair_lines": fair_lines, "sim_lines": []}  # type: ignore[typeddict-item]

    candidates = build_candidates(state, games, fair_lines, DEMO_SELECTIONS)
    kept = {(c.game_id, c.selection) for c in candidates}
    dropped = [s for s in DEMO_SELECTIONS if (s["game_id"], s["selection"]) not in kept]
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
    candidates, _ = priced_selections()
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
