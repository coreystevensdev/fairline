"""The allowlist that keeps a resumed run's state typed.

langgraph warns today and says it will block in a future version, and the pin
is `>=1.0.10,<2`. What makes this worth pinning down is the failure shape: a
blocked type does not raise, it deserializes to a plain dict. So the resume path
would break as `'dict' object has no attribute 'pick_id'` inside _hitl_review
and read as a logic bug. An allowlist that is nearly complete is worse than
none, because today every type warns and tomorrow a missing one goes quiet.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from inspect import isclass
from typing import get_args, get_type_hints

import httpx
import pytest
from pydantic import BaseModel

from fairline.graph import _CHECKPOINTED_MODELS, build_graph, checkpoint_serde
from fairline.state import (
    ApprovedPick,
    BetSlip,
    BookmakerOdds,
    FairLine,
    FairlineState,
    GameSnapshot,
    MarketOdds,
    Outcome,
    PickCandidate,
    SimLine,
)


class Smuggled(BaseModel):
    """Not in the allowlist, and importable, so only the allowlist can refuse it.

    This started out defined inside its test, where it was refused for being
    unreachable rather than for being disallowed, and the test passed with the
    allowlist set to True. Module level is the whole point.
    """

    value: int


def _full_state() -> dict:
    """One of every model the state can carry."""
    kickoff = datetime.now(timezone.utc)
    game = GameSnapshot(
        game_id="g",
        sport="americanfootball_nfl",
        home_team="H",
        away_team="A",
        commence_time=kickoff,
        bookmakers=[
            BookmakerOdds(
                key="pinnacle",
                title="Pinnacle",
                markets=[
                    MarketOdds(
                        key="h2h",
                        outcomes=[Outcome(name="H", price=-130), Outcome(name="A", price=115)],
                    )
                ],
            )
        ],
    )
    candidate = PickCandidate(
        pick_id="p1",
        game_id="g",
        sport="americanfootball_nfl",
        home_team="H",
        away_team="A",
        commence_time=kickoff,
        market="h2h",
        selection="A",
        best_book="fanduel",
        best_price=140,
        sharp_probability=0.45,
        sim_probability=None,
        blended_probability=0.45,
        implied_probability=0.4167,
        edge_pct=0.0348,
        ev_pct=0.0834,
        confidence="medium",
        rationale="r",
        risk_flags=[],
    )
    return {
        "sport": "americanfootball_nfl",
        "target_date": "2026-01-11",
        "user_id": "demo",
        "sim_lines": [
            SimLine(game_id="g", home_team="H", away_team="A", market="h2h",
                    selection="A", probability=0.45)
        ],
        "games": [game],
        "fair_lines": [
            FairLine(game_id="g", market="h2h", outcomes=["H", "A"],
                     fair_probs=[0.55, 0.45], source_book="pinnacle")
        ],
        "team_trends": {},
        "game_weather": {},
        "team_injuries": {},
        "team_stats": {},
        "steam_signal": {},
        "candidates": [candidate],
        "approved_picks": [
            ApprovedPick(pick=candidate, approved_at=kickoff, user_id="demo")
        ],
        "bet_slips": [
            BetSlip(pick_id="p1", selection="A", book="fanduel", price=140,
                    stake_units=1.0, prepared_at=kickoff)
        ],
        "run_id": "r",
        "error": None,
    }


def test_the_allowlist_covers_every_model_the_state_declares():
    """Derived from FairlineState, so a new model field fails here immediately.

    This is the half a round-trip test cannot do: a round trip only exercises
    the models the fixture happens to build.
    """
    declared: set[type] = set()
    for annotation in get_type_hints(FairlineState).values():
        for arg in (annotation, *get_args(annotation)):
            if isclass(arg) and issubclass(arg, BaseModel):
                declared.add(arg)

    assert declared, "found no models in FairlineState, so this test proves nothing"
    assert declared <= set(_CHECKPOINTED_MODELS), declared - set(_CHECKPOINTED_MODELS)


def test_a_round_trip_keeps_every_model_its_own_type():
    serde = checkpoint_serde()
    state = _full_state()

    restored = serde.loads_typed(serde.dumps_typed(state))

    assert type(restored["candidates"][0]) is PickCandidate
    assert type(restored["approved_picks"][0]) is ApprovedPick
    assert type(restored["approved_picks"][0].pick) is PickCandidate
    assert type(restored["games"][0]) is GameSnapshot
    assert type(restored["games"][0].bookmakers[0]) is BookmakerOdds
    assert type(restored["fair_lines"][0]) is FairLine
    assert type(restored["sim_lines"][0]) is SimLine
    assert type(restored["bet_slips"][0]) is BetSlip


def test_the_round_trip_is_silent():
    """The warning is the symptom a reader sees, so assert it is gone."""
    serde = checkpoint_serde()
    blob = serde.dumps_typed(_full_state())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        serde.loads_typed(blob)

    unregistered = [w for w in caught if "unregistered type" in str(w.message)]
    assert unregistered == [], [str(w.message) for w in unregistered]


def test_a_finished_loop_round_trips():
    """The transcript is plain dicts and lists, so this guards the shape the
    serializer has to hand back unchanged between the loop's steps."""
    call = {"type": "tool_use", "id": "t1", "name": "price_check", "input": {"game_id": "g", "market": "h2h"}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "priced", "is_error": False}
    submit = {"type": "tool_use", "id": "t2", "name": "submit_picks", "input": {"picks": []}}
    state = {
        **_full_state(),
        "pick_messages": [
            {"role": "user", "content": "the brief"},
            {"role": "assistant", "content": [call]},
            {"role": "user", "content": [result]},
            {"role": "assistant", "content": [submit]},
        ],
        "pick_turns": 2,
        "pick_tool_names": ["price_check", "submit_picks"],
        "sim_scenarios": {"g": {"as_reported": {"h2h": {"H": 0.55, "A": 0.45}}}},
    }
    serde = checkpoint_serde()
    blob = serde.dumps_typed(state)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        restored = serde.loads_typed(blob)

    assert restored == state
    assert [w for w in caught if "unregistered type" in str(w.message)] == []


def _refuses_outsiders(serde) -> bool:
    restored = serde.loads_typed(serde.dumps_typed({"x": Smuggled(value=1)}))
    return isinstance(restored["x"], dict)


def test_a_type_outside_the_allowlist_is_refused():
    """The allowlist has to restrict, not admit everything.

    A blocked type comes back as a dict rather than raising, which is why this
    asserts on the type instead of on an exception.
    """
    assert _refuses_outsiders(checkpoint_serde())


@pytest.mark.asyncio
async def test_the_production_graph_gets_the_allowlist():
    """The default checkpointer is where this actually has to land.

    A bare MemorySaver is permissive, so the typed round trip above passes with
    or without the serde and says nothing. Refusing an outsider is the part that
    only holds when the allowlist is wired in.
    """
    async with httpx.AsyncClient() as client:
        graph = build_graph(client)

    serde = graph.checkpointer.serde
    assert _refuses_outsiders(serde)
    restored = serde.loads_typed(serde.dumps_typed(_full_state()))
    assert type(restored["candidates"][0]) is PickCandidate


@pytest.mark.asyncio
async def test_the_demo_graph_gets_the_allowlist():
    """The gate at /demo resumes a paused run, so it needs the same protection."""
    from fairline.demo import _runs, start_run

    await start_run("serde-probe")
    serde = _runs["serde-probe"].checkpointer.serde
    assert _refuses_outsiders(serde)
