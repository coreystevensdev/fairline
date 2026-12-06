from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.agents import pick
from fairline.agents.pick import MAX_PICK_TURNS, TOOLS_BY_NAME, _brief, offered_tools, pick_agent
from fairline.db.models import Base
from tests.agents.test_pick import _over, _totals_fl, _totals_game
from tests.fake_claude import ScriptedModel, message, text, tool_use
from tests.test_steam import NOW, _snap

pytestmark = pytest.mark.usefixtures("fresh_cap")


def test_every_tool_is_offered_with_history_and_scenarios():
    state = {"sim_scenarios": {"game-1": {"as_reported": {"h2h": 0.6}}}}
    assert offered_tools(state, True) == ["price_check", "line_history", "simulate", "submit_picks"]


def test_line_history_is_left_off_without_snapshots():
    assert "line_history" not in offered_tools({"sim_scenarios": {"game-1": {}}}, False)


def test_simulate_is_left_off_without_scenarios():
    assert "simulate" not in offered_tools({"sim_scenarios": {}}, True)
    assert offered_tools({}, False) == ["price_check", "submit_picks"]


def _objects(schema: dict):
    if schema.get("type") == "object":
        yield schema
    for child in schema.get("properties", {}).values():
        yield from _objects(child)
    if "items" in schema:
        yield from _objects(schema["items"])


def test_every_tool_is_strict_and_closed():
    for tool in TOOLS_BY_NAME.values():
        assert tool["strict"] is True
        for obj in _objects(tool["input_schema"]):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])


SLATE = {"games": [_totals_game(_over(110, 44.5))], "fair_lines": [_totals_fl()], "sim_lines": []}
PRICE_CHECK = {"game_id": "game-1", "market": "totals"}
NAMES = ["price_check", "simulate", "submit_picks"]


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _transcript() -> list[dict]:
    call = {"type": "tool_use", "id": "t1", "name": "price_check", "input": PRICE_CHECK}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "priced", "is_error": False}
    return [
        {"role": "user", "content": _brief(SLATE)},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [result]},
    ]


async def test_the_first_turn_sends_the_brief_and_fixes_the_tool_list(monkeypatch):
    model = ScriptedModel(message(tool_use("price_check", PRICE_CHECK)))
    monkeypatch.setattr(pick, "_call_model", model)

    out = await pick_agent(SLATE)

    assert model.requests[0]["messages"] == [{"role": "user", "content": _brief(SLATE)}]
    assert [t["name"] for t in model.requests[0]["tools"]] == ["price_check", "submit_picks"]
    assert out["pick_tool_names"] == ["price_check", "submit_picks"]
    assert out["pick_turns"] == 1 and len(out["pick_messages"]) == 2 and out["error"] is None


def test_the_brief_says_no_betting_split_data_exists():
    assert "No betting-split data exists here" in _brief(SLATE)


async def test_a_later_turn_replays_the_transcript_and_the_stored_tools(monkeypatch):
    model = ScriptedModel(message(tool_use("submit_picks", {"picks": []})))
    monkeypatch.setattr(pick, "_call_model", model)
    transcript = _transcript()

    # no sim_scenarios on the state, so simulate stays only because the list is stored
    await pick_agent({**SLATE, "pick_turns": 1, "pick_messages": transcript, "pick_tool_names": NAMES})

    assert [t["name"] for t in model.requests[0]["tools"]] == NAMES
    assert model.requests[0]["messages"] == transcript


async def test_line_history_is_offered_when_the_slate_has_snapshots(monkeypatch, session_factory):
    async with session_factory() as session:
        session.add(_snap("Over", -105, 44.5, NOW, market="totals"))
        await session.commit()
    model = ScriptedModel(message(tool_use("price_check", PRICE_CHECK)))
    monkeypatch.setattr(pick, "_call_model", model)

    await pick_agent(SLATE, session_factory)

    assert "line_history" in [t["name"] for t in model.requests[0]["tools"]]


async def test_the_turn_cap_refuses_a_seventh_call(monkeypatch):
    model = ScriptedModel()
    monkeypatch.setattr(pick, "_call_model", model)

    out = await pick_agent(
        {**SLATE, "pick_turns": MAX_PICK_TURNS, "pick_messages": _transcript(), "pick_tool_names": NAMES}
    )

    assert model.requests == []
    assert out["error"] == "Claude reached the 6-turn limit without an accepted submit_picks, so no picks were generated."


@pytest.mark.parametrize(
    "stop_reason", ["refusal", "max_tokens", "stop_sequence", "pause_turn", "model_context_window_exceeded"]
)
async def test_a_stop_that_ran_nothing_ends_the_run(monkeypatch, stop_reason):
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(message(text("..."), stop_reason=stop_reason)))

    out = await pick_agent(SLATE)

    assert out["candidates"] == []
    assert out["error"] == (
        f"Claude's turn ended with stop_reason {stop_reason}, so nothing from it ran and no picks were generated."
    )
