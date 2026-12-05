"""Graph-topology test: odds_agent fans out to four parallel nodes that
converge on trends_agent, instead of running weather/injury sequentially."""

from __future__ import annotations

import httpx
import pytest
import respx
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline import cost
from fairline.agents import pick
from fairline.agents.pick import MAX_PICK_TURNS
from fairline.agents.pick_tools import LAST_TURN, REPROMPT
from fairline.db.models import Base
from fairline.graph import _route_after_pick_agent, _route_after_pick_tools, build_graph
from tests.agents.test_pick import _over, _totals_fl, _totals_game
from tests.fake_claude import ScriptedModel, message, text, tool_use
from tests.test_steam import NOW, _snap

_ODDS_BASE = "https://api.the-odds-api.com/v4"


@pytest.mark.asyncio
@respx.mock
async def test_odds_error_short_circuits_to_end(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(401)
    )
    async with httpx.AsyncClient() as client:
        graph = build_graph(client, checkpointer=MemorySaver())
        result = await graph.ainvoke(
            {"sport": "americanfootball_nfl", "target_date": "2026-01-15", "user_id": "u1", "sim_lines": []},
            config={"configurable": {"thread_id": "t1"}},
        )
    assert result.get("error")
    assert result.get("candidates", []) == []


@pytest.mark.asyncio
@respx.mock
async def test_no_games_reaches_hitl_review_with_no_candidates(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, json=[])
    )
    async with httpx.AsyncClient() as client:
        graph = build_graph(client, checkpointer=MemorySaver())
        result = await graph.ainvoke(
            {"sport": "americanfootball_nfl", "target_date": "2026-01-15", "user_id": "u1", "sim_lines": []},
            config={"configurable": {"thread_id": "t2"}},
        )
    assert result.get("candidates", []) == []
    assert result.get("game_weather", {}) == {}
    assert result.get("team_stats", {}) == {}
    assert result.get("steam_signal", {}) == {}


SLATE = {"games": [_totals_game(_over(110, 44.5))], "fair_lines": [_totals_fl()], "sim_lines": []}
PRICE_CHECK = {"game_id": "game-1", "market": "totals"}
SUBMIT_OVER = {
    "picks": [{
        "game_id": "game-1", "market": "totals", "side": "Over", "confidence": "low",
        "rationale": "edge +2.4% at +110", "risk_flags": [],
    }]
}


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def _run_loop(model: ScriptedModel, monkeypatch, thread_id: str, session_factory=None):
    monkeypatch.setattr(pick, "_call_model", model)
    graph = build_graph(None, session_factory=session_factory, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": thread_id}}
    await graph.aupdate_state(cfg, SLATE, as_node="sim_agent")
    await graph.ainvoke(None, cfg)
    return await graph.aget_state(cfg)


@pytest.mark.usefixtures("fresh_cap")
class TestPickLoop:
    @pytest.mark.asyncio
    async def test_the_loop_reaches_the_gate_after_an_accepted_submit(self, monkeypatch):
        model = ScriptedModel(
            message(tool_use("price_check", PRICE_CHECK)),
            message(tool_use("submit_picks", SUBMIT_OVER)),
        )

        state = await _run_loop(model, monkeypatch, "loop-accept")

        assert state.next == ("hitl_review",)
        assert len(state.values["candidates"]) == 1 and state.values["pick_turns"] == 2

    @pytest.mark.asyncio
    async def test_the_stores_reach_both_loop_nodes(self, monkeypatch, session_factory):
        async with session_factory() as session:
            session.add(_snap("Over", -105, 44.5, NOW, market="totals"))
            await session.commit()
        model = ScriptedModel(
            message(tool_use("line_history", PRICE_CHECK)),
            message(tool_use("submit_picks", {"picks": []})),
        )

        state = await _run_loop(model, monkeypatch, "loop-stores", session_factory)

        assert "line_history" in [t["name"] for t in model.requests[0]["tools"]]
        answer = state.values["pick_messages"][2]["content"][0]
        assert answer["tool_use_id"] == state.values["pick_messages"][1]["content"][0]["id"]
        assert answer["is_error"] is False

    @pytest.mark.asyncio
    async def test_a_budget_refusal_mid_loop_keeps_the_transcript(self, monkeypatch):
        monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=0.10))
        model = ScriptedModel(
            message(tool_use("price_check", PRICE_CHECK), input_tokens=30_000, output_tokens=0),
            message(tool_use("price_check", PRICE_CHECK)),
        )

        state = await _run_loop(model, monkeypatch, "loop-budget")

        assert state.values["error"].startswith("Monthly model budget is spent")
        assert len(state.values["pick_messages"]) == 3 and state.values["pick_turns"] == 1
        assert state.next == () and len(model.requests) == 1

    @pytest.mark.asyncio
    async def test_the_loop_stops_at_the_turn_cap(self, monkeypatch):
        check = message(tool_use("price_check", PRICE_CHECK))
        model = ScriptedModel(
            *[check] * 4, message(text("thinking it over"), stop_reason="end_turn"), check, check
        )

        state = await _run_loop(model, monkeypatch, "loop-cap")

        assert len(model.requests) == MAX_PICK_TURNS and state.next == ()
        assert state.values["error"].startswith("Claude reached the 6-turn limit")
        assert not state.values["candidates"]
        assert state.values["pick_messages"][10]["content"] == [
            {"type": "text", "text": REPROMPT},
            {"type": "text", "text": LAST_TURN},
        ]


BRIEF = {"role": "user", "content": "the brief"}
TURN = {"role": "assistant", "content": [{"type": "text", "text": "hmm"}]}
RESULTS = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}


def test_after_a_turn_the_route_is_the_tools():
    assert _route_after_pick_agent({"pick_messages": [BRIEF, TURN], "error": None}) == "pick_tools"


def test_an_error_routes_to_the_gate():
    assert _route_after_pick_agent({"pick_messages": [BRIEF, TURN], "error": "x"}) == "hitl_review"


def test_an_empty_slate_routes_to_the_gate():
    assert _route_after_pick_agent({"candidates": [], "error": None}) == "hitl_review"


def test_the_tools_loop_back_until_the_transcript_ends_on_claude():
    assert _route_after_pick_tools({"pick_messages": [BRIEF, TURN, RESULTS]}) == "pick_agent"
    assert _route_after_pick_tools({"pick_messages": [BRIEF, TURN]}) == "hitl_review"
