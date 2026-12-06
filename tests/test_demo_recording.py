"""The demo fixtures and the recorder that runs the real pick loop against them.

Nothing here reaches the network: the model call is a ScriptedModel, and the
research (trends, sim, line history) runs for real over the fixture rows in an
in-memory database.
"""

from __future__ import annotations

import json

import anthropic
import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import fairline.__main__ as cli
from fairline import cost
from fairline.agents import pick
from fairline.agents.odds import fair_lines_for
from fairline.agents.pick import _brief, build_candidates
from fairline.agents.pick_tools import line_history, pick_tools
from fairline.db.models import Base
from fairline.demo import (
    DEMO_ANCHOR,
    DEMO_INJURY_ENTRIES,
    RECORDING_PATH,
    demo_games,
    demo_injuries,
    demo_research,
    demo_snapshots,
    load_demo_history,
    record_run,
    submitted_picks,
)
from fairline.injuries import injury_margin_adjustment
from fairline.sim import SCENARIOS
from fairline.state import SimLine
from tests.fake_claude import ScriptedModel, message, text, tool_use

KC_BUF = "demo-nfl-kc-buf"
SEA_SF = "demo-nfl-sea-sf"
PASS = {"picks": []}


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    await load_demo_history(factory)
    yield factory
    await engine.dispose()


@pytest.fixture(autouse=True)
def fresh_cap(monkeypatch):
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=5.00))


async def _replay(rec: dict, session_factory) -> list[str]:
    """What no longer reproduces: the brief, the sim lines, or any recorded tool answer."""
    state = await demo_research(session_factory)
    stale = []
    if _brief(state) != rec["messages"][0]["content"]:
        stale.append("brief")
    if [sl.model_dump(mode="json") for sl in state["sim_lines"]] != rec["sim_lines"]:
        stale.append("sim_lines")
    messages = rec["messages"]
    for i, turn in enumerate(messages[:-1]):
        if turn["role"] != "assistant" or messages[i + 1]["role"] != "user":
            continue
        replayed = await pick_tools(
            {
                **state,
                "pick_messages": messages[: i + 1],
                "pick_turns": (i + 1) // 2,
                "pick_tool_names": rec["tool_names"],
            },
            session_factory,
        )
        if replayed["pick_messages"][i + 1] != messages[i + 1]:
            stale.append(f"message {i + 1}")
    accepted = await pick_tools(
        {
            **state,
            "pick_messages": messages,
            "pick_turns": len(messages) // 2,
            "pick_tool_names": rec["tool_names"],
        },
        session_factory,
    )
    if "pick_messages" in accepted or accepted["error"] is not None:
        stale.append("submit")
    return stale


async def test_the_history_ends_at_the_page_prices(session_factory):
    page = {
        (g.game_id, b.key, m.key, o.name): (o.price, o.point)
        for g in demo_games(DEMO_ANCHOR)
        for b in g.bookmakers
        for m in b.markets
        for o in m.outcomes
    }
    latest = {
        (r["game_id"], r["book"], r["market"], r["outcome"]): (r["price"], r["point"])
        for r in demo_snapshots()
        if r["captured_at"] == DEMO_ANCHOR
    }
    assert latest == page


async def test_buffalo_comes_in_on_four_days_rest(session_factory):
    state = await demo_research(session_factory)

    assert state["team_trends"]["Buffalo Bills"]["rest_days"] == 4
    assert state["team_trends"]["Kansas City Chiefs"]["rest_days"] == 7


def test_the_injuries_are_priced_by_the_model():
    priced = demo_injuries()

    assert set(priced) == set(DEMO_INJURY_ENTRIES)
    for team, entries in DEMO_INJURY_ENTRIES.items():
        adjustment, notes = injury_margin_adjustment("americanfootball_nfl", entries)
        assert priced[team] == {"adjustment": adjustment, "notes": notes}
    assert priced["Buffalo Bills"]["adjustment"] != 0


async def test_removing_the_wind_moves_the_seattle_total(session_factory):
    state = await demo_research(session_factory)

    scenarios = state["sim_scenarios"][SEA_SF]
    assert set(scenarios) == set(SCENARIOS)
    assert scenarios["as_reported"]["totals"] < scenarios["without_weather"]["totals"]


async def test_fanduel_lags_the_sharp_move(session_factory):
    state = await demo_research(session_factory)

    trail, is_error = await line_history(state, session_factory, KC_BUF, "h2h")

    assert not is_error
    assert 'fanduel "Buffalo Bills": +140 -> +140' in trail
    assert 'pinnacle "Buffalo Bills": +125 -> +115 over 2h 0m, moved toward "Buffalo Bills" (shorter price)' in trail


async def test_the_attempt_counts_reruns_and_resets_on_new_inputs(session_factory, monkeypatch):
    def submit():
        return message(tool_use("submit_picks", PASS))

    monkeypatch.setattr(pick, "_call_model", ScriptedModel(submit(), submit(), submit()))

    first = await record_run(session_factory)
    second = await record_run(session_factory, previous=first)
    after_a_change = await record_run(session_factory, previous={**first, "fingerprint": "older inputs"})

    assert (first["attempt"], second["attempt"], after_a_change["attempt"]) == (1, 2, 1)
    assert second["fingerprint"] == first["fingerprint"]
    assert first["error"] is None
    assert first["cost_usd"] > 0
    assert first["tool_names"] == ["price_check", "line_history", "simulate", "submit_picks"]


async def test_a_failed_run_is_still_recorded(session_factory, monkeypatch):
    monkeypatch.setattr(
        pick, "_call_model", ScriptedModel(message(text("I can't help with that."), stop_reason="refusal"))
    )

    refused = await record_run(session_factory)

    assert "refusal" in refused["error"]
    assert [m["role"] for m in refused["messages"]] == ["user", "assistant"]

    # a budget refusal never reaches the model, so pick_agent leaves no tool names behind
    cost.generation_cap.record(5.00)
    broke = await record_run(session_factory, previous=refused)

    assert "budget" in broke["error"].lower()
    assert broke["messages"] == []
    assert broke["tool_names"] == refused["tool_names"]
    assert broke["attempt"] == 2


async def test_an_api_error_keeps_the_turns_already_paid_for(session_factory, monkeypatch):
    scripted = ScriptedModel(message(tool_use("price_check", {"game_id": KC_BUF, "market": "h2h"})))

    def drops_on_turn_two(request):
        if scripted.requests:
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.invalid"))
        return scripted(request)

    monkeypatch.setattr(pick, "_call_model", drops_on_turn_two)

    cut_short = await record_run(session_factory)

    assert "APIConnectionError" in cut_short["error"]
    assert "turn 2" in cut_short["error"]
    assert [m["role"] for m in cut_short["messages"]] == ["user", "assistant", "user"]
    assert cut_short["cost_usd"] > 0
    assert cut_short["attempt"] == 1

    again = await record_run(session_factory, previous=cut_short)
    assert again["attempt"] == 2


async def test_an_older_recording_without_an_attempt_restarts_the_count(session_factory, monkeypatch):
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(message(tool_use("submit_picks", PASS))))
    first = await record_run(session_factory)

    monkeypatch.setattr(pick, "_call_model", ScriptedModel(message(tool_use("submit_picks", PASS))))
    assert (await record_run(session_factory, previous={"fingerprint": first["fingerprint"]}))["attempt"] == 1

    monkeypatch.setattr(pick, "_call_model", ScriptedModel(message(tool_use("submit_picks", PASS))))
    assert (await record_run(session_factory, previous={"attempt": 3}))["attempt"] == 1


async def test_record_demo_writes_the_file_and_fails_on_an_error(tmp_path, monkeypatch):
    seen = []

    def canned(error):
        async def fake(factory, previous=None):
            seen.append(previous)
            return {"attempt": len(seen), "cost_usd": 0.0123, "error": error, "messages": ["it" + chr(0x2014) + "was"]}

        return fake

    out = tmp_path / "run.json"
    monkeypatch.setattr("fairline.demo.record_run", canned(None))
    await cli._record_demo(str(out))
    assert json.loads(out.read_text(encoding="utf-8"))["attempt"] == 1
    assert "\\u2014" in out.read_text(encoding="utf-8")

    monkeypatch.setattr("fairline.demo.record_run", canned("the budget is spent"))
    with pytest.raises(SystemExit) as exit_info:
        await cli._record_demo(str(out))

    assert exit_info.value.code == 1
    assert seen[0] is None
    assert seen[1]["attempt"] == 1
    assert json.loads(out.read_text(encoding="utf-8"))["error"] == "the budget is spent"


async def test_the_replay_reproduces_every_tool_result(session_factory, monkeypatch):
    monkeypatch.setattr(
        pick,
        "_call_model",
        ScriptedModel(
            message(tool_use("price_check", {"game_id": KC_BUF, "market": "h2h"})),
            message(tool_use("line_history", {"game_id": KC_BUF, "market": "h2h"})),
            message(tool_use("simulate", {"game_id": SEA_SF, "scenario": "without_weather"})),
            message(tool_use("submit_picks", PASS)),
        ),
    )
    rec = json.loads(json.dumps(await record_run(session_factory)))

    assert [m["role"] for m in rec["messages"]] == ["user"] + ["assistant", "user"] * 3 + ["assistant"]
    assert await _replay(rec, session_factory) == []

    rec["messages"][2]["content"][0]["content"] += " "
    rec["sim_lines"][0]["probability"] += 0.01
    assert await _replay(rec, session_factory) == ["sim_lines", "message 2"]


async def test_the_committed_recording_replays_through_the_current_tools(session_factory):
    assert await _replay(json.loads(RECORDING_PATH.read_text(encoding="utf-8")), session_factory) == []


async def test_a_recorded_submit_the_gate_would_now_reject_is_stale(session_factory):
    rec = json.loads(RECORDING_PATH.read_text(encoding="utf-8"))
    submit = next(b for b in rec["messages"][-1]["content"] if b.get("name") == "submit_picks")
    submit["input"]["picks"][0]["rationale"] += " Books are hanging +777 on it."

    assert await _replay(rec, session_factory) == ["submit"]


def test_the_committed_recording_reached_the_gate():
    rec = json.loads(RECORDING_PATH.read_text(encoding="utf-8"))
    submit = next(b for b in rec["messages"][-1]["content"] if b.get("name") == "submit_picks")
    games = demo_games()
    sim_lines = [SimLine.model_validate(s) for s in rec["sim_lines"]]
    assert rec["error"] is None
    candidates = build_candidates({"sim_lines": sim_lines}, games, fair_lines_for(games), submit["input"]["picks"])
    assert len(candidates) == len(submitted_picks(rec))
