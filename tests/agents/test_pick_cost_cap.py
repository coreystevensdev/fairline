"""The one place fairline spends money.

rolling-cost-cap has been a declared dependency since the repo was created and
was imported nowhere, while pick_agent constructed an Anthropic client and
called it with max_tokens=4096. The demo is safe today only because it serves
seeded rows and never reaches this path, which is not the same as a guard.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from fairline import cost
from fairline.agents import pick
from fairline.state import FairLine, GameSnapshot
from tests.fake_claude import ScriptedModel, message, text, tool_use

pytestmark = pytest.mark.usefixtures("fresh_cap")

GAME = GameSnapshot(
    game_id="game-1",
    sport="americanfootball_nfl",
    home_team="Kansas City Chiefs",
    away_team="Las Vegas Raiders",
    commence_time=datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc),
    bookmakers=[],
)
FAIR = FairLine(
    game_id="game-1",
    market="h2h",
    outcomes=["Kansas City Chiefs", "Las Vegas Raiders"],
    fair_probs=[0.58, 0.42],
    source_book="pinnacle",
)


def _state():
    return {"games": [GAME], "fair_lines": [FAIR]}


def _turn(**usage):
    return message(tool_use("price_check", {"game_id": "game-1", "market": "h2h"}), **usage)


@pytest.mark.asyncio
async def test_an_exhausted_budget_refuses_before_calling_the_model(monkeypatch):
    model = ScriptedModel()
    cost.generation_cap.record(1.00)
    monkeypatch.setattr(pick, "_call_model", model)

    out = await pick.pick_agent(_state())

    assert model.requests == []
    assert out["candidates"] == []
    assert out["error"] and "budget" in out["error"].lower()


@pytest.mark.asyncio
async def test_the_recorded_cost_is_what_the_call_used(monkeypatch):
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(_turn(input_tokens=3_000, output_tokens=900)))
    before = cost.generation_cap.monthly_spend

    await pick.pick_agent(_state())

    spent = cost.generation_cap.monthly_spend - before
    expected = (3_000 / 1e6) * cost.ANTHROPIC_INPUT_PER_MTOK + (900 / 1e6) * cost.ANTHROPIC_OUTPUT_PER_MTOK
    assert spent == pytest.approx(expected, abs=1e-9)


@pytest.mark.asyncio
async def test_a_refusal_is_a_graph_error_not_an_exception(monkeypatch):
    """The graph routes to the gate on state['error']. Raising instead would
    take down a run that had already paid for four research nodes."""
    cost.generation_cap.record(1.00)
    monkeypatch.setattr(pick, "_call_model", ScriptedModel())

    out = await pick.pick_agent(_state())

    assert isinstance(out, dict)
    assert "error" in out


@pytest.mark.asyncio
async def test_the_cap_is_shared_across_runs(monkeypatch):
    """A per-call cap caps nothing: every run would start with a full budget."""
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(_turn(), _turn()))

    await pick.pick_agent(_state())
    after_one = cost.generation_cap.monthly_spend
    await pick.pick_agent(_state())

    assert cost.generation_cap.monthly_spend > after_one


@pytest.mark.asyncio
async def test_evaluate_runs_once_per_model_call(monkeypatch):
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(_turn(), _turn()))

    first = await pick.pick_agent(_state())
    await pick.pick_agent({**_state(), **first})

    assert cost.generation_cap.monthly_spend == pytest.approx(2 * cost.call_cost(3000, 400))


@pytest.mark.asyncio
async def test_terse_completions_do_not_poison_the_rolling_median(monkeypatch):
    """The trap the multiplier exists for.

    The pre-call estimate is the worst case, the ledger holds the actual, and a
    short answer costs about a quarter of the worst case. At the default 3x
    multiplier the sixth call reads its own estimate as an anomaly and refuses
    forever. Six calls here because min_samples is 5.
    """
    monkeypatch.setattr(
        pick, "_call_model", ScriptedModel(*[_turn(input_tokens=3_983, output_tokens=300) for _ in range(6)])
    )

    for _ in range(6):
        out = await pick.pick_agent(_state())
        assert out["error"] is None, f"refused after {cost.generation_cap.monthly_spend:.4f} spent"

    assert cost.generation_cap.median is not None


@pytest.mark.asyncio
async def test_the_budget_is_not_crossed_by_the_call_that_finds_it(monkeypatch):
    """Spend stops below the budget, not above it.

    taxcite probes with check(0.0), so the call that crosses its budget is
    still paid for and only the next one is refused. Estimating first means the
    last call fairline makes is one it could afford.
    """
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(*[_turn(input_tokens=3_000, output_tokens=900)] * 12))
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=0.10))

    errors = []
    for _ in range(12):
        errors.append((await pick.pick_agent(_state()))["error"])

    assert any(e for e in errors), "the budget was never enforced"
    assert cost.generation_cap.monthly_spend <= 0.10


@pytest.mark.asyncio
async def test_a_long_transcript_is_priced_before_the_call(monkeypatch):
    """The estimate has to see the replayed transcript, which grows every turn."""
    model = ScriptedModel()
    monkeypatch.setattr(pick, "_call_model", model)
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=0.20))
    state = {
        **_state(),
        "pick_turns": 1,
        "pick_tool_names": ["price_check", "submit_picks"],
        "pick_messages": [
            {"role": "user", "content": "the brief"},
            {"role": "assistant", "content": "x" * 400_000},
        ],
    }

    out = await pick.pick_agent(state)

    assert model.requests == []
    assert out["error"].startswith("Monthly model budget is spent")


@pytest.mark.asyncio
async def test_a_refusal_names_the_limit_that_refused(monkeypatch):
    """Waiting for next month only helps with the budget, so a call refused for
    its size can't say the month's money is gone."""
    monkeypatch.setattr(pick, "_call_model", ScriptedModel())
    unusual = cost.build_cap()
    for _ in range(5):
        unusual.record(0.001)
    monkeypatch.setenv("FAIRLINE_CALL_CEILING_USD", "0.01")
    too_large = cost.build_cap()

    errors = []
    for cap in (unusual, too_large):
        monkeypatch.setattr(cost, "generation_cap", cap)
        errors.append((await pick.pick_agent(_state()))["error"])

    assert errors[0].startswith("This model call could cost far more than recent ones")
    assert errors[1].startswith("This model call could cost more than the limit for one call")


@pytest.mark.asyncio
async def test_concurrent_turns_cannot_both_pass_the_budget(monkeypatch):
    """Two runs share the cap. Without a lock the second check runs while the
    first call is still out, against a ledger that does not hold its spend."""
    heavy = dict(input_tokens=30_000, output_tokens=0)
    model = ScriptedModel(_turn(**heavy), _turn(**heavy))
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=0.10))
    monkeypatch.setattr(pick, "_call_model", model)
    monkeypatch.setattr(pick, "_model_lock", asyncio.Lock())

    results = await asyncio.gather(pick.pick_agent(_state()), pick.pick_agent(_state()))

    assert len(model.requests) == 1
    errors = [r["error"] for r in results]
    assert errors.count(None) == 1
    assert next(e for e in errors if e).startswith("Monthly model budget is spent")


@pytest.mark.asyncio
async def test_a_call_that_trips_the_ceiling_after_the_fact_is_logged(monkeypatch, caplog):
    """The gap the module's own docstring names: the cap detects that money was
    spent, it does not prevent the spend. A 2M-token completion costs $30.01
    against a $0.40 per-call ceiling, and the pre-call estimate of $0.06 had no
    way to refuse it.

    This guard only logs, so the return value proves nothing about it; the
    assertion has to be on the log record.
    """
    import logging

    monkeypatch.setattr(pick, "_call_model", ScriptedModel(_turn(input_tokens=3_000, output_tokens=2_000_000)))

    with caplog.at_level(logging.WARNING, logger="fairline.agents.pick"):
        result = await pick.pick_agent(_state())

    assert result["error"] is None  # the turn is kept; the spend is the problem
    tripped = [r for r in caplog.records if "tripped" in r.message]
    assert tripped, "a call over the ceiling was not reported"
    assert "absolute-ceiling" in tripped[0].getMessage()
    assert "30.0" in tripped[0].getMessage()


@pytest.mark.asyncio
async def test_a_reply_without_a_tool_call_is_kept_as_a_turn(monkeypatch):
    """Claude answering in prose is a turn like any other: pick_tools reprompts
    it, and the turn cap is what ends a model that never calls a tool."""
    reply = "I would rather explain my reasoning than call the tool."
    monkeypatch.setattr(pick, "_call_model", ScriptedModel(message(text(reply), stop_reason="end_turn")))

    result = await pick.pick_agent(_state())

    assert result["error"] is None
    assert result["pick_turns"] == 1
    assert result["pick_messages"][-1] == {"role": "assistant", "content": [{"type": "text", "text": reply}]}
