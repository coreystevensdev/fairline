"""The one place fairline spends money.

rolling-cost-cap has been a declared dependency since the repo was created and
was imported nowhere, while pick_agent constructed an Anthropic client and
called it with max_tokens=4096. The demo is safe today only because it serves
seeded rows and never reaches this path, which is not the same as a guard.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from fairline import cost
from fairline.agents import pick
from fairline.state import FairLine, GameSnapshot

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


@pytest.fixture(autouse=True)
def fresh_cap(monkeypatch):
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=1.00))


class _Usage:
    input_tokens = 3_000
    output_tokens = 900


class _Resp:
    class _Block:
        type = "tool_use"
        name = "submit_picks"
        input = {"picks": []}

    content = [_Block()]
    usage = _Usage()


@pytest.mark.asyncio
async def test_an_exhausted_budget_refuses_before_calling_the_model(monkeypatch):
    called = False

    def must_not_run(*a, **kw):
        nonlocal called
        called = True
        raise AssertionError("the model was called after the budget was spent")

    cost.generation_cap.record(1.00)
    monkeypatch.setattr(pick, "_call_model", must_not_run)

    out = await pick.pick_agent(_state())

    assert called is False
    assert out["candidates"] == []
    assert out["error"] and "budget" in out["error"].lower()


@pytest.mark.asyncio
async def test_the_recorded_cost_is_what_the_call_used(monkeypatch):
    monkeypatch.setattr(pick, "_call_model", lambda prompt: _Resp())
    before = cost.generation_cap.monthly_spend

    await pick.pick_agent(_state())

    spent = cost.generation_cap.monthly_spend - before
    expected = (3_000 / 1e6) * cost.ANTHROPIC_INPUT_PER_MTOK + (900 / 1e6) * cost.ANTHROPIC_OUTPUT_PER_MTOK
    assert spent == pytest.approx(expected, abs=1e-9)


@pytest.mark.asyncio
async def test_a_refusal_is_a_graph_error_not_an_exception(monkeypatch):
    """The graph short-circuits to END on state['error']. Raising instead would
    take down a run that had already paid for four research nodes."""
    def must_not_run(*a, **kw):
        raise AssertionError("called despite an exhausted budget")

    cost.generation_cap.record(1.00)
    monkeypatch.setattr(pick, "_call_model", must_not_run)

    out = await pick.pick_agent(_state())

    assert isinstance(out, dict)
    assert "error" in out


@pytest.mark.asyncio
async def test_the_cap_is_shared_across_runs(monkeypatch):
    """A per-call cap caps nothing: every run would start with a full budget."""
    monkeypatch.setattr(pick, "_call_model", lambda prompt: _Resp())

    await pick.pick_agent(_state())
    after_one = cost.generation_cap.monthly_spend
    await pick.pick_agent(_state())

    assert cost.generation_cap.monthly_spend > after_one


@pytest.mark.asyncio
async def test_terse_completions_do_not_poison_the_rolling_median(monkeypatch):
    """The trap the multiplier exists for.

    The pre-call estimate is the worst case, the ledger holds the actual, and a
    short answer costs about a quarter of the worst case. At the default 3x
    multiplier the sixth call reads its own estimate as an anomaly and refuses
    forever. Six calls here because min_samples is 5.
    """
    class _Terse(_Resp):
        class _U:
            input_tokens = 3_983
            output_tokens = 300
        usage = _U()

    monkeypatch.setattr(pick, "_call_model", lambda prompt: _Terse())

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
    monkeypatch.setattr(pick, "_call_model", lambda prompt: _Resp())
    monkeypatch.setattr(cost, "generation_cap", cost.build_cap(monthly_budget=0.10))

    errors = []
    for _ in range(12):
        errors.append((await pick.pick_agent(_state()))["error"])

    assert any(e for e in errors), "the budget was never enforced"
    assert cost.generation_cap.monthly_spend <= 0.10


class _RunawayUsage:
    """A response far larger than the prompt implied. worst_case() is computed
    from the prompt, so the pre-call check cannot see this coming."""

    input_tokens = 3_000
    output_tokens = 2_000_000


class _RunawayResp:
    class _Block:
        type = "tool_use"
        name = "submit_picks"
        input = {"picks": []}

    content = [_Block()]
    usage = _RunawayUsage()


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

    monkeypatch.setattr(pick, "_call_model", lambda prompt: _RunawayResp())

    with caplog.at_level(logging.WARNING, logger="fairline.agents.pick"):
        result = await pick.pick_agent(_state())

    assert result["error"] is None  # the picks still come back; the spend is the problem
    tripped = [r for r in caplog.records if "tripped" in r.message]
    assert tripped, "a call over the ceiling was not reported"
    assert "absolute-ceiling" in tripped[0].getMessage()
    assert "30.0" in tripped[0].getMessage()


class _NoToolResp:
    class _Block:
        type = "text"
        text = "I would rather explain my reasoning than call the tool."

    content = [_Block()]
    usage = _Usage()


@pytest.mark.asyncio
async def test_a_reply_without_the_tool_call_returns_an_error(monkeypatch):
    """Claude answering in prose instead of calling submit_picks is a real
    failure mode for forced tool use, and it has to surface as an error rather
    than an empty run that looks like "no edges today"."""
    monkeypatch.setattr(pick, "_call_model", lambda prompt: _NoToolResp())

    result = await pick.pick_agent(_state())

    assert result == {"candidates": [], "error": "Claude did not call submit_picks"}
