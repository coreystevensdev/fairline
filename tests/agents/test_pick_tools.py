from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.agents.pick import build_candidates
from fairline.agents.pick_tools import check_submit, line_history, price_check, simulate
from fairline.db.models import Base
from fairline.state import BookmakerOdds
from tests.agents.test_pick import (
    PINNACLE_SPREADS,
    _fl,
    _h2h_game,
    _over,
    _retail_game,
    _sim,
    _totals_fl,
    _totals_game,
)
from tests.test_steam import NOW, _snap

PRICED = (
    'side "Over" at 44.5: sharp 50.0%, sim none, blended 50.0% | best retail draftkings +110, '
    "implied 47.6% | edge +2.4%, EV +5.0% | clears the 2% floor"
)


def _state(*results: str) -> dict:
    messages: list[dict] = [{"role": "user", "content": "Over=50.0% (source: pinnacle)"}]
    for n, result in enumerate(results, 1):
        call = {"type": "tool_use", "id": f"t{n}", "name": "price_check", "input": {}}
        messages.append({"role": "assistant", "content": [call]})
        block = {"type": "tool_result", "tool_use_id": f"t{n}", "content": result, "is_error": False}
        messages.append({"role": "user", "content": [block]})
    return {
        "games": [_totals_game(_over(110, 44.5))],
        "fair_lines": [_totals_fl()],
        "sim_lines": [],
        "pick_tool_names": ["price_check", "submit_picks"],
        "pick_turns": len(results),
        "pick_messages": messages,
    }


def _submit_pick(**changes) -> dict:
    pick = {
        "game_id": "game-1",
        "market": "totals",
        "side": "Over",
        "confidence": "low",
        "rationale": "edge +2.4% at +110",
        "risk_flags": [],
    }
    return pick | changes


def test_an_unknown_game_is_rejected():
    assert check_submit(_state(), [_submit_pick(game_id="nope")]) == ([], ['pick 1: unknown game_id "nope"'])


def test_a_market_with_no_fair_line_is_rejected():
    errors = check_submit(_state(), [_submit_pick(market="h2h", side="Kansas City Chiefs")])[1]
    assert errors == ["pick 1: no h2h line for game-1"]


def test_a_side_that_is_not_an_outcome_is_rejected():
    assert check_submit(_state(), [_submit_pick(side="Over 44.5")])[1] == [
        'pick 1: side "Over 44.5" is not an outcome of game-1 totals. Outcomes: "Over", "Under"'
    ]


def test_a_duplicate_side_is_rejected():
    assert check_submit(_state(PRICED), [_submit_pick(), _submit_pick()])[1] == ["pick 2: duplicate of pick 1"]


def test_an_unknown_confidence_is_rejected():
    assert check_submit(_state(PRICED), [_submit_pick(confidence="certain")])[1] == [
        'pick 1: confidence "certain" is not one of high, medium, low'
    ]


def test_an_untraced_figure_is_named():
    pick = _submit_pick(rationale="edge 3.1%", risk_flags=["line at -140"])
    assert check_submit(_state(PRICED), [pick])[1] == [
        "pick 1: cites 3.1%, -140, not found in the brief or any tool result"
    ]


def test_a_figure_from_an_earlier_tool_result_passes():
    candidates, errors = check_submit(_state(PRICED), [_submit_pick()])
    assert errors == [] and [c.selection for c in candidates] == ["Over 44.5"]


def test_a_figure_from_a_failed_tool_result_does_not_count():
    state = _state(PRICED)
    state["pick_messages"][-1]["content"][0]["is_error"] = True
    assert check_submit(state, [_submit_pick(rationale="edge +2.4%")])[1] == [
        "pick 1: cites +2.4%, not found in the brief or any tool result"
    ]


def test_a_rounded_figure_passes():
    assert check_submit(_state(PRICED), [_submit_pick(rationale="about 2% edge at +110")])[1] == []


def test_an_empty_submit_is_accepted():
    assert check_submit(_state(), []) == ([], [])


TOTALS_TEXT = (
    "Las Vegas Raiders @ Kansas City Chiefs, totals, sharp book pinnacle\n"
    'side "Over" at 44.5: sharp 50.0%, sim none, blended 50.0% | best retail draftkings -110, '
    "implied 52.4% | edge -2.4%, EV -4.5% | below the 2% floor\n"
    'side "Under" at 44.5: sharp 50.0%, sim none, blended 50.0% | no retail book prices this side at 44.5'
)
WITHOUT_INJURIES_TEXT = (
    "Las Vegas Raiders @ Kansas City Chiefs, without_injuries: home win 70.0% (+8.0 pp vs as_reported) "
    "| home cover at -3.5 60.0% (+5.0 pp) | over 44.5 48.0% (+0.0 pp)"
)


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _sim_game():
    totals = _totals_game().bookmakers[0].markets
    pinnacle = BookmakerOdds(key="pinnacle", title="Pinnacle", markets=[*PINNACLE_SPREADS.markets, *totals])
    return _retail_game([pinnacle])


SIM_STATE = {
    **_state(),
    "games": [_sim_game()],
    "sim_scenarios": {"game-1": {
        "as_reported": {"h2h": 0.62, "spreads": 0.55, "totals": 0.48},
        "without_injuries": {"h2h": 0.70, "spreads": 0.60, "totals": 0.48},
    }},
}
H2H = {**_state(), "games": [_h2h_game(150)], "fair_lines": [_fl("h2h")]}


def test_price_check_prints_every_side():
    state = {**_state(), "games": [_totals_game(_over(-110, 44.5))]}
    assert price_check(state, "game-1", "totals") == (TOTALS_TEXT, False)


def test_price_check_lists_the_slate_for_an_unknown_game():
    assert price_check(_state(), "nope", "totals") == (
        'unknown game_id "nope". Games on this slate: game-1 (Las Vegas Raiders @ Kansas City Chiefs)', True)


def test_price_check_lists_the_markets_with_a_fair_line():
    assert price_check(_state(), "game-1", "h2h") == ("no h2h line for game-1. Markets with a fair line: totals", True)
    assert price_check({**_state(), "fair_lines": []}, "game-1", "h2h") == (
        "no h2h line for game-1. Markets with a fair line: none", True)


def test_price_check_agrees_with_build_candidates():
    state = _state()
    cand = build_candidates(state, state["games"], state["fair_lines"], [_submit_pick()])[0]
    text, _ = price_check(state, "game-1", "totals")
    assert f"edge {cand.edge_pct:+.1%}, EV {cand.ev_pct:+.1%}" in text
    assert f"{cand.best_book} {cand.best_price:+d}" in text and "clears the 2% floor" in text


def test_a_moneyline_side_prints_no_point():
    assert 'side "Kansas City Chiefs": sharp 55.0%' in price_check(H2H, "game-1", "h2h")[0]


def test_price_check_takes_the_unders_sim_from_the_sim_agents_over_line():
    state = {**_state(), "games": [_totals_game(_over(-110, 44.5))],
             "sim_lines": [_sim(market="totals", selection="Over 44.5", probability=0.58)]}
    text, _ = price_check(state, "game-1", "totals")
    assert 'side "Over" at 44.5: sharp 50.0%, sim 58.0%' in text
    assert 'side "Under" at 44.5: sharp 50.0%, sim 42.0%' in text


async def test_line_history_lists_each_book_and_side(session_factory):
    earlier = NOW - timedelta(hours=2)
    async with session_factory() as session:
        session.add_all([
            _snap("Kansas City Chiefs", -140, None, earlier, market="h2h"),
            _snap("Las Vegas Raiders", 125, None, earlier, market="h2h"),
            _snap("Kansas City Chiefs", -130, None, NOW, market="h2h"),
            _snap("Las Vegas Raiders", 115, None, NOW, market="h2h"),
            _snap("Las Vegas Raiders", 140, None, earlier, book="fanduel", market="h2h"),
            _snap("Las Vegas Raiders", 140, None, NOW, book="fanduel", market="h2h"),
        ])
        await session.commit()
    text, is_error = await line_history(H2H, session_factory, "game-1", "h2h")
    assert not is_error
    assert 'pinnacle "Las Vegas Raiders": +125 -> +115, low +115, high +125, 2 snapshots over 2h 0m' in text
    assert 'fanduel "Las Vegas Raiders": +140 -> +140, low +140, high +140, 2 snapshots over 2h 0m' in text
    assert 'sharp pinnacle no-vig: "Kansas City Chiefs"' in text


async def test_line_history_says_what_it_does_not_have(session_factory):
    assert await line_history(H2H, session_factory, "game-1", "h2h") == (
        "no line snapshots for h2h on game-1", False)
    async with session_factory() as session:
        session.add(_snap("Kansas City Chiefs", -140, None, NOW, market="h2h"))
        await session.commit()
    assert "sharp pinnacle no-vig: not available" in (await line_history(H2H, session_factory, "game-1", "h2h"))[0]


async def test_line_history_needs_both_sharp_sides_at_the_first_poll(session_factory):
    async with session_factory() as session:
        session.add_all([
            _snap("Kansas City Chiefs", -140, None, NOW - timedelta(hours=2), market="h2h"),
            _snap("Kansas City Chiefs", -130, None, NOW, market="h2h"),
            _snap("Las Vegas Raiders", 115, None, NOW, market="h2h"),
        ])
        await session.commit()
    text, _ = await line_history(H2H, session_factory, "game-1", "h2h")
    assert "sharp pinnacle no-vig: not available" in text


async def test_line_history_checks_the_game_and_market(session_factory):
    assert (await line_history(_state(), session_factory, "nope", "totals"))[1] is True
    assert (await line_history(_state(), session_factory, "game-1", "h2h"))[1] is True


def test_simulate_reports_the_change_from_as_reported():
    assert simulate(SIM_STATE, "game-1", "without_injuries") == (WITHOUT_INJURIES_TEXT, False)


def test_simulate_checks_the_game_and_scenario():
    assert simulate(SIM_STATE, "nope", "as_reported")[1] is True
    assert simulate(SIM_STATE, "game-1", "x") == (
        'unknown scenario "x". Scenarios: as_reported, without_injuries, without_rest, without_weather', True)


def test_simulate_without_a_fit_says_so():
    assert simulate({**SIM_STATE, "sim_scenarios": {}}, "game-1", "as_reported") == ("no sim for game-1", False)


def test_simulate_flags_a_caller_line():
    home = {**SIM_STATE, "sim_lines": [_sim(market="h2h", selection="Kansas City Chiefs", probability=0.80)]}
    assert simulate(home, "game-1", "as_reported")[0].endswith(" | pricing uses a caller-supplied sim of 80.0% for h2h")
    away = {**SIM_STATE, "sim_lines": [_sim(market="h2h", selection="Las Vegas Raiders", probability=0.30)]}
    assert simulate(away, "game-1", "as_reported")[0].endswith(" | pricing uses a caller-supplied sim of 70.0% for h2h")
    same = {**SIM_STATE, "sim_lines": [_sim(market="h2h", selection="Kansas City Chiefs", probability=0.62)]}
    assert "caller-supplied" not in simulate(same, "game-1", "as_reported")[0]
    under = {**SIM_STATE, "sim_lines": [_sim(market="totals", selection="Under 44.5", probability=0.30)]}
    assert simulate(under, "game-1", "as_reported")[0].endswith(" | pricing uses a caller-supplied sim of 70.0% for totals")
