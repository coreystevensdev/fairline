from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.agents.pick import MAX_PICK_TURNS, build_candidates
from fairline.agents.pick_tools import (
    LAST_TURN,
    NARROW,
    REJECTED,
    REPROMPT,
    SECOND_SUBMIT,
    _FAVORS,
    check_submit,
    line_history,
    pick_tools,
    _run_call,
    pick_trail,
    price_check,
    simulate,
)
from fairline.db.models import Base
from fairline.sim import SCENARIOS
from fairline.state import BookmakerOdds, FairLine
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
    "implied 47.6% | blended edge +2.4%, EV +5.0% | clears the 2% floor | sharp-only edge +2.4% | confidence at most low"
)


def _state(*results: str) -> dict:
    messages: list[dict] = [{"role": "user", "content": "Over=50.0% (source: pinnacle)"}]
    for n, result in enumerate(results, 1):
        call = {"type": "tool_use", "id": f"t{n}", "name": "price_check",
            "input": {"game_id": "game-1", "market": "totals"}}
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


def test_the_trail_pairs_each_call_with_its_result():
    assert pick_trail(_state(PRICED)["pick_messages"]) == [
        {"tool": "price_check", "input": {"game_id": "game-1", "market": "totals"}, "result": PRICED, "is_error": False}
    ]


def test_an_accepted_submit_is_not_in_the_trail():
    submit = {"type": "tool_use", "id": "s1", "name": "submit_picks", "input": {"picks": []}}
    rejected = {"type": "tool_result", "tool_use_id": "s1", "content": "pick 1: unknown game_id", "is_error": True}
    again = {"type": "tool_use", "id": "s2", "name": "submit_picks", "input": {"picks": []}}
    messages = [
        {"role": "user", "content": "Over=50.0% (source: pinnacle)"},
        {"role": "assistant", "content": [submit]},
        {"role": "user", "content": [rejected]},
        {"role": "assistant", "content": [again]},
    ]
    assert [(t["tool"], t["is_error"]) for t in pick_trail(messages)] == [("submit_picks", True)]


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
        'pick 1: game-1 totals has no side "Over 44.5". Sides: "Over", "Under"'
    ]


def test_a_duplicate_side_is_rejected():
    assert check_submit(_state(PRICED), [_submit_pick(), _submit_pick()])[1] == ["pick 2: duplicate of pick 1"]


def test_an_unknown_confidence_is_rejected():
    assert check_submit(_state(PRICED), [_submit_pick(confidence="certain")])[1] == [
        'pick 1: confidence "certain" is not one of high, medium, low'
    ]


def _band_state(sim: float) -> dict:
    # Over +120 against the sharp 50% is a 4.5% sharp-only edge, medium
    return {**_state(PRICED), "games": [_totals_game(_over(120, 44.5))],
            "sim_lines": [_sim(market="totals", selection="Over 44.5", probability=sim)]}


def test_the_sim_cannot_lift_a_label_past_the_sharp_only_band():
    # a 0.70 sim blends to a 9.5% edge, high without the cap
    state = _band_state(0.70)
    assert check_submit(state, [_submit_pick(confidence="high")])[1] == [
        'pick 1: confidence "high" is above "medium", the highest price_check allows for this side'
    ]
    assert check_submit(state, [_submit_pick(confidence="medium")])[1] == []


def test_the_sim_can_pull_a_label_down():
    # a 0.42 sim blends to a 2.5% edge, which still clears the floor
    assert check_submit(_band_state(0.42), [_submit_pick(confidence="medium")])[1] == [
        'pick 1: confidence "medium" is above "low", the highest price_check allows for this side'
    ]


def test_a_side_no_retail_book_prices_is_rejected():
    assert check_submit(_state(PRICED), [_submit_pick(side="Under")]) == (
        [], ["pick 1: no retail book prices this side at 44.5"]
    )


def test_a_side_under_the_floor_is_rejected_for_that_alone():
    # +105 implies 48.8% against the sharp 50%, a +1.2% edge, and "high" is above its band as well
    state = {**_state(PRICED), "games": [_totals_game(_over(105, 44.5))]}
    assert check_submit(state, [_submit_pick(confidence="high")]) == (
        [], ["pick 1: blended edge +1.2% is below the 2% floor"]
    )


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
    "implied 52.4% | blended edge -2.4%, EV -4.5% | below the 2% floor | sharp-only edge -2.4% | confidence at most low\n"
    'side "Under" at 44.5: sharp 50.0%, sim none, blended 50.0% | no retail book prices this side at 44.5'
)
WITHOUT_INJURIES_TEXT = (
    "Las Vegas Raiders @ Kansas City Chiefs, without_injuries: home win 70.0% (+8.0 pp vs as_reported; "
    "the reported injuries favor Las Vegas Raiders by 8.0 pp) | home cover at -3.5 60.0% (+5.0 pp; "
    "the reported injuries favor Las Vegas Raiders by 5.0 pp) | over 44.5 48.0% (+0.0 pp)"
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
        "without_rest": {"h2h": 0.60, "spreads": 0.55, "totals": 0.45},
        "without_weather": {"h2h": 0.62, "spreads": 0.55, "totals": 0.60},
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
    assert price_check(_state(), "game-1", "h2h") == ("no h2h line for game-1. Markets with a sharp no-vig line: totals", True)
    assert price_check({**_state(), "fair_lines": []}, "game-1", "h2h") == (
        "no h2h line for game-1. Markets with a sharp no-vig line: none", True)


def test_price_check_agrees_with_build_candidates():
    state = _state()
    cand = build_candidates(state, state["games"], state["fair_lines"], [_submit_pick()])[0]
    text, _ = price_check(state, "game-1", "totals")
    assert f"edge {cand.edge_pct:+.1%}, EV {cand.ev_pct:+.1%}" in text
    assert f"{cand.best_book} {cand.best_price:+d}" in text and "clears the 2% floor" in text


def test_price_check_prints_the_band_with_the_sharp_only_edge():
    over = price_check(_band_state(0.70), "game-1", "totals")[0].splitlines()[1]
    assert over.endswith(
        "| blended edge +9.5%, EV +21.0% | clears the 2% floor | sharp-only edge +4.5% | confidence at most medium"
    )


def test_a_moneyline_side_prints_no_point():
    assert 'side "Kansas City Chiefs": sharp 55.0%' in price_check(H2H, "game-1", "h2h")[0]


def test_price_check_takes_the_unders_sim_from_the_sim_agents_over_line():
    state = {**_state(), "games": [_totals_game(_over(-110, 44.5))],
             "sim_lines": [_sim(market="totals", selection="Over 44.5", probability=0.58)]}
    text, _ = price_check(state, "game-1", "totals")
    assert 'side "Over" at 44.5: sharp 50.0%, sim 58.0%' in text
    assert 'side "Under" at 44.5: sharp 50.0%, sim 42.0%' in text


def _gap_state() -> dict:
    # prints sharp 46.8% and sim 57.7%, though unrounded they differ by 10.98, which prints as 11.0
    line = FairLine(game_id="game-1", market="h2h", outcomes=["Kansas City Chiefs", "Las Vegas Raiders"],
                    fair_probs=[0.5324, 0.4676], source_book="pinnacle")
    return {**_state(), "games": [_h2h_game(150)], "fair_lines": [line],
            "sim_lines": [_sim(market="h2h", selection="Las Vegas Raiders", probability=0.5774)]}


def test_price_check_prints_the_sims_gap_from_the_figures_it_prints():
    text, _ = price_check(_gap_state(), "game-1", "h2h")
    assert 'side "Las Vegas Raiders": sharp 46.8%, sim 57.7% (+10.9 pp vs sharp), blended' in text
    assert 'side "Kansas City Chiefs": sharp 53.2%, sim 42.3% (-10.9 pp vs sharp), blended' in text


def test_a_gap_worked_out_from_price_check_traces():
    """Three demo recordings had a submit refused for citing a sim-minus-sharp gap that no tool printed."""
    state = _gap_state()
    text, _ = price_check(state, "game-1", "h2h")
    state = {**state, "pick_messages": _state(text)["pick_messages"]}
    pick = _submit_pick(market="h2h", side="Las Vegas Raiders", rationale="the sim is +10.9 pp above the sharp line")
    assert check_submit(state, [pick])[1] == []


def _change_state() -> dict:
    # prints 42.3% as reported and 44.4% without injuries, though unrounded they differ by 2.16, which prints as 2.2
    scenarios = {"as_reported": {"h2h": 0.4226}, "without_injuries": {"h2h": 0.4442}}
    return {**_gap_state(), "sim_scenarios": {"game-1": scenarios}}


def test_simulate_prints_the_change_from_the_figures_it_prints():
    state = _change_state()
    assert [simulate(state, "game-1", s)[0] for s in ("as_reported", "without_injuries")] == [
        "Las Vegas Raiders @ Kansas City Chiefs, as_reported: home win 42.3% (+0.0 pp vs as_reported)",
        "Las Vegas Raiders @ Kansas City Chiefs, without_injuries: home win 44.4% (+2.1 pp vs as_reported; "
        "the reported injuries favor Las Vegas Raiders by 2.1 pp)",
    ]


def test_a_change_worked_out_from_simulate_traces():
    state = _change_state()
    results = [simulate(state, "game-1", s)[0] for s in ("as_reported", "without_injuries")]
    state = {**state, "pick_messages": _state(*results)["pick_messages"]}
    pick = _submit_pick(market="h2h", side="Las Vegas Raiders",
                        rationale="the reported injuries cost Kansas City 2.1 pp, 44.4% down to 42.3%")
    assert check_submit(state, [pick])[1] == []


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
            _snap("Las Vegas Raiders", 100, None, earlier, book="draftkings", market="h2h"),
            _snap("Las Vegas Raiders", -100, None, NOW, book="draftkings", market="h2h"),
        ])
        await session.commit()
    text, is_error = await line_history(H2H, session_factory, "game-1", "h2h")
    assert 'draftkings "Las Vegas Raiders": +100 -> -100 over 2h 0m, no net move' in text  # both even money
    assert not is_error
    assert ('pinnacle "Las Vegas Raiders": +125 -> +115 over 2h 0m, moved toward "Las Vegas Raiders" '
            "(shorter price); 2 snapshots, low +115, high +125") in text
    assert ('pinnacle "Kansas City Chiefs": -140 -> -130 over 2h 0m, moved away from "Kansas City Chiefs" '
            "(longer price)") in text
    assert 'fanduel "Las Vegas Raiders": +140 -> +140 over 2h 0m, no net move; 2 snapshots, low +140, high +140' in text
    assert 'sharp pinnacle no-vig: "Kansas City Chiefs" 56.8% -> 54.9%, "Las Vegas Raiders" 43.2% -> 45.1%' in text


async def test_line_history_reads_a_new_number_as_the_move(session_factory):
    earlier = NOW - timedelta(hours=2)
    async with session_factory() as session:
        session.add_all([
            _snap("Over", -110, 44.5, earlier, market="totals"),
            _snap("Under", -110, 44.5, earlier, market="totals"),
            _snap("Over", -105, 45.5, NOW, market="totals"),
            _snap("Under", -115, 45.5, NOW, market="totals"),
            _snap("Over", -110, 45.5, earlier, book="draftkings", market="totals"),
            _snap("Under", -110, 45.5, earlier, book="draftkings", market="totals"),
            _snap("Over", -110, 44.5, NOW, book="draftkings", market="totals"),
            _snap("Under", -110, 44.5, NOW, book="draftkings", market="totals"),
        ])
        await session.commit()
    text, _ = await line_history(_state(), session_factory, "game-1", "totals")
    assert 'draftkings "Over": 45.5 -110 -> 44.5 -110 over 2h 0m, moved away from "Over" (easier to win)' in text
    assert 'draftkings "Under": 45.5 -110 -> 44.5 -110 over 2h 0m, moved toward "Under" (harder to win)' in text
    assert ('pinnacle "Over": 44.5 -110 -> 45.5 -105 over 2h 0m, moved toward "Over" (harder to win); '
            "1 snapshot at 45.5, low -105, high -105") in text
    assert 'pinnacle "Under": 44.5 -110 -> 45.5 -115 over 2h 0m, moved away from "Under" (easier to win)' in text
    # the Over's no-vig falls while the line moved toward it, because the two numbers price different bets
    assert ('sharp pinnacle no-vig: "Over" 50.0% at 44.5 -> 48.9% at 45.5, '
            '"Under" 50.0% at 44.5 -> 51.1% at 45.5') in text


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


def test_simulate_names_the_side_each_reported_input_favors():
    assert [simulate(SIM_STATE, "game-1", s)[0] for s in ("without_rest", "without_weather")] == [
        "Las Vegas Raiders @ Kansas City Chiefs, without_rest: home win 60.0% (-2.0 pp vs as_reported; "
        "the reported rest favors Kansas City Chiefs by 2.0 pp) | home cover at -3.5 55.0% (+0.0 pp) "
        "| over 44.5 45.0% (-3.0 pp; the reported rest favors the Over by 3.0 pp)",
        "Las Vegas Raiders @ Kansas City Chiefs, without_weather: home win 62.0% (+0.0 pp vs as_reported) "
        "| home cover at -3.5 55.0% (+0.0 pp) | over 44.5 60.0% (+12.0 pp; the reported weather favors the Under by 12.0 pp)",
    ]


def test_every_scenario_but_as_reported_has_wording():
    # a scenario added to SCENARIOS without wording would raise out of the pick loop, not come back as a tool error
    assert set(_FAVORS) == set(SCENARIOS) - {"as_reported"}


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


def _turn(*calls: tuple[str, dict]) -> dict:
    blocks = [
        {"type": "tool_use", "id": f"call{n}", "name": name, "input": args}
        for n, (name, args) in enumerate(calls)
    ]
    return {"role": "assistant", "content": blocks}


def _after(turn: dict, *results: str, turns: int = 1) -> dict:
    state = _state(*results)
    return {**state, "pick_messages": [*state["pick_messages"], turn], "pick_turns": turns}


PRICE = ("price_check", {"game_id": "game-1", "market": "totals"})
HISTORY = ("line_history", {"game_id": "game-1", "market": "totals"})
SIMULATE = ("simulate", {"game_id": "game-1", "scenario": "as_reported"})
SUBMIT = ("submit_picks", {"picks": [_submit_pick()]})
BAD_SUBMIT = ("submit_picks", {"picks": [_submit_pick(game_id="nope")]})


async def test_an_accepted_submit_ends_the_loop():
    out = await pick_tools(_after(_turn(PRICE, SUBMIT), PRICED))
    assert set(out) == {"candidates", "error"}
    assert [c.selection for c in out["candidates"]] == ["Over 44.5"] and out["error"] is None


async def test_the_results_go_back_in_one_user_message(session_factory):
    tools = ["price_check", "line_history", "simulate", "submit_picks"]
    state = {**_after(_turn(PRICE, HISTORY, SIMULATE)), "games": SIM_STATE["games"],
             "sim_scenarios": SIM_STATE["sim_scenarios"], "pick_tool_names": tools}
    last = (await pick_tools(state, session_factory))["pick_messages"][-1]
    assert last["role"] == "user"
    assert [b["tool_use_id"] for b in last["content"]] == ["call0", "call1", "call2"]
    assert not any(b["is_error"] for b in last["content"])
    assert last["content"][1]["content"] == "no line snapshots for totals on game-1"
    assert last["content"][2]["content"].startswith("Las Vegas Raiders @ Kansas City Chiefs, as_reported: ")


async def test_a_rejected_submit_answers_every_call():
    blocks = (await pick_tools(_after(_turn(PRICE, BAD_SUBMIT, PRICE))))["pick_messages"][-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["call0", "call1", "call2"]
    assert blocks[1]["is_error"] and blocks[1]["content"].endswith(REJECTED)


async def test_a_second_submit_in_a_turn_is_not_run():
    blocks = (await pick_tools(_after(_turn(BAD_SUBMIT, SUBMIT))))["pick_messages"][-1]["content"]
    assert blocks[1] == {"type": "tool_result", "tool_use_id": "call1", "content": SECOND_SUBMIT, "is_error": True}


async def test_calls_past_eight_in_a_turn_are_not_run():
    blocks = (await pick_tools(_after(_turn(*[PRICE] * 9))))["pick_messages"][-1]["content"]
    assert [b["content"] == NARROW for b in blocks] == [False] * 8 + [True]


async def test_a_turn_with_no_tool_call_is_reprompted():
    turn = {"role": "assistant", "content": [{"type": "text", "text": "Looking at the slate."}]}
    assert (await pick_tools(_after(turn)))["pick_messages"][-1]["content"] == [{"type": "text", "text": REPROMPT}]


async def test_the_last_turn_note_follows_the_results():
    blocks = (await pick_tools(_after(_turn(PRICE), turns=MAX_PICK_TURNS - 1)))["pick_messages"][-1]["content"]
    assert blocks[0]["type"] == "tool_result" and blocks[-1] == {"type": "text", "text": LAST_TURN}


async def test_a_tool_that_was_not_offered_is_refused():
    turn = _turn(("simulate", {"game_id": "game-1", "scenario": "as_reported"}))
    block = (await pick_tools(_after(turn)))["pick_messages"][-1]["content"][0]
    assert block["is_error"]
    assert block["content"] == "simulate is not available on this run. Tools: price_check, submit_picks."


async def test_a_figure_from_a_rejected_submit_is_not_a_source():
    cites = ("submit_picks", {"picks": [_submit_pick(rationale="edge 3.1%")]})
    first = _after(_turn(cites))
    rejected = await pick_tools(first)
    again = {**first, "pick_messages": rejected["pick_messages"] + [_turn(cites)], "pick_turns": 2}
    out = await pick_tools(again)
    assert "candidates" not in out
    assert "cites 3.1%" in out["pick_messages"][-1]["content"][0]["content"]


async def test_a_tool_with_no_executor_is_not_answered_as_simulate():
    with pytest.raises(KeyError):
        await _run_call({"games": []}, None, "price_checks", {"game_id": "game-1"})
