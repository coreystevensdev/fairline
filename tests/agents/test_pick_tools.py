from __future__ import annotations

from fairline.agents.pick_tools import check_submit
from tests.agents.test_pick import _over, _totals_fl, _totals_game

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
