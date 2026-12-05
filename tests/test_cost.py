from __future__ import annotations

from fairline import cost
from fairline.agents.pick import SUBMIT_PICKS_TOOL


def test_worst_case_prices_the_tools_and_the_whole_transcript():
    short = {"tools": [], "messages": [{"role": "user", "content": "x"}]}

    long_transcript = {**short, "messages": [{"role": "user", "content": "x" * 40_000}]}
    assert cost.worst_case(long_transcript) > cost.worst_case(short)
    assert cost.worst_case({**short, "tools": [SUBMIT_PICKS_TOOL]}) > cost.worst_case(short)


def test_a_blank_setting_reads_as_unset(monkeypatch):
    # Compares what build_cap passes, not two caps.
    monkeypatch.setattr(cost, "CostCap", dict)
    names = ("FAIRLINE_MONTHLY_BUDGET_USD", "FAIRLINE_CALL_CEILING_USD")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    unset = cost.build_cap()

    for name in names:
        monkeypatch.setenv(name, "")
    assert cost.build_cap() == unset
