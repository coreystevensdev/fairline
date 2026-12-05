from __future__ import annotations

from fairline import cost
from fairline.agents.pick import SUBMIT_PICKS_TOOL


def test_worst_case_prices_the_tools_and_the_whole_transcript():
    short = {"tools": [], "messages": [{"role": "user", "content": "x"}]}

    long_transcript = {**short, "messages": [{"role": "user", "content": "x" * 40_000}]}
    assert cost.worst_case(long_transcript) > cost.worst_case(short)
    assert cost.worst_case({**short, "tools": [SUBMIT_PICKS_TOOL]}) > cost.worst_case(short)
