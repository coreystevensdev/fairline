"""The README claims no bet-slip code exists. This is what makes that checkable.

`BetSlip` is declared in `FairlineState`, initialised to `[]` by the API, read by
nothing, and allowlisted on the checkpoint serializer. That combination is
exactly the kind of leftover that grows a writer one day, at which point the
overview's "nothing here places a wager" quietly stops being true.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from fairline.graph import build_graph

_SRC = Path(__file__).resolve().parent.parent / "src" / "fairline"


def test_nothing_constructs_a_bet_slip():
    hits = [
        f"{path.relative_to(_SRC)}:{n}"
        for path in sorted(_SRC.rglob("*.py"))
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        # The class statement is the declaration, which is allowed and is the
        # whole point: the type exists and nothing builds one.
        if "BetSlip(" in line and not line.lstrip().startswith("class ")
    ]

    assert hits == [], (
        "Something builds a BetSlip now. The README says no bet-slip code "
        f"exists and the pipeline ends at validate_agent: {hits}"
    )


def test_the_state_still_only_declares_it():
    """The annotation is allowed. A default that is not empty would not be."""
    text = (_SRC / "state.py").read_text(encoding="utf-8")

    assert "bet_slips: list[BetSlip]" in text


@pytest.mark.asyncio
async def test_the_graph_has_no_bet_slip_node():
    """The diagram ends at END, so the graph has to as well."""
    async with httpx.AsyncClient() as client:
        graph = build_graph(client)

    names = set(graph.get_graph().nodes)
    assert not [n for n in names if "slip" in n.lower()], names
    assert "validate_agent" in names
