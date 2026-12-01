"""The public approval gate at /demo.

Two things are worth pinning here. The gate has to actually pause, because a
page that only looks like a human-in-the-loop step is the thing this repo claims
not to be. And the figures on it have to come from the production pricing path,
because a fixed number presented as a computed one is a claim about the maths.
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

import fairline.db.session as db_session


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("FAIRLINE_ENV", raising=False)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_session_factory", None)
    from fairline.api.main import app

    with TestClient(app) as c:
        yield c


def _stage(client):
    resp = client.post("/demo/start")
    assert resp.status_code == 200
    run_id = re.search(r'name="run_id" value="([^"]+)"', resp.text).group(1)
    ids = re.findall(r'name="approved" value="([^"]+)"', resp.text)
    return run_id, ids


def test_the_page_renders(client):
    resp = client.get("/demo")
    assert resp.status_code == 200
    assert "The approval gate" in resp.text


def test_the_fixture_states_no_figure_it_did_not_compute(client):
    """The honesty invariant, and the one a future edit is most likely to break.

    seed.py set this rule: supply what a vendor or the model would have said,
    never a number the app derives. A probability or an edge appearing in
    DEMO_SELECTIONS would be exactly that.
    """
    from fairline.demo import DEMO_SELECTIONS

    derived = {
        "sharp_probability",
        "sim_probability",
        "blended_probability",
        "implied_probability",
        "edge_pct",
        "ev_pct",
        "best_price",
        "best_book",
    }
    for sel in DEMO_SELECTIONS:
        assert derived.isdisjoint(sel.keys()), sel


def test_the_edge_floor_drops_a_selection_the_model_asked_for(client):
    from fairline.demo import DEMO_SELECTIONS, priced_selections

    kept, dropped = priced_selections()
    assert len(DEMO_SELECTIONS) == 3
    assert len(kept) == 2
    assert len(dropped) == 1
    # Not merely thin: the best retail price implies more than the no-vig line.
    assert dropped[0]["selection"] == "Seattle Seahawks"


def test_the_refused_selection_is_shown_with_its_reason(client):
    resp = client.get("/demo")
    assert "The one it refused" in resp.text
    assert "Seattle Seahawks" in resp.text
    assert "build_candidates" in resp.text


def test_every_edge_on_the_page_matches_the_pricing_path(client):
    """Catches a template that formats a figure differently from the source."""
    from fairline.demo import priced_selections

    kept, _ = priced_selections()
    shown = re.findall(r'<td class="num pos" data-label="Edge">([^<]+)</td>', client.get("/demo").text)
    expected = [f"{c.edge_pct * 100:+.2f}%" for c in kept]
    assert shown == expected


def test_staging_pauses_at_the_interrupt(client):
    from fairline.demo import _runs

    run_id, ids = _stage(client)
    assert len(ids) == 2
    graph = _runs[run_id]
    snapshot = graph.get_state({"configurable": {"thread_id": run_id}})
    assert snapshot.next == ("hitl_review",)


def test_resuming_records_only_what_was_ticked(client):
    run_id, ids = _stage(client)
    resp = client.post("/demo/resume", data={"run_id": run_id, "approved": ids[:1]})
    assert resp.status_code == 200
    assert "received 1 pick" in resp.text


def test_declining_everything_records_nothing(client):
    run_id, _ = _stage(client)
    resp = client.post("/demo/resume", data={"run_id": run_id})
    assert resp.status_code == 200
    assert "nothing approved" in resp.text


def test_an_id_that_was_never_surfaced_is_dropped_not_fatal(client):
    run_id, _ = _stage(client)
    resp = client.post("/demo/resume", data={"run_id": run_id, "approved": ["not-a-pick-id"]})
    assert resp.status_code == 200
    assert "none of the ticked ids matched" in resp.text


def test_an_unknown_run_is_a_404_not_a_500(client):
    """MemorySaver holds the pause, so an evicted or restarted run has to say so."""
    resp = client.post("/demo/resume", data={"run_id": "demo-nope", "approved": []})
    assert resp.status_code == 404


def test_a_consumed_run_cannot_be_replayed(client):
    run_id, ids = _stage(client)
    assert client.post("/demo/resume", data={"run_id": run_id, "approved": ids}).status_code == 200
    assert client.post("/demo/resume", data={"run_id": run_id, "approved": ids}).status_code == 404


def test_approving_writes_no_rows(client):
    """What keeps a visitor's click out of the graded record on /record."""
    run_id, ids = _stage(client)
    resp = client.post("/demo/resume", data={"run_id": run_id, "approved": ids})
    assert resp.status_code == 200
    assert "Nothing was written" in resp.text


@pytest.mark.asyncio
async def test_the_branch_that_claim_rests_on(client):
    """validate_agent with no session factory has to be a no-op, not a crash.

    The demo graph binds the node bare so this branch is the one it takes. If
    the function ever grew a write before its factory check, the page above
    would keep saying nothing was written while rows appeared.
    """
    from datetime import datetime, timezone

    from fairline.agents.validate import validate_agent
    from fairline.demo import priced_selections
    from fairline.state import ApprovedPick

    kept, _ = priced_selections()
    approved = [
        ApprovedPick(pick=kept[0], approved_at=datetime.now(timezone.utc), user_id="demo")
    ]
    assert await validate_agent({"approved_picks": approved, "run_id": "x"}) == {}


def test_staged_runs_are_bounded(client):
    from fairline.demo import _MAX_LIVE_RUNS, _runs

    for _ in range(_MAX_LIVE_RUNS + 5):
        client.post("/demo/start")
    assert len(_runs) <= _MAX_LIVE_RUNS


def test_the_run_id_is_server_minted(client):
    """A client-supplied thread id addresses state the visitor was never shown."""
    run_id, _ = _stage(client)
    assert run_id.startswith("demo-")
    resp = client.post("/demo/start", data={"run_id": "attacker-chosen"})
    assert "attacker-chosen" not in resp.text
