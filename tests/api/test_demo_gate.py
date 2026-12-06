"""The public approval gate at /demo.

Two things are worth pinning here. The gate has to actually pause, because a
page that only looks like a human-in-the-loop step is the thing this repo claims
not to be. And the figures on it have to come from the production pricing path,
because a fixed number presented as a computed one is a claim about the maths.
"""

from __future__ import annotations

import json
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
    never a number the app derives. A probability or an edge in a submitted
    pick would be exactly that.
    """
    from fairline.demo import load_recording, submitted_picks

    picks = submitted_picks(load_recording())
    assert picks
    for pick in picks:
        assert set(pick) == {"game_id", "market", "side", "confidence", "rationale", "risk_flags"}


def _pick(game_id, side, rationale):
    return {
        "game_id": game_id,
        "market": "h2h",
        "side": side,
        "confidence": "low",
        "rationale": rationale,
        "risk_flags": [],
    }


BUFFALO = _pick("demo-nfl-kc-buf", "Buffalo Bills", "FanDuel is slow on the Bills.")
DALLAS = _pick("demo-nfl-dal-phi", "Dallas Cowboys", "DraftKings is paying +135 on a coin flip.")
SEATTLE = _pick("demo-nfl-sea-sf", "Seattle Seahawks", "Seattle off a bye and the price looks generous.")


def _recording(attempt=1, error=None, picks=None):
    picks = [BUFFALO, DALLAS, SEATTLE] if picks is None else picks
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "brief"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "price_check", "input": {"game_id": "demo-nfl-kc-buf"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "side Buffalo", "is_error": False}],
        },
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t2", "name": "submit_picks", "input": {"picks": picks}}],
        },
    ]
    return {
        "recorded_at": "2026-12-05T18:05:03+00:00",
        "model": "test-model",
        "attempt": attempt,
        "fingerprint": "x",
        "tool_names": ["price_check", "submit_picks"],
        "sim_lines": [],
        "messages": messages,
        "error": error,
        "cost_usd": 0.05,
    }


@pytest.fixture
def write_recording(tmp_path, monkeypatch):
    from fairline import demo

    def write(**kwargs):
        path = tmp_path / "rec.json"
        path.write_text(json.dumps(_recording(**kwargs)))
        monkeypatch.setattr(demo, "RECORDING_PATH", path)

    return write


def test_the_edge_floor_drops_a_selection_the_model_asked_for(client, write_recording):
    from fairline.demo import load_recording, priced_recording, submitted_picks

    write_recording()
    rec = load_recording()
    kept, dropped = priced_recording(rec)
    assert len(submitted_picks(rec)) == 3
    assert len(kept) == 2
    assert len(dropped) == 1
    # Not merely thin: the best retail price implies more than the no-vig line.
    assert dropped[0]["side"] == "Seattle Seahawks"
    assert dropped[0]["reason"] == "under_floor"


def test_a_pick_no_retail_book_prices_at_the_sharp_point_says_so(write_recording):
    from fairline.demo import demo_games, load_recording, priced_recording

    write_recording(picks=[DALLAS])
    games = demo_games()
    dal = next(g for g in games if g.game_id == "demo-nfl-dal-phi")
    dal.bookmakers = [b for b in dal.bookmakers if b.key == "pinnacle"]
    kept, dropped = priced_recording(load_recording(), games)
    assert kept == []
    assert [d["reason"] for d in dropped] == ["no_price"]


def test_a_failed_run_submits_nothing(write_recording):
    from fairline.demo import load_recording, priced_recording, submitted_picks

    write_recording(error="reached the turn limit")
    failed = load_recording()
    assert submitted_picks(failed) == []
    assert priced_recording(failed) == ([], [])


def test_the_refused_selection_is_shown_with_its_reason(client, write_recording):
    write_recording()
    resp = client.get("/demo")
    assert "The one it refused" in resp.text
    assert "Seattle Seahawks" in resp.text
    assert "Seattle off a bye and the price looks generous." in resp.text
    assert "under the 2%" in resp.text


def test_the_page_names_the_missing_retail_price(client, write_recording, monkeypatch):
    from fairline import demo

    write_recording(picks=[DALLAS])
    games = demo.demo_games()
    dal = next(g for g in games if g.game_id == "demo-nfl-dal-phi")
    dal.bookmakers = [b for b in dal.bookmakers if b.key == "pinnacle"]
    monkeypatch.setattr(demo, "demo_games", lambda anchor=None: games)
    resp = client.get("/demo")
    assert "No retail book" in resp.text
    assert "under the 2%" not in resp.text


def test_a_failed_recording_says_it_priced_nothing(client, write_recording):
    write_recording(picks=[], error="reached the 6-turn limit")
    text = client.get("/demo").text
    assert "reached the 6-turn limit" in text
    assert "Nothing was dropped" not in text


def test_a_recording_that_passed_on_the_slate_says_so(client, write_recording):
    write_recording(picks=[])
    text = client.get("/demo").text
    assert "passed on the slate" in text
    assert "Nothing was dropped" not in text
    assert "ended without an accepted" not in text


def test_the_page_says_when_nothing_was_dropped(client, write_recording):
    write_recording(picks=[BUFFALO, DALLAS])
    resp = client.get("/demo")
    assert "Nothing was dropped" in resp.text
    assert "it refused" not in resp.text


def test_the_page_shows_the_trail(client, write_recording):
    from fairline.agents.pick_tools import pick_trail
    from fairline.demo import load_recording

    write_recording()
    trail = pick_trail(load_recording()["messages"])
    assert trail
    details = re.findall(r"<details>(.*?)</details>", client.get("/demo").text, re.S)
    assert len(details) == len(trail)
    for step, block in zip(trail, details):
        assert f"<code>{step['tool']}</code>" in block


def test_a_refused_submit_reads_as_prose_not_json(client, monkeypatch):
    from fairline import demo

    rec = _recording(picks=[BUFFALO])
    draft = {**BUFFALO, "rationale": "FanDuel's +140 lags \u2014 a 99.9 pp gap.", "risk_flags": ["Bills on short rest"]}
    rec["messages"][-1:-1] = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t0", "name": "submit_picks", "input": {"picks": [draft]}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "pick 1: cites 99.9 pp", "is_error": True}],
        },
    ]
    monkeypatch.setattr(demo, "load_recording", lambda: rec)

    html = client.get("/demo").text
    assert "<code>submit_picks</code> Buffalo Bills (refused)</summary>" in html
    assert "pick 1: cites 99.9 pp" in html
    assert "FanDuel&#39;s +140 lags \u2014 a 99.9 pp gap." in html
    assert "Flagged: Bills on short rest" in html
    assert "\\u2014" not in html


def test_the_page_labels_a_recorded_run_and_its_attempt(client, write_recording):
    write_recording()
    page = client.get("/demo").text
    assert "Recorded run" in page
    assert "attempt" not in page
    write_recording(attempt=2)
    assert "attempt 2" in client.get("/demo").text


def test_every_edge_on_the_page_matches_the_pricing_path(client):
    """Catches a template that formats a figure differently from the source."""
    from fairline.demo import load_recording, priced_recording

    kept, _ = priced_recording(load_recording())
    shown = re.findall(r'<td class="num pos" data-label="Edge">([^<]+)</td>', client.get("/demo").text)
    expected = [f"{c.edge_pct * 100:+.2f}%" for c in kept]
    assert shown == expected


def test_staging_pauses_at_the_interrupt(client):
    from fairline.demo import _runs, load_recording, priced_recording

    kept, _ = priced_recording(load_recording())
    run_id, ids = _stage(client)
    assert kept
    assert len(ids) == len(kept)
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
    from fairline.demo import load_recording, priced_recording
    from fairline.state import ApprovedPick

    kept, _ = priced_recording(load_recording())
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
