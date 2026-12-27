"""The run lifecycle: start, poll, approve.

These three endpoints were the last uncovered block in api/routes.py, because
each one calls into the compiled LangGraph and the existing tests stop at the
ownership check before any graph interaction. A fake graph object is enough:
start_run needs ainvoke, get_run needs aget_state, approve_picks needs both.
The two tests about a real pause use a real graph, since a fake would claim to
be paused whether or not LangGraph agrees.

The branches that matter here are the failure ones. A graph that raises has to
leave the registry in a state the UI can poll, and the message it leaves has to
be the generic one rather than the exception text, since the caller is not
entitled to a stack trace.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import HTTPException
from langgraph.errors import GraphInterrupt

import fairline.api.main  # noqa: F401 -- defines get_graph before routes imports it
import fairline.db.session as db_session
from fairline import demo, runs
from fairline.api import routes
from fairline.agents.pick_tools import pick_trail
from fairline.api.auth import Principal
from fairline.graph import build_graph

from tests.agents.test_pick_tools import PRICED, _state

ALICE = Principal(user_id="alice", is_pro=False)
MALLORY = Principal(user_id="mallory", is_pro=False)


@pytest.fixture(autouse=True)
def memory_registry(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_session_factory", None)
    runs._memory_runs.clear()
    yield
    runs._memory_runs.clear()


class _State:
    def __init__(self, values):
        self.values = values
        self.interrupts = ("waiting for review",)


class FakeGraph:
    """Records what it was asked to do so the tests can assert on the config,
    which is where the LangSmith run_name and metadata come from."""

    def __init__(self, result=None, raises=None, state=None):
        self._result = result if result is not None else {}
        self._raises = raises
        self._state = state
        self.invocations: list[tuple] = []

    async def ainvoke(self, payload, config=None):
        self.invocations.append((payload, config))
        if self._raises is not None:
            raise self._raises
        return self._result

    async def aget_state(self, config):
        if isinstance(self._state, Exception):
            raise self._state
        return _State(self._state or {})


def _use(monkeypatch, graph):
    monkeypatch.setattr(routes, "get_graph", lambda: graph)
    return graph


def _req(sport="americanfootball_nfl"):
    return routes.StartRunRequest(sport=sport, target_date="2026-01-15")


class TestStartRun:
    async def test_candidates_leave_the_run_awaiting_review(self, monkeypatch):
        _use(monkeypatch, FakeGraph(result={"candidates": [{"pick_id": "p1"}]}))

        resp = await routes.start_run(_req(), user=ALICE)

        assert resp.status == "awaiting_review"
        run = await runs.fetch_run(None, resp.run_id)
        assert run["status"] == "awaiting_review"
        assert run["user_id"] == "alice"

    async def test_no_candidates_completes(self, monkeypatch):
        """An empty slate is a finished run, not an error. Nothing to review."""
        _use(monkeypatch, FakeGraph(result={"candidates": []}))

        resp = await routes.start_run(_req(), user=ALICE)

        assert resp.status == "complete"
        assert (await runs.fetch_run(None, resp.run_id))["status"] == "complete"

    async def test_an_error_in_the_result_is_recorded_verbatim(self, monkeypatch):
        """This error came from the graph's own state, so it is ours to show:
        the agents write it for the operator to read."""
        _use(monkeypatch, FakeGraph(result={"error": "odds api returned 429"}))

        resp = await routes.start_run(_req(), user=ALICE)

        assert resp.status == "error"
        assert (await runs.fetch_run(None, resp.run_id))["error"] == "odds api returned 429"

    async def test_an_interrupt_is_awaiting_review_not_a_failure(self, monkeypatch):
        """GraphInterrupt is how the HITL pause arrives. Treating it as an
        exception would mark a healthy run failed and strand the candidates."""
        _use(monkeypatch, FakeGraph(raises=GraphInterrupt(())))

        resp = await routes.start_run(_req(), user=ALICE)

        assert resp.status == "awaiting_review"
        assert (await runs.fetch_run(None, resp.run_id))["status"] == "awaiting_review"

    async def test_an_unexpected_exception_does_not_leak_its_message(self, monkeypatch):
        """The recorded error is the generic line, not the exception text. A
        caller polling a failed run is not entitled to the internals, and the
        detail is in the server log instead."""
        _use(monkeypatch, FakeGraph(raises=RuntimeError("psycopg: password authentication failed for user 'fairline'")))

        resp = await routes.start_run(_req(), user=ALICE)

        assert resp.status == "error"
        recorded = (await runs.fetch_run(None, resp.run_id))["error"]
        assert recorded == "Run failed. See server logs."
        assert "password" not in recorded

    async def test_the_run_is_registered_before_the_graph_is_invoked(self, monkeypatch):
        """Order matters: a graph that hangs or crashes still has to leave a row
        the UI can poll, so create_run comes first."""
        seen: list = []

        class _Checking(FakeGraph):
            async def ainvoke(self, payload, config=None):
                row = await runs.fetch_run(None, payload["run_id"])
                # copy the status out rather than keeping the row: the in-memory
                # registry hands back the live dict, so holding it would show
                # whatever update_run writes after this returns
                seen.append(None if row is None else row["status"])
                return {"candidates": []}

        _use(monkeypatch, _Checking())

        await routes.start_run(_req(), user=ALICE)

        assert seen == ["running"]

    async def test_the_config_carries_the_tracing_metadata(self, monkeypatch):
        """run_name and metadata are what make a LangSmith trace findable by
        sport and date rather than by uuid alone."""
        graph = _use(monkeypatch, FakeGraph(result={"candidates": []}))

        resp = await routes.start_run(_req(), user=ALICE)

        _payload, config = graph.invocations[0]
        assert config["configurable"]["thread_id"] == resp.run_id
        assert config["run_name"] == "picks/americanfootball_nfl/2026-01-15"
        assert config["metadata"]["user_id"] == "alice"
        assert config["metadata"]["target_date"] == "2026-01-15"


class TestGetRun:
    async def test_graph_state_is_serialised_into_the_response(self, monkeypatch):
        from fairline.state import PickCandidate

        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "awaiting_review")
        cand = PickCandidate(
            pick_id="p1", game_id="g1", sport="americanfootball_nfl",
            home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
            commence_time="2026-01-15T20:00:00Z", market="spreads",
            selection="Kansas City Chiefs -3.5", best_book="draftkings",
            best_price=-110, sharp_probability=0.56, sim_probability=None,
            blended_probability=0.56, implied_probability=0.52, edge_pct=0.04,
            ev_pct=0.05, confidence="medium", rationale="sharp moved",
            source="pick_agent", risk_flags=[], approved=False,
        )
        _use(monkeypatch, FakeGraph(state={"candidates": [cand], "error": None}))

        resp = await routes.get_run("r1", user=ALICE)

        assert resp.status == "awaiting_review"
        # pydantic candidates come back as dicts, not model objects
        assert resp.candidates[0]["pick_id"] == "p1"

    async def test_plain_dicts_in_state_pass_through(self, monkeypatch):
        """Checkpointed state can hold either, depending on the serde in play, so
        the hasattr(model_dump) branch has to handle both."""
        await runs.create_run(None, "r1", "alice")
        _use(monkeypatch, FakeGraph(state={"approved_picks": [{"pick_id": "p9"}]}))

        resp = await routes.get_run("r1", user=ALICE)

        assert resp.approved_picks == [{"pick_id": "p9"}]

    async def test_the_run_trail_comes_from_the_transcript(self, monkeypatch):
        await runs.create_run(None, "r1", "alice")
        transcript = _state(PRICED)["pick_messages"]
        _use(monkeypatch, FakeGraph(state={"pick_messages": transcript}))

        resp = await routes.get_run("r1", user=ALICE)

        assert resp.trail == pick_trail(transcript)
        assert len(resp.trail) == 1

    async def test_the_raw_transcript_is_never_returned(self, monkeypatch):
        await runs.create_run(None, "r1", "alice")
        transcript = _state(PRICED)["pick_messages"]
        _use(monkeypatch, FakeGraph(state={"pick_messages": transcript}))

        resp = await routes.get_run("r1", user=ALICE)

        assert "pick_messages" not in resp.model_dump()
        assert transcript[0]["content"] not in resp.model_dump_json()

    async def test_an_unreachable_checkpointer_falls_back_to_the_registry(self, monkeypatch):
        """The registry row is the durable record; graph state is a cache that
        can be gone. Losing it should degrade the response, not fail it."""
        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "error", error="odds api returned 429")
        _use(monkeypatch, FakeGraph(state=RuntimeError("checkpointer is gone")))

        resp = await routes.get_run("r1", user=ALICE)

        assert resp.status == "error"
        assert resp.error == "odds api returned 429"
        assert resp.candidates == []
        assert resp.trail == []

    async def test_a_crash_the_graph_never_recorded_still_has_its_reason(self, monkeypatch):
        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "error", error="Run failed. See server logs.")
        _use(monkeypatch, FakeGraph(state={"error": None}))

        resp = await routes.get_run("r1", user=ALICE)

        assert resp.error == "Run failed. See server logs."


class TestApprovePicks:
    async def test_approving_resumes_the_graph_and_completes_the_run(self, monkeypatch):
        from langgraph.types import Command

        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "awaiting_review")
        graph = _use(monkeypatch, FakeGraph(result={"approved_picks": [{"pick_id": "p1"}]}))

        resp = await routes.approve_picks(
            "r1", routes.ApprovePicksRequest(approved_pick_ids=["p1"]), user=ALICE
        )

        assert resp.status == "complete"
        assert resp.approved_picks == [{"pick_id": "p1"}]
        assert (await runs.fetch_run(None, "r1"))["status"] == "complete"
        payload, _config = graph.invocations[0]
        assert isinstance(payload, Command)
        assert payload.resume == ["p1"]

    async def test_a_real_pause_is_resumed_with_the_approved_pick(self, monkeypatch):
        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "awaiting_review")
        first, *_ = await demo.start_run("r1")
        _use(monkeypatch, demo._runs.pop("r1"))

        resp = await routes.approve_picks(
            "r1", routes.ApprovePicksRequest(approved_pick_ids=[first["pick_id"]]), user=ALICE
        )

        assert [p["pick"]["pick_id"] for p in resp.approved_picks] == [first["pick_id"]]

    async def test_a_pause_lost_in_a_restart_does_not_start_a_new_run(self, monkeypatch, respx_mock):
        """The row is in Postgres and the pause is in memory, so a restart keeps
        one and loses the other. LangGraph answers a resume with no pause by
        starting from the top, which bought new odds and new Claude calls, dropped
        the approval and reported success."""
        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "awaiting_review")
        async with httpx.AsyncClient() as client:
            _use(monkeypatch, build_graph(client))
            with pytest.raises(HTTPException) as exc:
                await routes.approve_picks(
                    "r1", routes.ApprovePicksRequest(approved_pick_ids=["p1"]), user=ALICE
                )
            polled = await routes.get_run("r1", user=ALICE)

        assert exc.value.status_code == 410
        assert (polled.status, polled.error) == ("error", exc.value.detail)
        assert respx_mock.calls.call_count == 0

    async def test_a_run_not_awaiting_review_is_409(self, monkeypatch):
        """The claim is a conditional update, so a second approve on an
        already-processing run loses the race and says so rather than resuming
        the graph twice."""
        await runs.create_run(None, "r1", "alice")  # status "running"
        graph = _use(monkeypatch, FakeGraph(result={}))

        with pytest.raises(HTTPException) as exc:
            await routes.approve_picks(
                "r1", routes.ApprovePicksRequest(approved_pick_ids=["p1"]), user=ALICE
            )

        assert exc.value.status_code == 409
        assert graph.invocations == [], "claimed nothing but invoked the graph anyway"

    async def test_a_failed_resume_marks_the_run_error_and_raises_500(self, monkeypatch):
        """The run must not be left on "processing" forever: the claim moved it
        off awaiting_review, so a failure has to move it somewhere terminal."""
        await runs.create_run(None, "r1", "alice")
        await runs.update_run(None, "r1", "awaiting_review")
        _use(monkeypatch, FakeGraph(raises=RuntimeError("resume blew up: secret-token-abc")))

        with pytest.raises(HTTPException) as exc:
            await routes.approve_picks(
                "r1", routes.ApprovePicksRequest(approved_pick_ids=["p1"]), user=ALICE
            )

        assert exc.value.status_code == 500
        run = await runs.fetch_run(None, "r1")
        assert run["status"] == "error"
        assert run["error"] == "Approval failed. See server logs."
        assert "secret-token" not in run["error"]
