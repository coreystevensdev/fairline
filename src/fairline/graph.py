"""Fairline LangGraph state machine.

Topology:
  odds_agent
      |
      v (error?) --> END
      |
      +--> weather_agent --+
      +--> injury_agent ---+
      +--> stats_agent  ---+--> trends_agent
      +--> signal_agent ---+
                            |
                            v
                        sim_agent
                            |
                            v
                        pick_agent <--> pick_tools  (one model turn per step)
                            |
                            v
  [HITL interrupt -- user reviews candidates in UI]
      |
      v (approved picks injected via graph.invoke resume)
  validate_agent
      |
      END

weather/injury/stats/signal run in parallel via LangGraph's Send() API,
none of them depend on each other's output. The HITL interrupt uses
LangGraph's interrupt() primitive. The graph is compiled with a
checkpointer, which defaults to MemorySaver because no caller passes one
and langgraph-checkpoint-postgres is not a dependency. That is enough for
the pause to survive across HTTP requests in one process, and not enough
for it to survive a restart.
"""

from __future__ import annotations

from functools import partial

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph
from langgraph.types import Send, interrupt

from fairline.agents.odds import odds_agent
from fairline.agents.pick import pick_agent
from fairline.agents.pick_tools import pick_tools
from fairline.agents.signal import signal_agent
from fairline.agents.stats import stats_agent
from fairline.agents.validate import validate_agent
from fairline.state import (
    ApprovedPick,
    BetSlip,
    FairLine,
    FairlineState,
    GameSnapshot,
    PickCandidate,
    SimLine,
)
from fairline.injuries import injury_agent
from fairline.sim import sim_agent
from fairline.weather import weather_agent
from fairline.trends import trends_agent


# Every model that crosses a checkpoint. Enumerated by round-tripping a full
# state through the permissive serializer and reading back the types it said it
# would have to allow, rather than by reasoning about the state definition.
# Nested models (BookmakerOdds, MarketOdds, Outcome) are absent on purpose:
# GameSnapshot serializes as one blob and carries them.
#
# The warning understates this. Under LANGGRAPH_STRICT_MSGPACK a blocked type
# does not raise, it deserializes to a plain dict, so the resume path would fail
# as "'dict' object has no attribute 'pick_id'" inside _hitl_review and look
# like a logic bug rather than a serialization one. langgraph is pinned
# >=1.0.10,<2 and strict mode is announced for a future version, so an allowlist
# that is merely nearly complete is worse than none: today's types warn, and a
# missing one would silently become a dict.
_CHECKPOINTED_MODELS = (
    ApprovedPick,
    BetSlip,  # declared in FairlineState, populated by nothing yet; cheap to allow
    FairLine,
    GameSnapshot,
    PickCandidate,
    SimLine,
)


def checkpoint_serde() -> JsonPlusSerializer:
    """A serializer that admits this app's state models and nothing else.

    Classes rather than ("module", "name") pairs because the allowlist accepts
    either, and a class entry follows a rename.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=list(_CHECKPOINTED_MODELS))


async def _hitl_review(state: FairlineState) -> dict:
    """HITL checkpoint: pause graph, surface candidates to the user for approval.

    Both calls take config={"configurable": {"thread_id": run_id}}; thread_id at
    the top level is silently not a thread id and the resume finds no state.

    interrupt() hands back the approved pick_ids as a bare list, so resume is
    Command(resume=["pick-1", "pick-2"]) and not a dict keyed on approved_picks.
    Ids that do not match a surfaced candidate are dropped rather than raising,
    which is what makes a stale client safe rather than fatal.
    """
    candidates = state.get("candidates", [])
    if not candidates:
        return {"approved_picks": []}

    approved_ids: list[str] = interrupt(
        {
            "action": "review_picks",
            "candidates": [c.model_dump() for c in candidates],
        }
    )

    from datetime import datetime, timezone

    cand_map = {c.pick_id: c for c in candidates}
    approved_picks = [
        ApprovedPick(
            pick=cand_map[pid],
            approved_at=datetime.now(timezone.utc),
            user_id=state.get("user_id", "anonymous"),
        )
        for pid in approved_ids
        if pid in cand_map
    ]
    return {"approved_picks": approved_picks}


def _route_after_odds(state: FairlineState):
    """Fan out to four independent research nodes, or short-circuit to END on error.

    None of weather/injury/stats/signal depend on each other's output, they
    only read `games`/`sport` from odds_agent, so running them as parallel
    Send() targets instead of a sequential chain cuts wall-clock latency with
    no change in what each node produces.
    """
    if state.get("error"):
        return END
    return [
        Send("weather_agent", state),
        Send("injury_agent", state),
        Send("stats_agent", state),
        Send("signal_agent", state),
    ]


def _route_after_pick_agent(state: FairlineState) -> str:
    if state.get("error") or not state.get("pick_messages"):
        return "hitl_review"
    return "pick_tools"


def _route_after_pick_tools(state: FairlineState) -> str:
    # an accepted submit appends nothing, so the transcript still ends on Claude's turn
    return "pick_agent" if state["pick_messages"][-1]["role"] == "user" else "hitl_review"


def build_graph(client: httpx.AsyncClient, session_factory=None, checkpointer=None) -> StateGraph:
    """Compile and return the Fairline LangGraph.

    Pass a shared httpx.AsyncClient so nodes that make HTTP calls share a pool.
    Pass session_factory for validate_agent to write picks to the DB.
    Pass a checkpointer for HITL persistence; defaults to MemorySaver. Durable
    checkpoints would need langgraph-checkpoint-postgres, which is not installed.
    """
    g = StateGraph(FairlineState)

    g.add_node("odds_agent", partial(odds_agent, client=client))
    g.add_node("weather_agent", partial(weather_agent, client=client))
    g.add_node("injury_agent", partial(injury_agent, client=client))
    g.add_node("stats_agent", partial(stats_agent, client=client))
    g.add_node("signal_agent", partial(signal_agent, session_factory=session_factory))
    g.add_node("sim_agent", partial(sim_agent, session_factory=session_factory))
    g.add_node("trends_agent", partial(trends_agent, session_factory=session_factory))
    g.add_node("pick_agent", partial(pick_agent, session_factory=session_factory))
    g.add_node("pick_tools", partial(pick_tools, session_factory=session_factory))
    g.add_node("hitl_review", _hitl_review)
    g.add_node("validate_agent", partial(validate_agent, session_factory=session_factory))

    g.set_entry_point("odds_agent")
    g.add_conditional_edges("odds_agent", _route_after_odds)
    g.add_edge("weather_agent", "trends_agent")
    g.add_edge("injury_agent", "trends_agent")
    g.add_edge("stats_agent", "trends_agent")
    g.add_edge("signal_agent", "trends_agent")
    g.add_edge("trends_agent", "sim_agent")
    g.add_edge("sim_agent", "pick_agent")
    g.add_conditional_edges("pick_agent", _route_after_pick_agent, ["pick_tools", "hitl_review"])
    g.add_conditional_edges("pick_tools", _route_after_pick_tools, ["pick_agent", "hitl_review"])
    g.add_edge("hitl_review", "validate_agent")
    g.add_edge("validate_agent", END)

    cp = checkpointer or MemorySaver(serde=checkpoint_serde())
    return g.compile(checkpointer=cp)
