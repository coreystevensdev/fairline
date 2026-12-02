"""Happy paths and failure modes for the read endpoints.

api/routes.py sat at 52.7% statement coverage with 111 uncovered lines, because
the existing suite tests who may call these endpoints and not what they return.
Even /health had never been executed. These call the endpoint functions directly
against an in-memory database, the same shape as test_routes_authz.py, so there
is no HTTP layer or dependency override to reason about. The cost of that choice
is that FastAPI never resolves the Query() defaults, so limit and last_n have to
be passed explicitly or they arrive as Query objects and slice indexing fails.

Each endpoint has the same 503 shape when no DATABASE_URL is configured, and
that branch is worth pinning on all of them: the alternative is a 500 from a
RuntimeError, which reads as a bug rather than a deployment gap.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import fairline.api.main  # noqa: F401 -- defines get_graph before routes imports it
import fairline.db.session as db_session
from fairline.api import routes
from fairline.api.auth import Principal
from fairline.db.models import Base, GameResult, Pick, SteamCandidate

ALICE = Principal(user_id="alice", is_pro=False)
BOB = Principal(user_id="bob", is_pro=False)
NOW = datetime(2026, 1, 15, 17, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def no_database(monkeypatch):
    """Default to no DATABASE_URL so the 503 path is the one under test unless a
    test opts into a database."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_session_factory", None)


@pytest.fixture
async def db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(routes, "get_session_factory", lambda: factory)
    yield factory
    await engine.dispose()


def _pick(pick_id: str, user_id: str = "alice", approved_at: datetime | None = None) -> Pick:
    return Pick(
        id=pick_id, user_id=user_id, run_id="run-1", game_id="game-1",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
        commence_time=NOW + timedelta(hours=2), market="spreads",
        selection="Kansas City Chiefs -3.5", book="draftkings", price=-110,
        sharp_probability=0.56, blended_probability=0.56, edge_pct=0.04,
        ev_pct=0.05, confidence="medium", rationale="sharp moved",
        approved_at=approved_at or NOW,
    )


def _candidate(cand_id: str, status: str = "pending", created_at: datetime | None = None):
    return SteamCandidate(
        id=cand_id, sport="americanfootball_nfl", game_id="game-1",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
        commence_time=NOW + timedelta(hours=2), market="spreads",
        selection="Kansas City Chiefs -3.5", book="draftkings", price=-110,
        sharp_probability=0.58, implied_probability=0.52, edge_pct=0.06,
        ev_pct=0.07, rationale="sharp moved", status=status,
        created_at=created_at or NOW,
    )


def _result(game_id: str, home_score: int, away_score: int, spread: float = -3.5):
    return GameResult(
        game_id=game_id, sport="americanfootball_nfl",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
        commence_time=NOW - timedelta(days=7), home_score=home_score,
        away_score=away_score, closing_spread_home=spread, closing_total=47.5,
    )


async def test_health_reports_status_and_version():
    """Never executed before. The deploy smoke test curls this, so the shape is
    load-bearing even though the body is one line."""
    assert await routes.health() == {"status": "ok", "version": "0.1.0"}


class TestNoDatabaseIsA503:
    """All five DB-backed endpoints, because a RuntimeError escaping as a 500
    would read as a bug rather than an unconfigured deployment."""

    async def test_picks(self):
        with pytest.raises(HTTPException) as exc:
            await routes.list_picks(user=ALICE, limit=50)
        assert exc.value.status_code == 503

    async def test_steam_list(self):
        with pytest.raises(HTTPException) as exc:
            await routes.list_steam_candidates(user=ALICE)
        assert exc.value.status_code == 503

    async def test_steam_approve(self):
        with pytest.raises(HTTPException) as exc:
            await routes.approve_steam("cand-1", user=ALICE)
        assert exc.value.status_code == 503

    async def test_steam_reject(self):
        with pytest.raises(HTTPException) as exc:
            await routes.reject_steam("cand-1", user=ALICE)
        assert exc.value.status_code == 503

    async def test_trends(self):
        with pytest.raises(HTTPException) as exc:
            await routes.team_trends(team="Kansas City Chiefs", last_n=10, user=ALICE)
        assert exc.value.status_code == 503


class TestListPicks:
    async def test_returns_only_the_callers_picks(self, db):
        """Identity comes from the principal, so Bob's picks must not appear in
        Alice's list even though both rows sit in the same table."""
        async with db() as session:
            session.add(_pick("p-alice", "alice"))
            session.add(_pick("p-bob", "bob"))
            await session.commit()

        mine = await routes.list_picks(user=ALICE, limit=50)

        assert [p.id for p in mine] == ["p-alice"]

    async def test_newest_approval_first(self, db):
        async with db() as session:
            session.add(_pick("old", approved_at=NOW - timedelta(hours=3)))
            session.add(_pick("new", approved_at=NOW))
            session.add(_pick("middle", approved_at=NOW - timedelta(hours=1)))
            await session.commit()

        assert [p.id for p in await routes.list_picks(user=ALICE, limit=50)] == ["new", "middle", "old"]

    async def test_limit_truncates_from_the_newest_end(self, db):
        async with db() as session:
            for i in range(5):
                session.add(_pick(f"p{i}", approved_at=NOW - timedelta(hours=i)))
            await session.commit()

        assert [p.id for p in await routes.list_picks(user=ALICE, limit=2)] == ["p0", "p1"]

    async def test_no_picks_is_an_empty_list_not_a_404(self, db):
        assert await routes.list_picks(user=ALICE, limit=50) == []


class TestListSteamCandidates:
    async def test_only_pending_candidates_are_listed(self, db):
        """The queue is for review. An approved or rejected candidate reappearing
        would invite a second decision on a resolved row."""
        async with db() as session:
            session.add(_candidate("pending-1", "pending"))
            session.add(_candidate("approved-1", "approved"))
            session.add(_candidate("rejected-1", "rejected"))
            await session.commit()

        listed = await routes.list_steam_candidates(user=ALICE)

        assert [c.id for c in listed] == ["pending-1"]

    async def test_newest_first(self, db):
        async with db() as session:
            session.add(_candidate("older", created_at=NOW - timedelta(minutes=10)))
            session.add(_candidate("newer", created_at=NOW))
            await session.commit()

        listed = await routes.list_steam_candidates(user=ALICE)

        assert [c.id for c in listed] == ["newer", "older"]


class TestSteamDecisions:
    async def test_approving_writes_a_pick_and_returns_its_id(self, db):
        async with db() as session:
            session.add(_candidate("cand-1"))
            await session.commit()

        body = await routes.approve_steam("cand-1", user=ALICE)

        assert body["status"] == "approved"
        async with db() as session:
            pick = (await session.execute(select(Pick))).scalars().one()
        assert pick.id == body["pick_id"]
        assert pick.user_id == "alice"
        assert pick.source == "steam"

    async def test_approving_a_resolved_candidate_is_404(self, db):
        """Two reviewers, one queue. The second click must not mint a second
        Pick from a candidate that is already approved."""
        async with db() as session:
            session.add(_candidate("cand-1", "approved"))
            await session.commit()

        with pytest.raises(HTTPException) as exc:
            await routes.approve_steam("cand-1", user=ALICE)
        assert exc.value.status_code == 404

    async def test_approving_an_unknown_candidate_is_404(self, db):
        with pytest.raises(HTTPException) as exc:
            await routes.approve_steam("no-such-id", user=ALICE)
        assert exc.value.status_code == 404

    async def test_rejecting_marks_it_rejected(self, db):
        async with db() as session:
            session.add(_candidate("cand-1"))
            await session.commit()

        assert await routes.reject_steam("cand-1", user=ALICE) == {"status": "rejected"}
        async with db() as session:
            cand = (await session.execute(select(SteamCandidate))).scalars().one()
        assert cand.status == "rejected"

    async def test_rejecting_an_unknown_candidate_is_404(self, db):
        with pytest.raises(HTTPException) as exc:
            await routes.reject_steam("no-such-id", user=ALICE)
        assert exc.value.status_code == 404


class TestTeamTrends:
    async def test_a_team_with_no_recorded_games_is_404(self, db):
        """Not an empty record. A 0-0 response would read as "they have played
        and gone 0-0", which is a different claim from "nothing is stored"."""
        with pytest.raises(HTTPException) as exc:
            await routes.team_trends(team="Denver Broncos", last_n=10, user=ALICE)
        assert exc.value.status_code == 404

    async def test_records_are_computed_for_the_named_team(self, db):
        async with db() as session:
            session.add(_result("g1", 27, 20))  # KC wins by 7, covers -3.5
            session.add(_result("g2", 17, 20))  # KC loses outright
            await session.commit()

        body = await routes.team_trends(team="Kansas City Chiefs", last_n=10, user=ALICE)

        assert body["team"] == "Kansas City Chiefs"
        # W-L-T, ties counted explicitly rather than folded into losses
        assert body["su"] == "1-1-0"
        assert body["ats"] == "1-1-0"
        assert body["ou"] == "0-2-0"
        assert body["n"] == 2

    async def test_games_are_matched_on_either_side(self, db):
        """The query is an OR across home and away, so a team's away games have
        to count. Filtering on home only would silently halve every record."""
        async with db() as session:
            session.add(_result("g1", 27, 20))
            await session.commit()

        body = await routes.team_trends(team="Las Vegas Raiders", last_n=10, user=ALICE)

        assert body["n"] == 1
        assert body["su"] == "0-1-0"


async def test_start_run_rejects_an_unsupported_sport():
    """Raises before a run_id is minted or a graph is touched, so an unsupported
    sport leaves no registry row behind."""
    req = routes.StartRunRequest(sport="cricket_ipl")

    with pytest.raises(HTTPException) as exc:
        await routes.start_run(req, user=ALICE)

    assert exc.value.status_code == 422
    assert "cricket_ipl" in exc.value.detail
