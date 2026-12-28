"""The demo rows have to survive someone checking the arithmetic.

A graded record is the product's claim, so seeded figures are only worth
serving if they agree with the functions settle and grade actually use. These
tests recompute every derived number from the stored price and closing
probability rather than trusting the fixture table.
"""

import pytest
from sqlalchemy import select

from fairline.clv import _profit_units
from fairline.db.models import Pick, SteamCandidate
from fairline.seed import DEMO_USER_ID, seed_demo
from fairline.state import american_to_prob
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.db.models import Base


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_seed_writes_both_pages_worth_of_rows(session_factory):
    written = await seed_demo(session_factory)

    assert written["picks"] > 0
    assert written["candidates"] > 0

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()
        cands = (await s.execute(select(SteamCandidate))).scalars().all()

    assert len(picks) == written["picks"]
    assert len(cands) == written["candidates"]


@pytest.mark.asyncio
async def test_every_clv_equals_closing_minus_taken(session_factory):
    """CLV is closing_probability minus the implied probability of the price
    taken. If the seed drifts from that, the record page is lying."""
    await seed_demo(session_factory)

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()

    assert picks
    for p in picks:
        expected = p.closing_probability - american_to_prob(p.price)
        assert p.clv == pytest.approx(expected, abs=1e-9), (
            f"{p.selection}: stored clv {p.clv} but closing {p.closing_probability} "
            f"minus taken {american_to_prob(p.price)} is {expected}"
        )


@pytest.mark.asyncio
async def test_every_unit_figure_matches_the_grader(session_factory):
    await seed_demo(session_factory)

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()

    for p in picks:
        assert p.profit_units == pytest.approx(
            _profit_units(p.price, p.result), abs=1e-9
        )


@pytest.mark.asyncio
async def test_a_losing_pick_can_still_beat_the_close(session_factory):
    """The reason this product grades on CLV rather than win rate. If the
    fixture set ever loses this property it stops demonstrating the point."""
    await seed_demo(session_factory)

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()

    losers_beating_close = [p for p in picks if p.result == "loss" and p.clv > 0]
    assert losers_beating_close, (
        "no losing pick with positive CLV, the demo makes no argument"
    )


@pytest.mark.asyncio
async def test_seeding_twice_does_not_double_the_record(session_factory):
    first = await seed_demo(session_factory)
    second = await seed_demo(session_factory)

    assert second == {"picks": 0, "candidates": 0}

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()
    assert len(picks) == first["picks"]


@pytest.mark.asyncio
async def test_rows_are_attributable_to_the_demo_user(session_factory):
    """So a real deployment can tell sample data from its own and delete it."""
    await seed_demo(session_factory)

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()

    assert {p.user_id for p in picks} == {DEMO_USER_ID}


@pytest.mark.asyncio
async def test_more_than_one_agent_is_represented(session_factory):
    """The leaderboard compares agents, so one source would make it pointless."""
    await seed_demo(session_factory)

    async with session_factory() as s:
        picks = (await s.execute(select(Pick))).scalars().all()

    assert len({p.source for p in picks}) >= 3


async def test_seed_demo_is_idempotent_and_reset_rewrites(session_factory):
    first = await seed_demo(session_factory)
    assert first["picks"] > 0

    again = await seed_demo(session_factory)
    assert again == {"picks": 0, "candidates": 0}

    after_reset = await seed_demo(session_factory, reset=True)

    # reset has to delete before writing, or the demo pages double up every
    # time someone re-seeds.
    assert after_reset == first
    async with session_factory() as session:
        picks = (await session.execute(select(Pick))).scalars().all()
    assert len(picks) == first["picks"]


async def test_reset_leaves_a_real_candidate_in_the_queue(session_factory):
    await seed_demo(session_factory)
    async with session_factory() as session:
        session.add(SteamCandidate(
            id="7d0c1c8e-2f51-4a52-9d0e-0f6f0c1b2a34", sport="americanfootball_nfl",
            game_id="evt-1", home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
            market="spreads", selection="Kansas City Chiefs -3.0", book="fanduel", price=-110,
            sharp_probability=0.55, implied_probability=0.524, edge_pct=0.026, ev_pct=0.05,
            rationale="moved",
        ))
        await session.commit()

    written = await seed_demo(session_factory, reset=True)

    async with session_factory() as session:
        ids = (await session.execute(select(SteamCandidate.id))).scalars().all()
    assert "7d0c1c8e-2f51-4a52-9d0e-0f6f0c1b2a34" in ids
    assert len(ids) == written["candidates"] + 1


async def test_seed_demo_reuses_an_existing_user_and_run(session_factory):
    from fairline.db.models import Run, User
    from fairline.seed import DEMO_EMAIL, DEMO_RUN_ID

    async with session_factory() as session:
        session.add(User(id=DEMO_USER_ID, email=DEMO_EMAIL))
        session.add(Run(id=DEMO_RUN_ID, user_id=DEMO_USER_ID, status="complete"))
        await session.commit()

    written = await seed_demo(session_factory)

    # A part-built demo is the normal state after a failed seed. Adding a
    # second row on either primary key would fail the flush and lose the picks.
    assert written["picks"] > 0
    async with session_factory() as session:
        users = (await session.execute(select(User))).scalars().all()
        runs = (await session.execute(select(Run))).scalars().all()
    assert len(users) == 1
    assert len(runs) == 1
