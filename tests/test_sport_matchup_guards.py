"""The six guards that create_{mlb,nba,nhl}_matchup_candidates share.

All three modules were written against the NFL flow in fairline.matchup and
carry the same early exits in the same order. Branch coverage showed the same
six partial conditionals in each, so these are parametrised rather than written
out three times: the point of the file is that one shape covers all three, and a
divergence should show up as a failure here rather than as a quiet gap.

Two of the six change no return value. `if not fair_by_key: return 0` returns
what the loop would return anyway, and `if players_needed:` only skips a query,
so those two assert the work avoided instead.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.db.models import Base, MlbPlayerGame, NbaPlayerGame, NhlPlayerGame, SteamCandidate
from fairline.mlb_matchup import create_mlb_matchup_candidates
from fairline.nba_matchup import create_nba_matchup_candidates
from fairline.nhl_matchup import create_nhl_matchup_candidates
from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome

WHEN = datetime(2026, 7, 19, 17, 5, tzinfo=timezone.utc)


async def _fake_probable_pitchers(client, date):
    return []


class Sport:
    """Everything that differs between the three, so the tests can be shared."""

    def __init__(self, name, create, model, player, home, away, market, point, row, patch=None):
        self.name = name
        self.create = create
        self.model = model
        self.player = player
        self.home = home
        self.away = away
        self.market = market
        self.point = point
        self.row = row
        self.patch = patch


SPORTS = [
    Sport(
        "mlb", create_mlb_matchup_candidates, MlbPlayerGame,
        "Aaron Judge", "New York Yankees", "Boston Red Sox",
        "batter_hits", 0.5,
        lambda n: dict(hits=1, at_bats=4, opposing_pitcher="Brayan Bello", day_night="night"),
        patch=("fairline.mlb_matchup.fetch_probable_pitchers", _fake_probable_pitchers),
    ),
    Sport(
        "nba", create_nba_matchup_candidates, NbaPlayerGame,
        "LeBron James", "Los Angeles Lakers", "Boston Celtics",
        "player_points", 20.5,
        lambda n: dict(points=25, rebounds=8, assists=7, rest_days=2, position="Forward"),
    ),
    Sport(
        "nhl", create_nhl_matchup_candidates, NhlPlayerGame,
        "Connor McDavid", "Edmonton Oilers", "Calgary Flames",
        "player_points", 0.5,
        lambda n: dict(goals=1, assists=1, points=2, shots_on_goal=4,
                       opposing_goalie="Dustin Wolf", rest_days=2),
    ),
]
SPORT_IDS = [s.name for s in SPORTS]


@pytest.fixture
async def engine_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield engine, factory
    await engine.dispose()


def _outcome(side, price, player, point):
    return Outcome(name=side, price=price, point=point, description=player)


def _snapshot(sport, *, sharp_point=None, retail_point=None, player=None, extra_retail=None):
    """A sharp book and a retail book. Points default to matching, which is the
    only configuration that produces a candidate."""
    player = player or sport.player
    sharp_point = sport.point if sharp_point is None else sharp_point
    retail_point = sport.point if retail_point is None else retail_point
    retail_outcomes = [
        _outcome("Over", 150, player, retail_point),
        _outcome("Under", -200, player, retail_point),
    ]
    if extra_retail is not None:
        retail_outcomes += [
            _outcome("Over", 150, player, extra_retail),
            _outcome("Under", -200, player, extra_retail),
        ]
    return GameSnapshot(
        game_id="evt-1",
        sport=f"x_{sport.name}",
        home_team=sport.home,
        away_team=sport.away,
        commence_time=WHEN,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key=sport.market, outcomes=[
                    _outcome("Over", -110, player, sharp_point),
                    _outcome("Under", -110, player, sharp_point),
                ])
            ]),
            BookmakerOdds(key="fanduel", title="FD", markets=[
                MarketOdds(key=sport.market, outcomes=retail_outcomes)
            ]),
        ],
    )


async def _seed_history(factory, sport, n=10, player=None):
    async with factory() as session:
        for i in range(n):
            session.add(sport.model(
                season=2025,
                game_date=WHEN - timedelta(days=30 - i),
                player=player or sport.player,
                team=sport.home,
                opponent=sport.away,
                is_home=True,
                **sport.row(i),
            ))
        await session.commit()


def _apply(monkeypatch, sport):
    if sport.patch:
        monkeypatch.setattr(sport.patch[0], sport.patch[1])


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_no_sharp_price_returns_zero_without_opening_a_session(sport, monkeypatch):
    """Asserting the return value alone does not reach this guard: without it the
    loop finds nothing and still returns 0. What it buys is not opening a
    session, so that is the assertion."""
    _apply(monkeypatch, sport)
    opened = 0

    def _factory():
        nonlocal opened
        opened += 1
        raise AssertionError("opened a session with no sharp price to compare against")

    snapshot = _snapshot(sport)
    snapshot = snapshot.model_copy(update={
        "bookmakers": [b for b in snapshot.bookmakers if b.key != "pinnacle"]
    })

    assert await sport.create(_factory, snapshot, min_edge=0.03) == 0
    assert opened == 0


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_nothing_to_look_up_skips_the_history_query(sport, monkeypatch, engine_factory):
    """Retail hangs a point the sharp book does not price, so no pair is both
    priced and a known prop market. An empty IN () is valid SQL returning
    nothing, so this guard only saves a query and the test counts queries."""
    _apply(monkeypatch, sport)
    engine, factory = engine_factory
    await _seed_history(factory, sport)

    table = sport.model.__tablename__
    queries = 0

    def _count(conn, cursor, statement, *args, **kwargs):
        nonlocal queries
        low = statement.lower()
        if table in low and low.lstrip().startswith("select") and " in (" in low:
            queries += 1

    event.listen(engine.sync_engine, "before_cursor_execute", _count)
    try:
        created = await sport.create(
            factory, _snapshot(sport, retail_point=sport.point + 7), min_edge=0.03
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _count)

    assert created == 0
    assert queries == 0, "queried player history with nothing to look up"


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_the_history_query_does_run_when_a_pair_matches(sport, monkeypatch, engine_factory):
    """The control for the test above. Without it, asserting zero proves nothing:
    a probe that can never see the query would pass either way."""
    _apply(monkeypatch, sport)
    engine, factory = engine_factory
    await _seed_history(factory, sport)

    table = sport.model.__tablename__
    queries = 0

    def _count(conn, cursor, statement, *args, **kwargs):
        nonlocal queries
        low = statement.lower()
        if table in low and low.lstrip().startswith("select") and " in (" in low:
            queries += 1

    event.listen(engine.sync_engine, "before_cursor_execute", _count)
    try:
        await sport.create(factory, _snapshot(sport), min_edge=0.03)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _count)

    assert queries == 1


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_an_unpriced_retail_point_is_skipped(sport, monkeypatch, engine_factory):
    """The player is also priced at the matching point, so his history loads and
    the unpriced pair reaches this guard. Without that the no-history guard
    catches it first and masks the removal of this one."""
    _apply(monkeypatch, sport)
    engine, factory = engine_factory
    await _seed_history(factory, sport)

    await sport.create(
        factory, _snapshot(sport, extra_retail=sport.point + 7), min_edge=0.03
    )

    async with factory() as session:
        rows = (await session.execute(select(SteamCandidate))).scalars().all()
    unpriced = f"{sport.point + 7:g}"
    assert not [r for r in rows if r.selection.endswith(unpriced)]


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_a_player_with_no_history_is_skipped(sport, monkeypatch, engine_factory):
    """Both books price the prop, so the lookup hits, but there are no box scores
    to build splits from. Skipped rather than queued off a (0, 0)."""
    _apply(monkeypatch, sport)
    _engine, factory = engine_factory

    created = await sport.create(
        factory, _snapshot(sport, player="Nobody Onrecord"), min_edge=0.03
    )

    assert created == 0


@pytest.mark.parametrize("sport", SPORTS, ids=SPORT_IDS)
async def test_a_selection_already_pending_is_not_queued_twice(sport, monkeypatch, engine_factory):
    """Two runs over the same snapshot. The second must find the selection in the
    pending set and leave the queue alone, or a reviewer sees the same prop twice
    and the second row carries a stale price."""
    _apply(monkeypatch, sport)
    _engine, factory = engine_factory
    await _seed_history(factory, sport)

    first = await sport.create(factory, _snapshot(sport), min_edge=0.03)
    assert first == 1, "the fixture is meant to produce exactly one candidate"

    second = await sport.create(factory, _snapshot(sport), min_edge=0.03)

    assert second == 0
    async with factory() as session:
        rows = (await session.execute(select(SteamCandidate))).scalars().all()
    assert len(rows) == 1
