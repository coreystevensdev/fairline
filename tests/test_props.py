"""Tests for prop odds ingest and devig: fair lines and retail edges."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest
import respx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.clients.odds_api import fetch_event_props
from fairline.db.models import Base, Pick
from fairline.props import find_prop_edges, prop_fair_lines
from fairline.state import (
    BookmakerOdds,
    GameSnapshot,
    MarketOdds,
    Outcome,
    american_to_prob,
)

KICKOFF = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)
_ODDS_BASE = "https://api.the-odds-api.com/v4"


def _prop_outcome(
    side: str, price: int, player: str = "Patrick Mahomes", point: float = 275.5
) -> Outcome:
    return Outcome(name=side, price=price, point=point, description=player)


def _snapshot(retail_over=105, retail_under=-125, retail_point=275.5) -> GameSnapshot:
    return GameSnapshot(
        game_id="evt-1",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=KICKOFF,
        bookmakers=[
            BookmakerOdds(
                key="pinnacle",
                title="Pinnacle",
                markets=[
                    MarketOdds(
                        key="player_pass_yds",
                        outcomes=[
                            _prop_outcome("Over", -115),
                            _prop_outcome("Under", -105),
                        ],
                    )
                ],
            ),
            BookmakerOdds(
                key="draftkings",
                title="DraftKings",
                markets=[
                    MarketOdds(
                        key="player_pass_yds",
                        outcomes=[
                            _prop_outcome("Over", retail_over, point=retail_point),
                            _prop_outcome("Under", retail_under, point=retail_point),
                        ],
                    )
                ],
            ),
        ],
    )


def test_prop_fair_lines_devigs_the_sharp_pair():
    lines = prop_fair_lines(_snapshot())

    assert len(lines) == 1
    line = lines[0]
    assert line.player == "Patrick Mahomes"
    assert line.point == 275.5
    over_raw = american_to_prob(-115)
    under_raw = american_to_prob(-105)
    assert line.over_prob == pytest.approx(over_raw / (over_raw + under_raw))


def test_find_prop_edges_flags_stale_retail_over():
    # sharp fair over ~.511; DK Over +105 implies .488 -> ~2.3 points of edge
    edges = find_prop_edges(_snapshot(), min_edge=0.02)

    assert len(edges) == 1
    e = edges[0]
    assert e.side == "Over"
    assert e.book == "draftkings"
    assert e.price == 105
    assert e.edge_pct == pytest.approx(0.0230, abs=0.002)


def test_find_prop_edges_skips_mismatched_points():
    edges = find_prop_edges(_snapshot(retail_point=280.5), min_edge=0.0)
    assert edges == []


def test_find_prop_edges_reads_the_under_side_too():
    # cheap retail Under vs fair under prob ~.489
    edges = find_prop_edges(
        _snapshot(retail_over=-200, retail_under=125), min_edge=0.02
    )

    assert len(edges) == 1
    assert edges[0].side == "Under"


def test_no_sharp_book_means_no_lines():
    snap = _snapshot()
    snap = snap.model_copy(update={"bookmakers": snap.bookmakers[1:]})  # drop pinnacle
    assert prop_fair_lines(snap) == []
    assert find_prop_edges(snap) == []


@pytest.mark.asyncio
@respx.mock
async def test_fetch_event_props_hits_event_endpoint(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    event = {
        "id": "evt-1",
        "sport_key": "americanfootball_nfl",
        "commence_time": "2026-01-15T20:00:00Z",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {
                        "key": "player_pass_yds",
                        "outcomes": [
                            {
                                "name": "Over",
                                "price": -115,
                                "point": 275.5,
                                "description": "Patrick Mahomes",
                            },
                            {
                                "name": "Under",
                                "price": -105,
                                "point": 275.5,
                                "description": "Patrick Mahomes",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    route = respx.get(
        f"{_ODDS_BASE}/sports/americanfootball_nfl/events/evt-1/odds"
    ).mock(return_value=httpx.Response(200, json=event))
    async with httpx.AsyncClient() as client:
        snap = await fetch_event_props(client, "americanfootball_nfl", "evt-1")

    assert route.called
    assert snap is not None
    outcome = snap.bookmakers[0].markets[0].outcomes[0]
    assert outcome.description == "Patrick Mahomes"


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _prop_pick(
    pid="pp-1", selection="Patrick Mahomes Over 275.5", price=105, commence=None
) -> Pick:
    return Pick(
        id=pid,
        user_id="u1",
        run_id="matchup:1",
        sport="americanfootball_nfl",
        game_id="evt-1",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=commence or KICKOFF,
        market="player_pass_yds",
        selection=selection,
        book="draftkings",
        price=price,
        sharp_probability=0.51,
        blended_probability=0.51,
        edge_pct=0.03,
        ev_pct=0.04,
        confidence="medium",
        rationale="test",
        source="matchup",
        approved_at=KICKOFF - timedelta(hours=3),
    )


async def test_prop_settle_computes_clv_on_exact_point(session_factory):
    from fairline.props import settle_prop_picks

    async with session_factory() as session:
        session.add(_prop_pick())
        await session.commit()

    summary = await settle_prop_picks(
        [_snapshot()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    assert summary == {"settled": 1, "point_moved": 0, "missed": 0, "pending": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.closing_price == -115
    assert pick.closing_point == 275.5
    over_raw = american_to_prob(-115)
    under_raw = american_to_prob(-105)
    fair_over = over_raw / (over_raw + under_raw)
    assert pick.closing_probability == pytest.approx(fair_over)
    assert pick.clv == pytest.approx(fair_over - american_to_prob(105))


async def test_prop_settle_records_drift_without_clv(session_factory):
    from fairline.props import settle_prop_picks

    async with session_factory() as session:
        session.add(_prop_pick(selection="Patrick Mahomes Over 270.5"))
        await session.commit()

    summary = await settle_prop_picks(
        [_snapshot()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    assert summary == {"settled": 0, "point_moved": 1, "missed": 0, "pending": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.closing_point == 275.5
    assert pick.closing_price == -115
    assert pick.clv is None


async def test_prop_settle_respects_window_and_missing_players(session_factory):
    from fairline.props import settle_prop_picks

    async with session_factory() as session:
        session.add(_prop_pick(pid="pp-early"))
        session.add(_prop_pick(pid="pp-ghost", selection="Unknown Player Over 50.5"))
        await session.commit()

    early = await settle_prop_picks(
        [_snapshot()], session_factory, now=KICKOFF - timedelta(hours=6)
    )
    assert early["pending"] == 2

    late = await settle_prop_picks(
        [_snapshot()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )
    assert late["settled"] == 1
    assert late["missed"] == 1


class _StubResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class _StubSession:
    """Serves picks with no round trip, because SQLite drops the tzinfo."""

    def __init__(self, rows):
        self._rows = rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, *args, **kwargs):
        return _StubResult(self._rows)

    async def commit(self):
        pass


def test_a_book_absent_from_the_snapshot_yields_no_pairs():
    from fairline.props import _paired_outcomes

    # Both callers pass a key taken from the snapshot itself, and
    # best_sharp_book only returns keys it found there, so this pins the
    # helper's contract rather than a path anything currently reaches.
    assert _paired_outcomes(_snapshot(), "bovada") == {}


def test_outcomes_missing_a_player_or_a_point_do_not_pair_up():
    snap = _snapshot()
    snap.bookmakers[0].markets[0].outcomes.extend(
        [
            Outcome(name="Over", price=-110, point=48.5, description=None),
            Outcome(name="Under", price=-110, point=48.5, description=None),
            Outcome(name="Over", price=-110, point=None, description="Travis Kelce"),
            Outcome(name="Under", price=-110, point=None, description="Travis Kelce"),
        ]
    )

    lines = prop_fair_lines(snap)

    # Both additions are complete Over/Under pairs, so without the skip they
    # devig into real-looking lines: one for player None, and one whose point
    # is None, which the settle path later subtracts a number from.
    assert [(fl.player, fl.point) for fl in lines] == [("Patrick Mahomes", 275.5)]


async def test_prop_settle_defaults_now_to_the_clock(session_factory):
    from fairline.props import settle_prop_picks

    real_now = datetime.now(timezone.utc)
    async with session_factory() as session:
        session.add(
            _prop_pick(pid="pp-soon", commence=real_now + timedelta(minutes=10))
        )
        session.add(
            _prop_pick(pid="pp-tomorrow", commence=real_now + timedelta(days=1))
        )
        await session.commit()

    summary = await settle_prop_picks([_snapshot()], session_factory)

    # Omitting now has to mean the actual clock: the ten-minute pick falls
    # inside the thirty-minute window and the next-day pick does not.
    assert summary == {"settled": 1, "point_moved": 0, "missed": 0, "pending": 1}


async def test_an_aware_commence_time_is_trusted_rather_than_restamped():
    from fairline.props import settle_prop_picks

    eastern = timezone(timedelta(hours=-5))
    pick = _prop_pick(commence=KICKOFF.astimezone(eastern))
    assert pick.commence_time.tzinfo is not None, "the stub exists to keep this aware"

    summary = await settle_prop_picks(
        [_snapshot()],
        lambda: _StubSession([pick]),
        now=datetime(2026, 1, 15, 14, 45, tzinfo=timezone.utc),
    )

    # Cutoff 15:15Z. The real kickoff instant is 20:00Z and outside it, but the
    # same wall clock re-stamped as UTC reads 15:00Z and is inside, so a guard
    # that overwrote the zone would settle this pick five hours early.
    assert summary == {"settled": 0, "point_moved": 0, "missed": 0, "pending": 1}


async def test_unparseable_selections_count_as_missed(session_factory):
    from fairline.props import settle_prop_picks

    async with session_factory() as session:
        session.add(_prop_pick(pid="pp-noside", selection="Patrick Mahomes 275.5"))
        session.add(_prop_pick(pid="pp-nonumber", selection="Patrick Mahomes Over TBD"))
        await session.commit()

    summary = await settle_prop_picks(
        [_snapshot()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    # No Over/Under token in the first and a non-numeric point in the second.
    # Neither can be matched to a closing line, and neither is a miss the way
    # a vanished player is, but the counter does not distinguish them.
    assert summary == {"settled": 0, "point_moved": 0, "missed": 2, "pending": 0}
