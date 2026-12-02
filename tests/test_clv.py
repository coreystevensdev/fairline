"""Tests for the CLV settlement job.

Closing line capture: match a stored pick to the sharp book's final pre-game
market, devig it, and compare against the implied probability of the price
the pick was taken at.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.clv import (
    closing_line_for_selection,
    grade_pick,
    grade_results,
    settle_closing_lines,
    sim_clv_report,
)
from fairline.db.models import Base, Pick
from fairline.state import (
    BookmakerOdds,
    GameScore,
    GameSnapshot,
    MarketOdds,
    Outcome,
    american_to_prob,
)

KICKOFF = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _game(price_chiefs: int = -120, price_raiders: int = 100) -> GameSnapshot:
    return GameSnapshot(
        game_id="game-1",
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
                        key="spreads",
                        outcomes=[
                            Outcome(name="Kansas City Chiefs", price=price_chiefs, point=-3.5),
                            Outcome(name="Las Vegas Raiders", price=price_raiders, point=3.5),
                        ],
                    )
                ],
            )
        ],
    )


def _pick(**overrides) -> Pick:
    fields = dict(
        id="pick-1",
        user_id="user-1",
        run_id="run-1",
        game_id="game-1",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=KICKOFF,
        market="spreads",
        selection="Kansas City Chiefs -3.5",
        book="draftkings",
        price=-108,
        sharp_probability=0.545,
        blended_probability=0.545,
        edge_pct=0.026,
        ev_pct=0.031,
        confidence="medium",
        rationale="Sharp line moved against public action.",
        approved_at=KICKOFF - timedelta(hours=2),
    )
    fields.update(overrides)
    return Pick(**fields)


def test_closing_line_devigs_the_selection_side():
    line = closing_line_for_selection(_game(), "spreads", "Kansas City Chiefs -3.5")

    assert line is not None
    assert line.price == -120
    assert line.point == -3.5
    # -120 implies 0.5455, +100 implies 0.5; no-vig share of the Chiefs side
    expected = (120 / 220) / (120 / 220 + 0.5)
    assert line.probability == pytest.approx(expected)


def test_closing_line_missing_market_returns_none():
    game = _game()
    assert closing_line_for_selection(game, "totals", "Over 47.5") is None


def test_closing_line_unmatched_selection_returns_none():
    game = _game()
    assert closing_line_for_selection(game, "spreads", "Denver Broncos -3.5") is None


async def test_settle_writes_closing_fields_and_clv(session_factory):
    async with session_factory() as session:
        session.add(_pick())
        await session.commit()

    summary = await settle_closing_lines(
        [_game()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    assert summary == {"settled": 1, "missed": 0, "pending": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.closing_price == -120
    assert pick.closing_point == -3.5
    expected_prob = (120 / 220) / (120 / 220 + 0.5)
    assert pick.closing_probability == pytest.approx(expected_prob)
    assert pick.clv == pytest.approx(expected_prob - american_to_prob(-108))


async def test_settle_skips_games_outside_window(session_factory):
    async with session_factory() as session:
        session.add(_pick())
        await session.commit()

    summary = await settle_closing_lines(
        [_game()], session_factory, now=KICKOFF - timedelta(hours=6)
    )

    assert summary == {"settled": 0, "missed": 0, "pending": 1}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.closing_price is None


async def test_settle_counts_game_absent_from_feed_as_missed(session_factory):
    async with session_factory() as session:
        session.add(_pick(game_id="game-gone"))
        await session.commit()

    summary = await settle_closing_lines(
        [_game()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    assert summary == {"settled": 0, "missed": 1, "pending": 0}


async def test_settle_ignores_already_settled_picks(session_factory):
    async with session_factory() as session:
        session.add(_pick(closing_price=-125, closing_probability=0.53, clv=0.01))
        await session.commit()

    summary = await settle_closing_lines(
        [_game()], session_factory, now=KICKOFF - timedelta(minutes=10)
    )

    assert summary == {"settled": 0, "missed": 0, "pending": 0}


def _score(home: int = 27, away: int = 20, completed: bool = True) -> GameScore:
    return GameScore(
        game_id="game-1",
        completed=completed,
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        home_score=home,
        away_score=away,
    )


class TestGradePick:
    def test_spread_cover_wins(self):
        # Chiefs -3.5, won by 7
        result = grade_pick("spreads", "Kansas City Chiefs -3.5", -108, _score(27, 20))
        assert result == ("win", pytest.approx(100 / 108))

    def test_spread_failed_cover_loses(self):
        # Chiefs -3.5, won by 3
        result = grade_pick("spreads", "Kansas City Chiefs -3.5", -108, _score(23, 20))
        assert result == ("loss", -1.0)

    def test_spread_exact_margin_pushes(self):
        result = grade_pick("spreads", "Kansas City Chiefs -3.0", -110, _score(23, 20))
        assert result == ("push", 0.0)

    def test_underdog_plus_points_wins_on_close_loss(self):
        result = grade_pick("spreads", "Las Vegas Raiders +3.5", 105, _score(23, 20))
        assert result == ("win", pytest.approx(1.05))

    def test_total_over_wins(self):
        result = grade_pick("totals", "Over 44.5", -110, _score(27, 20))
        assert result == ("win", pytest.approx(100 / 110))

    def test_total_under_loses(self):
        result = grade_pick("totals", "Under 44.5", -110, _score(27, 20))
        assert result == ("loss", -1.0)

    def test_total_on_the_number_pushes(self):
        result = grade_pick("totals", "Over 47.0", -110, _score(27, 20))
        assert result == ("push", 0.0)

    def test_h2h_winner(self):
        result = grade_pick("h2h", "Kansas City Chiefs", -165, _score(27, 20))
        assert result == ("win", pytest.approx(100 / 165))

    def test_h2h_tie_pushes(self):
        result = grade_pick("h2h", "Kansas City Chiefs", -165, _score(20, 20))
        assert result == ("push", 0.0)

    def test_unknown_team_returns_none(self):
        assert grade_pick("h2h", "Denver Broncos", -110, _score()) is None

    def test_malformed_spread_selection_returns_none(self):
        assert grade_pick("spreads", "Kansas City Chiefs", -110, _score()) is None


async def test_grade_results_writes_result_and_profit(session_factory):
    async with session_factory() as session:
        session.add(_pick())
        await session.commit()

    summary = await grade_results([_score(27, 20)], session_factory)

    assert summary == {"graded": 1, "pending": 0, "missed": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.result == "win"
    assert pick.profit_units == pytest.approx(100 / 108)


async def test_grade_results_incomplete_game_is_pending(session_factory):
    async with session_factory() as session:
        session.add(_pick())
        await session.commit()

    summary = await grade_results([_score(completed=False)], session_factory)

    assert summary == {"graded": 0, "pending": 1, "missed": 0}


async def test_grade_results_absent_game_is_missed(session_factory):
    async with session_factory() as session:
        session.add(_pick(game_id="game-gone"))
        await session.commit()

    summary = await grade_results([_score()], session_factory)

    assert summary == {"graded": 0, "pending": 0, "missed": 1}


async def test_grade_results_skips_already_graded(session_factory):
    async with session_factory() as session:
        session.add(_pick(result="loss", profit_units=-1.0))
        await session.commit()

    summary = await grade_results([_score()], session_factory)

    assert summary == {"graded": 0, "pending": 0, "missed": 0}


def test_closing_line_h2h_has_no_point():
    game = GameSnapshot(
        game_id="game-1",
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
                        key="h2h",
                        outcomes=[
                            Outcome(name="Kansas City Chiefs", price=-165),
                            Outcome(name="Las Vegas Raiders", price=148),
                        ],
                    )
                ],
            )
        ],
    )
    line = closing_line_for_selection(game, "h2h", "Kansas City Chiefs")
    assert line is not None
    assert line.point is None


async def test_sim_clv_report_splits_agree_and_disagree(session_factory):
    from fairline.clv import sim_clv_report

    async with session_factory() as session:
        # sim agreed with the sharp line (|sim - sharp| < threshold), beat the close
        session.add(_pick(id="p-agree", sim_probability=0.55, clv=0.010, result="win"))
        # sim disagreed hard, lost to the close
        session.add(_pick(id="p-disagree", sim_probability=0.62, clv=-0.005, result="loss"))
        # never settled -> excluded
        session.add(_pick(id="p-unsettled", sim_probability=0.60))
        # no sim supplied -> its own bucket
        session.add(_pick(id="p-nosim", clv=0.002, result="win"))
        await session.commit()

    report = await sim_clv_report(session_factory, disagree_threshold=0.02)

    assert report["agreed"]["count"] == 1
    assert report["agreed"]["avg_clv"] == pytest.approx(0.010)
    assert report["disagreed"]["count"] == 1
    assert report["disagreed"]["avg_clv"] == pytest.approx(-0.005)
    assert report["no_sim"]["count"] == 1


async def test_agent_report_buckets_by_source(session_factory):
    from fairline.clv import agent_report

    async with session_factory() as session:
        session.add(_pick(id="m1", source="model", clv=0.012, result="win", profit_units=0.93))
        session.add(_pick(id="m2", source="model", clv=-0.004, result="loss", profit_units=-1.0))
        session.add(_pick(id="s1", source="steam", clv=0.021, result="win", profit_units=0.91))
        session.add(_pick(id="open", source="model"))  # unsettled -> excluded
        await session.commit()

    report = await agent_report(session_factory)

    assert report["model"]["count"] == 2
    assert report["model"]["avg_clv"] == pytest.approx(0.004)
    assert report["model"]["record"] == "1-1-0"
    assert report["steam"]["count"] == 1
    assert report["steam"]["profit_units"] == pytest.approx(0.91)


async def test_agent_report_scopes_to_one_user_when_asked(session_factory):
    """The public pages pass a scope; the CLI report does not. Without this the
    leaderboard on an unauthenticated page aggregated every user's picks, which
    is a leak the moment a second user exists."""
    from fairline.clv import agent_report

    async with session_factory() as session:
        session.add(_pick(id="mine", user_id="operator", source="model", clv=0.02, result="win", profit_units=0.9))
        session.add(_pick(id="theirs", user_id="someone-else", source="model", clv=0.05, result="win", profit_units=1.0))
        await session.commit()

    scoped = await agent_report(session_factory, user_id="operator")
    assert scoped["model"]["count"] == 1
    assert scoped["model"]["avg_clv"] == pytest.approx(0.02)

    # default stays every user, which is what the operator's CLI report wants
    everyone = await agent_report(session_factory)
    assert everyone["model"]["count"] == 2


# Every guard below was reachable and untested: branch coverage reported the
# module at 8 partial conditionals, all of them the refusal side of a check.
# These are the paths that decide whether a pick is scored, skipped, or counted
# as missed, so a wrong answer here is wrong money rather than a wrong log line.


def test_closing_line_without_a_sharp_book_returns_none():
    """Only pinnacle, betonlineag and mybookieag count as sharp. A board of
    retail books has no reference price, so there is nothing to devig against."""
    game = _game().model_copy(
        update={
            "bookmakers": [
                BookmakerOdds(
                    key="draftkings",
                    title="DraftKings",
                    markets=[
                        MarketOdds(
                            key="spreads",
                            outcomes=[
                                Outcome(name="Kansas City Chiefs", price=-120, point=-3.5),
                                Outcome(name="Las Vegas Raiders", price=100, point=3.5),
                            ],
                        )
                    ],
                )
            ]
        }
    )
    assert closing_line_for_selection(game, "spreads", "Kansas City Chiefs -3.5") is None


async def test_settle_defaults_now_to_the_current_time(session_factory):
    """now=None is the production path: the CLI passes nothing and the window is
    measured from the clock. KICKOFF is in the past, so a real now settles it."""
    async with session_factory() as session:
        session.add(_pick())
        await session.commit()

    counts = await settle_closing_lines([_game()], session_factory)

    assert counts == {"settled": 1, "missed": 0, "pending": 0}


async def test_settle_accepts_an_already_aware_commence_time(session_factory):
    """SQLite hands back naive datetimes and the code re-stamps them as UTC.
    Postgres does not, so the already-aware path has to work too, and it is
    the one a deployed run actually takes."""

    class _Row:
        def __init__(self):
            self.id = "pick-aware"
            self.game_id = "game-1"
            self.market = "spreads"
            self.selection = "Kansas City Chiefs -3.5"
            self.price = -108
            self.commence_time = KICKOFF  # tz-aware, as Postgres returns it
            self.closing_price = None
            self.closing_point = None
            self.closing_probability = None
            self.clv = None

    row = _Row()

    class _Result:
        def scalars(self):
            return self

        def all(self):
            return [row]

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, _stmt):
            return _Result()

        async def commit(self):
            return None

    counts = await settle_closing_lines(
        [_game()], lambda: _Session(), now=KICKOFF - timedelta(minutes=5)
    )

    assert counts == {"settled": 1, "missed": 0, "pending": 0}
    assert row.closing_price == -120
    assert row.clv == pytest.approx(row.closing_probability - american_to_prob(-108))


class TestGradePickRefusals:
    """grade_pick's own guards. grade_results checks `completed` before calling
    it, so reaching these needs a direct call."""

    def test_incomplete_game_returns_none(self):
        assert grade_pick("spreads", "Kansas City Chiefs -3.5", -108, _score(completed=False)) is None

    def test_missing_home_score_returns_none(self):
        score = _score().model_copy(update={"home_score": None})
        assert grade_pick("spreads", "Kansas City Chiefs -3.5", -108, score) is None

    def test_missing_away_score_returns_none(self):
        score = _score().model_copy(update={"away_score": None})
        assert grade_pick("spreads", "Kansas City Chiefs -3.5", -108, score) is None

    def test_totals_side_that_is_neither_over_nor_under_returns_none(self):
        # Parses as a number, so it clears the float() guard and lands on the
        # side check. A typo here would otherwise grade as Under.
        assert grade_pick("totals", "Sideways 47.5", -108, _score()) is None

    def test_market_outside_the_three_known_ones_returns_none(self):
        assert grade_pick("team_totals", "Kansas City Chiefs 24.5", -108, _score()) is None


async def test_grade_results_counts_an_ungradeable_pick_as_missed(session_factory):
    """Completed game, matched game_id, and still nothing to grade: the selection
    names a team that is not in the fixture. That is missed, not pending, because
    waiting longer will not help."""
    async with session_factory() as session:
        session.add(_pick(selection="Denver Broncos -3.5"))
        await session.commit()

    counts = await grade_results([_score()], session_factory)

    assert counts == {"graded": 0, "pending": 0, "missed": 1}
    async with session_factory() as session:
        stored = (await session.execute(select(Pick))).scalars().one()
        assert stored.result is None
        assert stored.profit_units is None


async def test_sim_clv_report_on_an_empty_bucket(session_factory):
    """No settled picks at all. Every bucket summarises to a zero count with a
    null average rather than dividing by zero."""
    report = await sim_clv_report(session_factory)

    assert report == {
        "agreed": {"count": 0, "avg_clv": None, "profit_units": 0.0},
        "disagreed": {"count": 0, "avg_clv": None, "profit_units": 0.0},
        "no_sim": {"count": 0, "avg_clv": None, "profit_units": 0.0},
    }


def test_a_totals_selection_with_a_non_numeric_point_is_ungradeable():
    from fairline.clv import grade_pick
    from fairline.state import GameScore

    score = GameScore(
        game_id="g1", sport="americanfootball_nfl",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
        commence_time=None, completed=True, home_score=27, away_score=20,
    )

    # "Over TBD" reaches here from a book that posted a market before setting
    # the number. float() would raise inside the grading pass and take every
    # other pick in the batch with it.
    assert grade_pick("totals", "Over TBD", -110, score) is None
    assert grade_pick("totals", "Over 44.5", -110, score) is not None
