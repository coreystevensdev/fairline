"""Tests for line-history capture: window filtering, snapshot flattening, storage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.db.models import Base, LineSnapshot
from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome
from fairline.steam import (
    _confidence,
    detect_steam,
    MarketHistory,
    games_in_window,
    has_snapshots,
    market_history,
    record_snapshots,
    snapshot_rows,
)

NOW = datetime(2026, 1, 15, 17, 0, tzinfo=timezone.utc)


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _game(game_id: str = "game-1", kickoff: datetime | None = None) -> GameSnapshot:
    return GameSnapshot(
        game_id=game_id,
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=kickoff or (NOW + timedelta(hours=2)),
        bookmakers=[
            BookmakerOdds(
                key="pinnacle",
                title="Pinnacle",
                markets=[
                    MarketOdds(
                        key="spreads",
                        outcomes=[
                            Outcome(name="Kansas City Chiefs", price=-118, point=-3.5),
                            Outcome(name="Las Vegas Raiders", price=-102, point=3.5),
                        ],
                    )
                ],
            ),
            BookmakerOdds(
                key="draftkings",
                title="DraftKings",
                markets=[
                    MarketOdds(
                        key="spreads",
                        outcomes=[
                            Outcome(name="Kansas City Chiefs", price=-110, point=-3.5),
                            Outcome(name="Las Vegas Raiders", price=-110, point=3.5),
                        ],
                    )
                ],
            ),
            BookmakerOdds(
                key="unibet",  # not in the tracked book set
                title="Unibet",
                markets=[
                    MarketOdds(
                        key="spreads",
                        outcomes=[Outcome(name="Kansas City Chiefs", price=-109, point=-3.5)],
                    )
                ],
            ),
        ],
    )


def test_window_keeps_upcoming_games_only():
    soon = _game("g-soon", NOW + timedelta(hours=2))
    started = _game("g-started", NOW - timedelta(minutes=5))
    far = _game("g-far", NOW + timedelta(hours=30))

    kept = games_in_window([soon, started, far], now=NOW, window_hours=3)

    assert [g.game_id for g in kept] == ["g-soon"]


def test_snapshot_rows_flattens_tracked_books_only():
    rows = snapshot_rows([_game()], captured_at=NOW)

    books = {r.book for r in rows}
    assert books == {"pinnacle", "draftkings"}
    assert len(rows) == 4  # 2 books x 2 outcomes
    pin = next(r for r in rows if r.book == "pinnacle" and r.outcome == "Kansas City Chiefs")
    assert pin.price == -118
    assert pin.point == -3.5
    assert pin.market == "spreads"
    assert pin.captured_at == NOW


async def test_record_snapshots_persists_rows(session_factory):
    written = await record_snapshots([_game()], session_factory, captured_at=NOW)

    assert written == 4
    async with session_factory() as session:
        rows = (await session.execute(select(LineSnapshot))).scalars().all()
    assert len(rows) == 4
    assert {r.game_id for r in rows} == {"game-1"}


def _rows(captured_at, price_a=-110, price_b=-110, point_a=-2.5, point_b=2.5, market="spreads", sport="americanfootball_nfl"):
    common = dict(game_id="game-1", sport=sport, book="pinnacle", market=market, captured_at=captured_at)
    return [
        LineSnapshot(outcome="Kansas City Chiefs", price=price_a, point=point_a, **common),
        LineSnapshot(outcome="Las Vegas Raiders", price=price_b, point=point_b, **common),
    ]


class TestCrossedKeyNumber:
    def test_crossing_three(self):
        from fairline.steam import crossed_key_number

        assert crossed_key_number(-2.5, -3.5) is True

    def test_landing_on_seven(self):
        from fairline.steam import crossed_key_number

        assert crossed_key_number(-6.5, -7.0) is True

    def test_move_between_keys(self):
        from fairline.steam import crossed_key_number

        assert crossed_key_number(-7.5, -8.5) is False

    def test_no_move(self):
        from fairline.steam import crossed_key_number

        assert crossed_key_number(-2.5, -2.5) is False


class TestDetectSteam:
    def test_prob_move_over_threshold_fires(self):
        from fairline.steam import detect_steam

        old = _rows(NOW, price_a=-110, price_b=-110, market="h2h", point_a=None, point_b=None)
        new = _rows(NOW + timedelta(minutes=6), price_a=-125, price_b=105, market="h2h", point_a=None, point_b=None)

        events = detect_steam(old, new)

        assert len(events) == 1
        e = events[0]
        assert e.outcome == "Kansas City Chiefs"
        # -125/+105 devigs to .5325 for the favorite, from .5000
        assert e.prob_move == pytest.approx(0.0325, abs=0.001)
        assert e.crossed_key is False

    def test_small_move_is_silent(self):
        from fairline.steam import detect_steam

        old = _rows(NOW, price_a=-110, price_b=-110)
        new = _rows(NOW + timedelta(minutes=6), price_a=-112, price_b=-108)

        assert detect_steam(old, new) == []

    def test_stale_baseline_is_ignored(self):
        from fairline.steam import detect_steam

        old = _rows(NOW, price_a=-110, price_b=-110, market="h2h", point_a=None, point_b=None)
        new = _rows(NOW + timedelta(minutes=45), price_a=-130, price_b=110, market="h2h", point_a=None, point_b=None)

        assert detect_steam(old, new) == []

    def test_key_number_crossing_fires_without_price_move(self):
        from fairline.steam import detect_steam

        old = _rows(NOW, point_a=-2.5, point_b=2.5)
        new = _rows(NOW + timedelta(minutes=6), point_a=-3.0, point_b=3.0)

        events = detect_steam(old, new)

        assert len(events) == 1
        e = events[0]
        assert e.outcome == "Kansas City Chiefs"
        assert e.crossed_key is True
        assert e.old_point == -2.5
        assert e.new_point == -3.0

    def test_a_reset_to_a_new_number_flags_the_side_it_moved_toward(self):
        from fairline.steam import detect_steam, format_steam_event

        # 47.8% at +4.5 and 50.0% at +5 price two different bets, so the Raiders' +2.2 pp is not a move
        old = _rows(NOW, price_a=-120, price_b=100, point_a=-4.5, point_b=4.5)
        new = _rows(NOW + timedelta(minutes=6), price_a=-110, price_b=-110, point_a=-5.0, point_b=5.0)

        events = detect_steam(old, new)

        assert [(e.outcome, e.prob_move, e.crossed_key) for e in events] == [("Kansas City Chiefs", None, False)]
        assert format_steam_event(events[0]) == (
            "STEAM Kansas City Chiefs (spreads) -120 -> -110 point -4.5 -> -5 in 6m via pinnacle"
        )

    def test_a_total_moving_up_flags_the_over(self):
        from fairline.steam import detect_steam

        old = [_snap(o, -110, 47.5, NOW, market="totals") for o in ("Over", "Under")]
        new = [_snap(o, -110, 48.5, NOW + timedelta(minutes=6), market="totals") for o in ("Over", "Under")]

        assert [e.outcome for e in detect_steam(old, new)] == ["Over"]

    def test_the_line_signs_spreads_only_and_prints_probability_moves_in_points(self):
        from fairline.steam import SteamEvent, format_steam_event

        total = SteamEvent(
            game_id="g1", market="totals", outcome="Over", book="pinnacle", prob_move=None, new_prob=0.5,
            old_price=-110, new_price=-110, old_point=47.5, new_point=48.5, crossed_key=False, elapsed_seconds=360,
        )
        spread = total._replace(market="spreads", outcome="Las Vegas Raiders", old_point=4.5, new_point=5.0)
        h2h = total._replace(
            market="h2h", outcome="Kansas City Chiefs", prob_move=0.033, new_price=-125, old_point=None, new_point=None
        )

        assert format_steam_event(total) == "STEAM Over (totals) -110 -> -110 point 47.5 -> 48.5 in 6m via pinnacle"
        assert format_steam_event(spread) == (
            "STEAM Las Vegas Raiders (spreads) -110 -> -110 point +4.5 -> +5 in 6m via pinnacle"
        )
        assert format_steam_event(h2h) == "STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +3.3 pp in 6m via pinnacle"


async def test_scan_recent_steam_compares_latest_against_baseline(session_factory):
    from fairline.steam import scan_recent_steam

    async with session_factory() as session:
        session.add_all(_rows(NOW - timedelta(minutes=8), price_a=-110, price_b=-110, market="h2h", point_a=None, point_b=None))
        session.add_all(_rows(NOW, price_a=-125, price_b=105, market="h2h", point_a=None, point_b=None))
        await session.commit()

    events = await scan_recent_steam(session_factory, lookback_minutes=12)

    assert len(events) == 1
    assert events[0].outcome == "Kansas City Chiefs"


async def test_scan_with_single_cycle_returns_nothing(session_factory):
    from fairline.steam import scan_recent_steam

    async with session_factory() as session:
        session.add_all(_rows(NOW))
        await session.commit()

    assert await scan_recent_steam(session_factory, lookback_minutes=12) == []


def test_key_numbers_do_not_apply_outside_nfl():
    from fairline.steam import detect_steam

    old = _rows(NOW, point_a=-2.5, point_b=2.5)
    new = _rows(NOW + timedelta(minutes=6), point_a=-3.0, point_b=3.0)
    for rows in (old, new):
        for r in rows:
            r.sport = "basketball_nba"

    events = detect_steam(old, new)

    assert [(e.outcome, e.crossed_key) for e in events] == [("Kansas City Chiefs", False)]


def _upcoming_game():
    return GameSnapshot(
        game_id="game-1",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW + timedelta(hours=1),
        bookmakers=[],
    )


def _retail_row(book="draftkings", price=-108, point=-2.5, captured_at=None):
    return LineSnapshot(
        game_id="game-1",
        sport="americanfootball_nfl",
        book=book,
        market="spreads",
        outcome="Kansas City Chiefs",
        price=price,
        point=point,
        captured_at=captured_at or NOW,
    )


async def _steam_event(session_factory):
    from fairline.steam import scan_recent_steam

    async with session_factory() as session:
        session.add_all(_rows(NOW - timedelta(minutes=8), price_a=-110, price_b=-110))
        session.add_all(_rows(NOW, price_a=-135, price_b=115))
        await session.commit()
    events = await scan_recent_steam(session_factory)
    assert len(events) == 1
    return events[0]


async def test_create_candidates_flags_lagging_retail_books(session_factory):
    from fairline.db.models import SteamCandidate
    from fairline.steam import create_steam_candidates

    event = await _steam_event(session_factory)
    assert event.new_prob > 0.53  # -135/+115 devigs to ~.545 for the steamed side

    async with session_factory() as session:
        session.add(_retail_row("draftkings", price=-105))  # stale: implied .512 vs fair ~.545
        session.add(_retail_row("fanduel", price=-125))  # already moved: implied .556
        await session.commit()

    created = await create_steam_candidates(session_factory, [event], [_upcoming_game()])

    assert created == 1
    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert cand.book == "draftkings"
    assert cand.selection == "Kansas City Chiefs -2.5"
    assert cand.status == "pending"
    assert cand.edge_pct > 0.02


async def test_a_retail_price_at_another_point_is_not_stale(session_factory):
    from fairline.steam import create_steam_candidates

    event = await _steam_event(session_factory)
    async with session_factory() as session:
        session.add(_retail_row("draftkings", price=-105, point=-3.0))
        await session.commit()

    assert await create_steam_candidates(session_factory, [event], [_upcoming_game()]) == 0


async def test_a_moneyline_steam_move_still_flags_a_lagging_book(session_factory):
    from fairline.steam import create_steam_candidates, scan_recent_steam

    async with session_factory() as session:
        session.add_all(_rows(NOW - timedelta(minutes=8), point_a=None, point_b=None, market="h2h"))
        session.add_all(_rows(NOW, price_a=-135, price_b=115, point_a=None, point_b=None, market="h2h"))
        await session.commit()
    [event] = await scan_recent_steam(session_factory)
    assert event.new_point is None

    async with session_factory() as session:
        session.add(LineSnapshot(game_id="game-1", sport="americanfootball_nfl", book="draftkings", market="h2h",
                                 outcome="Kansas City Chiefs", price=-105, point=None, captured_at=NOW))
        await session.commit()

    assert await create_steam_candidates(session_factory, [event], [_upcoming_game()]) == 1


async def test_create_candidates_does_not_duplicate_pending(session_factory):
    from fairline.db.models import SteamCandidate
    from fairline.steam import create_steam_candidates

    event = await _steam_event(session_factory)
    async with session_factory() as session:
        session.add(_retail_row("draftkings", price=-105))
        await session.commit()

    await create_steam_candidates(session_factory, [event], [_upcoming_game()])
    await create_steam_candidates(session_factory, [event], [_upcoming_game()])

    async with session_factory() as session:
        rows = (await session.execute(select(SteamCandidate))).scalars().all()
    assert len(rows) == 1


async def test_approve_candidate_creates_steam_pick(session_factory):
    from fairline.db.models import Pick, SteamCandidate
    from fairline.steam import approve_steam_candidate, create_steam_candidates

    event = await _steam_event(session_factory)
    async with session_factory() as session:
        session.add(_retail_row("draftkings", price=-105))
        await session.commit()
    await create_steam_candidates(session_factory, [event], [_upcoming_game()])

    async with session_factory() as session:
        cand_id = (await session.execute(select(SteamCandidate))).scalars().one().id

    pick_id = await approve_steam_candidate(session_factory, cand_id, "alice")

    assert pick_id is not None
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert pick.source == "steam"
    assert pick.user_id == "alice"
    assert pick.book == "draftkings"
    assert cand.status == "approved"

    # a second approval attempt is a no-op
    assert await approve_steam_candidate(session_factory, cand_id, "bob") is None


async def test_concurrent_approvals_write_exactly_one_pick(session_factory):
    """The sequential double-approve test above passes even with a read-then-write
    race, because the second call sees the committed status. This one fires both
    at once, which is what a double-click on /queue does: the buttons are never
    disabled. Two Picks for one candidate get settled and graded twice, and the
    duplicate lands in the avg CLV and units /record prints as the product's claim.
    """
    import asyncio

    from fairline.db.models import Pick, SteamCandidate
    from fairline.steam import approve_steam_candidate, create_steam_candidates

    event = await _steam_event(session_factory)
    async with session_factory() as session:
        session.add(_retail_row("draftkings", price=-105))
        await session.commit()
    await create_steam_candidates(session_factory, [event], [_upcoming_game()])

    async with session_factory() as session:
        cand_id = (await session.execute(select(SteamCandidate))).scalars().one().id

    first, second = await asyncio.gather(
        approve_steam_candidate(session_factory, cand_id, "alice"),
        approve_steam_candidate(session_factory, cand_id, "bob"),
    )

    # exactly one winner, and the loser is told it lost rather than given a pick id
    assert sorted(x is None for x in (first, second)) == [False, True]

    async with session_factory() as session:
        picks = (await session.execute(select(Pick))).scalars().all()
    assert len(picks) == 1, f"{len(picks)} picks written for one candidate"

    # The candidate's final status is deliberately not asserted here. The
    # fixture is sqlite+aiosqlite:///:memory:, where SQLAlchemy shares one
    # connection, so these two sessions are one transaction and the loser
    # closing its session discards the winner's uncommitted UPDATE. The
    # sequential test above covers the status transition against the same
    # fixture; what only this test can show is that two at once produce one
    # pick and one refusal. Reverting the claim makes both calls return a pick
    # id and this test fail on the assertion above.


# Eight partial branches here, and the one worth leading with: _confidence had
# never returned "low". Two of three tiers were exercised and the third was
# dead, so every candidate the suite had ever seen was medium or high.


def _snap(outcome, price, point, when, book="pinnacle", market="spreads", game_id="game-1"):
    return LineSnapshot(
        game_id=game_id, sport="americanfootball_nfl", book=book, market=market,
        outcome=outcome, price=price, point=point, captured_at=when,
    )


class TestConfidence:
    def test_above_five_percent_is_high(self):
        assert _confidence(0.051) == "high"

    def test_three_to_five_percent_is_medium(self):
        assert _confidence(0.03) == "medium"
        assert _confidence(0.05) == "medium"

    def test_below_three_percent_is_low(self):
        """The tier that had never been returned."""
        assert _confidence(0.029) == "low"
        assert _confidence(0.0) == "low"


async def test_record_snapshots_with_no_games_writes_nothing(session_factory):
    """Returns 0 either way, so the return value does not reach this guard.
    What it avoids is opening a session and committing an empty transaction."""
    opened = 0

    def _counting():
        nonlocal opened
        opened += 1
        return session_factory()

    assert await record_snapshots([], _counting, captured_at=NOW) == 0
    assert opened == 0


class TestDetectSteamSkips:
    def test_a_market_with_one_outcome_cannot_be_devigged(self):
        """Removing the vig needs both sides. A one-sided group is a partial
        feed, not a market, and guessing at the other side would invent a
        probability."""
        old = [_snap("Kansas City Chiefs", -118, -3.5, NOW - timedelta(minutes=5))]
        new = [_snap("Kansas City Chiefs", -150, -3.5, NOW)]

        assert detect_steam(old, new) == []

    def test_a_feed_that_drops_one_side_does_not_fire_a_fake_move(self):
        """This is what the length check is actually for. remove_vig over a
        single outcome normalises it to 1.0, so comparing a two-sided baseline
        against a one-sided cycle reads as a jump from 0.52 to 1.00 and would
        fire the largest steam event the system can produce, off a truncated
        feed rather than a market move.

        Both sides one-sided cancels out, which is why the symmetric case above
        cannot catch this."""
        old = [
            _snap("Kansas City Chiefs", -118, -3.5, NOW - timedelta(minutes=5)),
            _snap("Las Vegas Raiders", -102, 3.5, NOW - timedelta(minutes=5)),
        ]
        new = [_snap("Kansas City Chiefs", -118, -3.5, NOW)]  # the other side vanished

        assert detect_steam(old, new) == []

    def test_a_group_with_no_prior_snapshot_is_skipped(self):
        """Nothing to compare against on the first sighting of a market."""
        new = [
            _snap("Kansas City Chiefs", -150, -3.5, NOW),
            _snap("Las Vegas Raiders", 130, 3.5, NOW),
        ]

        assert detect_steam([], new) == []

    def test_an_outcome_absent_from_the_prior_snapshot_is_skipped(self):
        """Both groups have two sides, so the group clears the devig check, but
        one outcome was renamed between cycles. That one has no baseline and has
        to be skipped rather than compared against the other side."""
        old = [
            _snap("Kansas City Chiefs", -118, -3.5, NOW - timedelta(minutes=5)),
            _snap("Las Vegas Raiders", -102, 3.5, NOW - timedelta(minutes=5)),
        ]
        new = [
            _snap("KC Chiefs", -150, -3.5, NOW),      # renamed, no baseline
            _snap("Las Vegas Raiders", 130, 3.5, NOW),
        ]

        events = detect_steam(old, new)

        assert all(e.outcome != "KC Chiefs" for e in events)

    def test_a_point_missing_from_either_cycle_does_not_fire(self):
        """A spread row that lost its point is a partial feed. Comparing None
        with a number would raise and stop the watcher."""
        later = NOW + timedelta(minutes=6)
        dropped = detect_steam(_rows(NOW, point_a=-3.0, point_b=3.0), _rows(later, point_a=None, point_b=None))
        restored = detect_steam(_rows(NOW, point_a=None, point_b=None), _rows(later, point_a=-3.0, point_b=3.0))

        assert dropped == restored == []


# The review-queue paths. Approve and reject are reachable from the API and
# from the CLI, so a missing or already-handled candidate is an ordinary
# concurrent-click outcome rather than an exotic one.


async def test_scan_finds_nothing_when_the_only_baseline_is_older_than_the_window(
    session_factory,
):
    """The window is measured from the newest stored stamp, not from now, so the
    two cycles have to be far apart from each other rather than merely old. One
    hour apart against a 12-minute lookback leaves no baseline inside it, which
    is the point: slow drift is not steam."""
    from fairline.steam import scan_recent_steam

    latest = NOW
    for when in (latest - timedelta(hours=1), latest):
        async with session_factory() as session:
            session.add(_snap("Kansas City Chiefs", -118, -3.5, when))
            session.add(_snap("Las Vegas Raiders", -102, 3.5, when))
            await session.commit()

    assert await scan_recent_steam(session_factory, lookback_minutes=12.0) == []


async def test_candidates_skip_an_event_whose_game_is_not_in_the_snapshot(session_factory):
    """detect_steam works off stored rows and the snapshot list comes from a
    separate fetch, so the two can disagree. An event with no game cannot be
    priced against retail."""
    from fairline.steam import SteamEvent, create_steam_candidates

    event = SteamEvent(
        game_id="not-in-this-fetch", market="spreads", outcome="Kansas City Chiefs",
        book="pinnacle", prob_move=0.06, new_prob=0.58,
        old_price=-118, new_price=-150, old_point=-3.5, new_point=-3.5,
        crossed_key=False, elapsed_seconds=300.0,
    )

    # Stored lines for that game_id, including a retail book lagging far enough
    # to clear min_edge. Without them the function stops at the latest-stamp or
    # the empty-retail check and never reaches the point where game is actually
    # dereferenced, which makes this guard untestable: the fields come off
    # `game` at construction time, so removing the check turns an absent game
    # into an AttributeError on None rather than a skipped event.
    async with session_factory() as session:
        session.add(_snap("Kansas City Chiefs", -118, -3.5, NOW, game_id="not-in-this-fetch"))
        session.add(_snap("Las Vegas Raiders", -102, 3.5, NOW, game_id="not-in-this-fetch"))
        session.add(_snap("Kansas City Chiefs", 150, -3.5, NOW,
                          game_id="not-in-this-fetch", book="draftkings"))
        await session.commit()

    assert await create_steam_candidates(session_factory, [event], [_game()]) == 0


async def test_candidates_skip_a_game_with_no_stored_lines(session_factory):
    """The game is in the fetch and the event matches it, but nothing has been
    recorded yet, so there is no retail baseline to compare against."""
    from fairline.steam import SteamEvent, create_steam_candidates

    event = SteamEvent(
        game_id="game-1", market="spreads", outcome="Kansas City Chiefs",
        book="pinnacle", prob_move=0.06, new_prob=0.58,
        old_price=-118, new_price=-150, old_point=-3.5, new_point=-3.5,
        crossed_key=False, elapsed_seconds=300.0,
    )

    assert await create_steam_candidates(session_factory, [event], [_game()]) == 0


async def test_approving_a_candidate_that_is_gone_returns_none(session_factory):
    """Two reviewers, one queue. The second click has to come back empty rather
    than raise or mint a Pick from nothing."""
    from fairline.steam import approve_steam_candidate

    assert await approve_steam_candidate(session_factory, "no-such-id", "user-1") is None


async def test_rejecting_a_candidate_that_is_gone_returns_false(session_factory):
    from fairline.steam import reject_steam_candidate

    assert await reject_steam_candidate(session_factory, "no-such-id") is False


def _candidate(cand_id, status="pending"):
    from fairline.db.models import SteamCandidate

    return SteamCandidate(
        id=cand_id, sport="americanfootball_nfl", game_id="game-1",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders",
        commence_time=NOW + timedelta(hours=2), market="spreads",
        selection="Kansas City Chiefs -3.5", book="draftkings", price=-110,
        sharp_probability=0.58, implied_probability=0.52, edge_pct=0.06,
        ev_pct=0.07, rationale="sharp moved", status=status,
    )


async def test_rejecting_an_already_handled_candidate_returns_false(session_factory):
    """Status is the guard, not existence. A candidate already approved must not
    be flipped to rejected by a stale tab."""
    from fairline.db.models import SteamCandidate
    from fairline.steam import reject_steam_candidate

    async with session_factory() as session:
        session.add(_candidate("cand-1", status="approved"))
        await session.commit()

    assert await reject_steam_candidate(session_factory, "cand-1") is False
    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert cand.status == "approved"


async def test_rejecting_a_pending_candidate_marks_it_rejected(session_factory):
    """The success path. Every other reject test above asserts a refusal, so
    without this one the branch that actually writes the status is untested."""
    from fairline.db.models import SteamCandidate
    from fairline.steam import reject_steam_candidate

    async with session_factory() as session:
        session.add(_candidate("cand-2"))
        await session.commit()

    assert await reject_steam_candidate(session_factory, "cand-2") is True
    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert cand.status == "rejected"


async def test_an_approve_and_a_reject_at_once_have_one_winner(session_factory):
    """The queue is shared, so two people can answer the same candidate. Reject
    starts first here: when it read the status and wrote it later, the approval
    landed in between and its Pick stayed on a candidate marked rejected."""
    import asyncio

    from fairline.db.models import Pick
    from fairline.steam import approve_steam_candidate, reject_steam_candidate

    async with session_factory() as session:
        session.add(_candidate("cand-3"))
        await session.commit()

    rejected, pick_id = await asyncio.gather(
        reject_steam_candidate(session_factory, "cand-3"),
        approve_steam_candidate(session_factory, "cand-3", "alice"),
    )

    assert (rejected, pick_id) == (True, None)
    async with session_factory() as session:
        assert (await session.execute(select(Pick))).scalars().all() == []


KC, LV = "Kansas City Chiefs", "Las Vegas Raiders"


class TestMarketHistory:
    async def _store(self, session_factory, rows):
        async with session_factory() as session:
            session.add_all(rows)
            await session.commit()

    async def test_reports_first_last_low_and_high(self, session_factory):
        then = NOW - timedelta(hours=2)
        await self._store(session_factory, [
            _snap(KC, -110, -3.0, then), _snap(LV, -110, 3.0, then),
            _snap(KC, -125, -3.0, NOW), _snap(LV, 105, 3.0, NOW),
            _snap(KC, -110, -3.0, then, book="draftkings"),
            _snap(KC, -105, -3.0, NOW, book="draftkings"),
        ])
        h = await market_history(session_factory, "game-1", "spreads", "pinnacle")
        dk = next(s for s in h.sides if s.book == "draftkings")
        assert (dk.first_price, dk.last_price, dk.low_price, dk.high_price, dk.snapshots) == (
            -110, -105, -110, -105, 2,
        )
        assert (dk.first_point, dk.last_point) == (-3.0, -3.0)
        assert dk.last_at - dk.first_at == timedelta(hours=2)  # a difference, SQLite may return naive datetimes
        assert [(s.book, s.outcome) for s in h.sides] == [
            ("draftkings", KC), ("pinnacle", KC), ("pinnacle", LV),
        ]
        assert h.sharp_open == pytest.approx({KC: 0.5, LV: 0.5})
        assert h.sharp_now[KC] == pytest.approx(0.5325, abs=5e-4)

    async def test_low_and_high_come_from_the_whole_run_not_its_ends(self, session_factory):
        await self._store(session_factory, [
            _snap(KC, -110, -3.0, NOW - timedelta(hours=2), book="draftkings"),
            _snap(KC, -140, -3.0, NOW - timedelta(hours=1), book="draftkings"),
            _snap(KC, -105, -3.0, NOW, book="draftkings"),
        ])
        h = await market_history(session_factory, "game-1", "spreads", "pinnacle")
        (dk,) = h.sides
        assert (dk.low_price, dk.high_price, dk.first_price, dk.last_price) == (-140, -105, -110, -105)
        assert h.sharp_open == h.sharp_now == {}

    async def test_the_price_range_and_count_only_cover_the_last_point(self, session_factory):
        await self._store(session_factory, [
            _snap(KC, -110, -3.0, NOW - timedelta(hours=2), book="draftkings"),
            _snap(KC, -140, -2.5, NOW - timedelta(hours=1), book="draftkings"),
            _snap(KC, -105, -3.5, NOW, book="draftkings"),
            _snap(KC, -125, -3.5, NOW - timedelta(minutes=30), book="draftkings"),
        ])
        h = await market_history(session_factory, "game-1", "spreads", "pinnacle")
        (dk,) = h.sides
        assert (dk.low_price, dk.high_price, dk.last_point, dk.snapshots) == (-125, -105, -3.5, 2)

    async def test_a_game_with_no_rows_has_an_empty_history(self, session_factory):
        empty = await market_history(session_factory, "nope", "spreads", "pinnacle")
        assert empty == MarketHistory([], "pinnacle", {}, {})

    async def test_other_markets_and_untracked_books_are_left_out(self, session_factory):
        await self._store(session_factory, [
            _snap(KC, -110, -3.0, NOW), _snap(LV, -110, 3.0, NOW),
            _snap("Over", -110, 44.5, NOW, market="totals"),
            _snap(KC, -110, -3.0, NOW, book="bovada"),
        ])
        h = await market_history(session_factory, "game-1", "spreads", "pinnacle")
        assert {(s.book, s.outcome) for s in h.sides} == {("pinnacle", KC), ("pinnacle", LV)}

    async def test_a_one_sided_sharp_stamp_has_no_no_vig(self, session_factory):
        await self._store(session_factory, [
            _snap(KC, -110, -3.0, NOW - timedelta(hours=2)),
            _snap(KC, -125, -3.0, NOW), _snap(LV, 105, 3.0, NOW),
        ])
        h = await market_history(session_factory, "game-1", "spreads", "pinnacle")
        assert h.sharp_open == {}
        assert set(h.sharp_now) == {KC, LV}

    async def test_has_snapshots_looks_only_at_the_games_named(self, session_factory):
        await self._store(session_factory, [_snap(KC, -110, -3.0, NOW)])
        assert await has_snapshots(session_factory, ["game-1"]) is True
        assert await has_snapshots(session_factory, ["game-2"]) is False
        assert await has_snapshots(session_factory, []) is False
