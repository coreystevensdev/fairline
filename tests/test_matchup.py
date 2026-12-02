"""Tests for the matchup engine: player stats, splits, shrinkage, prop grading."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from fairline.db.models import Base, PlayerGame
from fairline.matchup import (
    combine_splits,
    compute_prop_splits,
    matchup_probability,
    parse_player_stats,
    shrunk_probability,
)

NOW = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


def _pg(
    week: int, passing: float, opponent: str = "Las Vegas Raiders", season: int = 2025,
    position: str = "QB",
) -> PlayerGame:
    return PlayerGame(
        sport="americanfootball_nfl",
        season=season,
        week=week,
        game_date=NOW - timedelta(days=7 * (20 - week)),
        player="Patrick Mahomes",
        team="Kansas City Chiefs",
        opponent=opponent,
        position=position,
        passing_yards=passing,
    )


def test_shrinkage_pulls_toward_base_rate():
    # 8 of 10 at a 50% base with k=10: (8 + 5) / 20 = 0.65
    assert shrunk_probability(8, 10, 0.5, k=10) == pytest.approx(0.65)
    # tiny sample barely moves off base
    assert shrunk_probability(2, 2, 0.5, k=10) == pytest.approx(7 / 12)


def test_splits_are_preregistered_and_counted():
    games = [_pg(w, 300.0 if w % 2 else 250.0) for w in range(1, 11)]

    splits = compute_prop_splits(games, "passing_yards", line=275.5)

    assert set(splits) == {"last_5", "last_10", "season", "vs_opponent", "home", "away", "primetime", "weather"}
    assert splits["last_10"] == (5, 10)
    assert splits["season"] == (5, 10)
    # weeks 6..10: odd weeks 7 and 9 clear the line
    assert splits["last_5"] == (2, 5)


def test_combine_splits_is_bounded_near_the_market():
    # perfect 10-for-10 cannot drag the final number far from the fair prob
    splits = {"last_10": (10, 10), "season": (10, 10)}
    p = combine_splits(splits, base_rate=0.5, market_fair=0.5)
    assert p <= 0.5 + 0.06 + 1e-9
    assert p > 0.5


def test_matchup_probability_under_side_complements():
    games = [_pg(w, 300.0) for w in range(1, 11)]
    over, _ = matchup_probability(games, "passing_yards", 275.5, "Over", market_fair=0.5)
    under, _ = matchup_probability(games, "passing_yards", 275.5, "Under", market_fair=0.5)
    assert over > 0.5 > under
    assert over + under == pytest.approx(1.0)


def test_parse_player_stats_maps_teams_and_filters_empty_rows():
    csv_text = (
        "player_display_name,position,recent_team,opponent_team,season,week,"
        "passing_yards,rushing_yards,receiving_yards,receptions\n"
        "Patrick Mahomes,QB,KC,LV,2025,10,291,12,,\n"
        "Some Lineman,G,KC,LV,2025,10,,,,\n"
    )
    rows = parse_player_stats(csv_text, {("KC", 2025, 10): NOW})

    assert len(rows) == 1
    r = rows[0]
    assert r.player == "Patrick Mahomes"
    assert r.team == "Kansas City Chiefs"
    assert r.opponent == "Las Vegas Raiders"
    assert r.passing_yards == 291.0
    assert r.game_date == NOW


async def test_grade_prop_picks_from_box_scores(session_factory):
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    async with session_factory() as session:
        session.add(_pg(10, 291.0))
        session.add(
            Pick(
                id="prop-1",
                user_id="u1",
                run_id="matchup:1",
                sport="americanfootball_nfl",
                game_id="evt-1",
                home_team="Kansas City Chiefs",
                away_team="Las Vegas Raiders",
                commence_time=NOW - timedelta(days=7 * 10),
                market="player_pass_yds",
                selection="Patrick Mahomes Over 275.5",
                book="draftkings",
                price=105,
                sharp_probability=0.51,
                blended_probability=0.51,
                edge_pct=0.03,
                ev_pct=0.04,
                confidence="medium",
                rationale="test",
                source="matchup",
                approved_at=NOW - timedelta(days=71),
            )
        )
        await session.commit()

    # the player game sits at week 10's date; align the pick to it
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
        pg = (await session.execute(select(PlayerGame))).scalars().one()
        pick.commence_time = pg.game_date
        await session.commit()

    summary = await grade_prop_picks(session_factory)

    assert summary == {"graded": 1, "missed": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.result == "win"
    assert pick.profit_units == pytest.approx(1.05)


async def test_grade_prop_picks_push_and_missing_player(session_factory):
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    def _prop_pick(pid: str, selection: str) -> Pick:
        return Pick(
            id=pid,
            user_id="u1",
            run_id="matchup:1",
            sport="americanfootball_nfl",
            game_id="evt-1",
            home_team="Kansas City Chiefs",
            away_team="Las Vegas Raiders",
            commence_time=NOW,
            market="player_pass_yds",
            selection=selection,
            book="draftkings",
            price=-110,
            sharp_probability=0.5,
            blended_probability=0.5,
            edge_pct=0.02,
            ev_pct=0.02,
            confidence="low",
            rationale="test",
            source="matchup",
            approved_at=NOW,
        )

    async with session_factory() as session:
        pg = _pg(10, 275.0)
        pg.game_date = NOW
        session.add(pg)
        session.add(_prop_pick("p-push", "Patrick Mahomes Over 275"))
        session.add(_prop_pick("p-miss", "Unknown Player Over 100.5"))
        await session.commit()

    summary = await grade_prop_picks(session_factory)

    assert summary == {"graded": 1, "missed": 1}
    async with session_factory() as session:
        graded = (await session.execute(select(Pick).where(Pick.id == "p-push"))).scalars().one()
    assert graded.result == "push"
    assert graded.profit_units == 0.0


async def test_create_matchup_candidates_queues_and_approves(session_factory):
    from fairline.db.models import Pick, SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome
    from fairline.steam import approve_steam_candidate

    async with session_factory() as session:
        # ten straight 300-yard games: history strongly supports the Over
        for w in range(1, 11):
            session.add(_pg(w, 300.0))
        await session.commit()

    def _o(side, price, book_point=275.5):
        return Outcome(name=side, price=price, point=book_point, description="Patrick Mahomes")

    snapshot = GameSnapshot(
        game_id="evt-1",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", -110), _o("Under", -110)])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", 100), _o("Under", -120)])
            ]),
        ],
    )

    created = await create_matchup_candidates(session_factory, snapshot, min_edge=0.03)

    assert created == 1
    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert cand.source == "matchup"
    assert cand.selection == "Patrick Mahomes Over 275.5"
    assert "last_10 10-0" in cand.rationale

    # re-run is a no-op; approval carries the matchup source onto the pick
    assert await create_matchup_candidates(session_factory, snapshot, min_edge=0.03) == 0
    pick_id = await approve_steam_candidate(session_factory, cand.id, "alice")
    assert pick_id is not None
    async with session_factory() as session:
        pick = (await session.execute(select(Pick).where(Pick.id == pick_id))).scalars().one()
    assert pick.source == "matchup"


async def test_candidates_record_their_angles_and_report_grades_them(session_factory):
    from fairline.db.models import Pick, SteamCandidate
    from fairline.matchup import angle_report, create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome
    from fairline.steam import approve_steam_candidate

    async with session_factory() as session:
        for w in range(1, 11):
            session.add(_pg(w, 300.0))
        await session.commit()

    def _o(side, price):
        return Outcome(name=side, price=price, point=275.5, description="Patrick Mahomes")

    snapshot = GameSnapshot(
        game_id="evt-1",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", -110), _o("Under", -110)])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", 100), _o("Under", -120)])
            ]),
        ],
    )
    await create_matchup_candidates(session_factory, snapshot, min_edge=0.03)

    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert "last_10" in cand.angles
    assert "vs_opponent" in cand.angles

    pick_id = await approve_steam_candidate(session_factory, cand.id, "alice")
    async with session_factory() as session:
        pick = (await session.execute(select(Pick).where(Pick.id == pick_id))).scalars().one()
        pick.result = "win"
        pick.profit_units = 1.0
        pick.clv = 0.015
        await session.commit()

    report = await angle_report(session_factory)

    assert report["last_10"]["count"] == 1
    assert report["last_10"]["avg_clv"] == pytest.approx(0.015)
    assert report["last_10"]["units"] == pytest.approx(1.0)


async def test_create_matchup_candidates_handles_missing_position_gracefully(session_factory):
    """A player with no resolved position should still get a pick, just
    without the position_matchup split -- graceful degradation means a
    candidate still gets created, not that the function quietly creates
    nothing."""
    from fairline.db.models import SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome

    async with session_factory() as session:
        for w in range(1, 11):
            game = _pg(w, 300.0)
            game.position = None
            session.add(game)
        await session.commit()

    def _o(side, price):
        return Outcome(name=side, price=price, point=275.5, description="Patrick Mahomes")

    snapshot = GameSnapshot(
        game_id="evt-1", sport="americanfootball_nfl",
        home_team="Kansas City Chiefs", away_team="Las Vegas Raiders", commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", -110), _o("Under", -110)])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", 100), _o("Under", -120)])
            ]),
        ],
    )

    created = await create_matchup_candidates(session_factory, snapshot, min_edge=0.03)
    assert created == 1

    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert "position_matchup" not in (cand.angles or "")


async def test_create_matchup_candidates_omits_split_when_own_team_matches_neither_side(session_factory):
    """If the player's resolved current team is neither the snapshot's home
    nor away team (a name mismatch, or a prop feed lagging a trade), the
    opponent can't be derived safely -- the split must be omitted, not
    guessed."""
    from fairline.db.models import SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome

    async with session_factory() as session:
        # Player's stored team ("Kansas City Chiefs") matches neither side below.
        for w in range(1, 11):
            session.add(_pg(w, 300.0))
        await session.commit()

    def _o(side, price):
        return Outcome(name=side, price=price, point=275.5, description="Patrick Mahomes")

    snapshot = GameSnapshot(
        game_id="evt-1", sport="americanfootball_nfl",
        home_team="Miami Dolphins", away_team="New York Jets", commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", -110), _o("Under", -110)])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", 100), _o("Under", -120)])
            ]),
        ],
    )

    created = await create_matchup_candidates(session_factory, snapshot, min_edge=0.03)
    assert created == 1

    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert "position_matchup" not in (cand.angles or "")


async def test_create_matchup_candidates_batches_the_game_fetch_across_players():
    """Two players on the same slate must each get correct, independent
    splits from a single batched query, not one SELECT per player -- and the
    two players' histories must not bleed into each other's candidate."""
    from sqlalchemy import event

    from fairline.db.models import SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        for w in range(1, 11):
            session.add(_pg(w, 300.0))  # Patrick Mahomes: ten straight 300-yard games
            session.add(
                PlayerGame(
                    sport="americanfootball_nfl", season=2025, week=w,
                    game_date=NOW - timedelta(days=7 * (20 - w)),
                    player="Josh Allen", team="Buffalo Bills", opponent="Miami Dolphins",
                    position="QB", passing_yards=50.0,  # ten straight games well under
                )
            )
        await session.commit()

    def _o(side, price, player, point=275.5):
        return Outcome(name=side, price=price, point=point, description=player)

    snapshot = GameSnapshot(
        game_id="evt-multi",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _o("Over", -110, "Patrick Mahomes"), _o("Under", -110, "Patrick Mahomes"),
                    _o("Over", -110, "Josh Allen", point=95.5), _o("Under", -110, "Josh Allen", point=95.5),
                ])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _o("Over", 100, "Patrick Mahomes"), _o("Under", -120, "Patrick Mahomes"),
                    _o("Over", -120, "Josh Allen", point=95.5), _o("Under", 100, "Josh Allen", point=95.5),
                ])
            ]),
        ],
    )

    batched_game_fetches = 0

    def _count_select(conn, cursor, statement, *args, **kwargs):
        nonlocal batched_game_fetches
        if "player_games.player IN" in statement:
            batched_game_fetches += 1

    event.listen(engine.sync_engine, "before_cursor_execute", _count_select)
    try:
        created = await create_matchup_candidates(factory, snapshot, min_edge=0.03)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _count_select)

    # one batched IN-list fetch covering both players, not one query per player
    assert batched_game_fetches == 1
    assert created == 2

    async with factory() as session:
        candidates = (await session.execute(select(SteamCandidate))).scalars().all()
    by_player = {c.selection.rsplit(" ", 2)[0]: c for c in candidates}
    assert by_player["Patrick Mahomes"].selection == "Patrick Mahomes Over 275.5"
    assert by_player["Josh Allen"].selection == "Josh Allen Under 95.5"
    # each candidate's splits must reflect that player's own games, not the
    # other player's -- a batching bug that mixed the two players' rows
    # together would show a mismatched last_10 record here
    assert "last_10 10-0" in by_player["Patrick Mahomes"].rationale
    assert "last_10 0-10" in by_player["Josh Allen"].rationale
    await engine.dispose()


async def test_create_matchup_candidates_includes_position_matchup_when_resolvable(session_factory):
    """End-to-end: a resolvable opponent + position with supportive history
    produces a position_matchup angle on the candidate."""
    from fairline.db.models import SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, GameSnapshot, MarketOdds, Outcome

    async with session_factory() as session:
        for w in range(1, 11):
            session.add(_pg(w, 300.0, opponent="Las Vegas Raiders"))
        # Another QB who has faced the upcoming opponent (Buffalo Bills),
        # over the line -- this is what makes position_matchup resolvable
        # and non-degenerate.
        session.add(
            PlayerGame(
                sport="americanfootball_nfl", season=2025, week=9,
                game_date=NOW - timedelta(days=7),
                player="Josh Allen", team="Kansas City Chiefs", opponent="Buffalo Bills",
                position="QB", passing_yards=310.0,
            )
        )
        await session.commit()

    def _o(side, price):
        return Outcome(name=side, price=price, point=275.5, description="Patrick Mahomes")

    snapshot = GameSnapshot(
        game_id="evt-1", sport="americanfootball_nfl",
        home_team="Kansas City Chiefs", away_team="Buffalo Bills", commence_time=NOW,
        bookmakers=[
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", -110), _o("Under", -110)])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[_o("Over", 100), _o("Under", -120)])
            ]),
        ],
    )

    created = await create_matchup_candidates(session_factory, snapshot, min_edge=0.03)
    assert created == 1

    async with session_factory() as session:
        cand = (await session.execute(select(SteamCandidate))).scalars().one()
    assert "position_matchup" in cand.angles
    assert "position_matchup 1-0" in cand.rationale


async def test_angle_report_ignores_ungraded_and_angleless_picks(session_factory):
    from fairline.matchup import angle_report

    assert await angle_report(session_factory) == {}


class TestParseGameContext:
    def test_home_team_gets_is_home_true(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,13:00,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_home"] is True
        assert context[("BUF", 2025, 10)]["is_home"] is False

    def test_monday_and_thursday_are_primetime(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Monday,20:15,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_primetime"] is True

    def test_late_sunday_is_primetime_early_sunday_is_not(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,20:20,grass,55,8\n"
            "2025,11,KC,BUF,Sunday,13:00,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_primetime"] is True
        assert context[("KC", 2025, 11)]["is_primetime"] is False

    def test_bad_weather_flags_high_wind_or_cold(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,13:00,grass,55,20\n"
            "2025,11,KC,BUF,Sunday,13:00,grass,20,5\n"
            "2025,12,KC,BUF,Sunday,13:00,grass,60,5\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["bad_weather"] is True  # high wind
        assert context[("KC", 2025, 11)]["bad_weather"] is True  # cold
        assert context[("KC", 2025, 12)]["bad_weather"] is False

    def test_missing_temp_and_wind_is_no_bad_weather_data(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,13:00,grass,,\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["bad_weather"] is None

    def test_surface_value_is_stripped_of_stray_whitespace(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,13:00,grass ,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["surface"] == "grass"

    def test_weekday_value_is_stripped_of_stray_whitespace(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Monday ,20:15,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_primetime"] is True

    def test_sunday_at_exactly_the_primetime_hour_is_primetime(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Sunday,19:00,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_primetime"] is True

    def test_saturday_late_kickoff_is_not_primetime(self):
        from fairline.matchup import build_game_context

        csv_text = (
            "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
            "2025,10,KC,BUF,Saturday,20:15,grass,55,8\n"
        )
        context = build_game_context(csv_text)
        assert context[("KC", 2025, 10)]["is_primetime"] is False


class TestParsePlayerStatsWithContext:
    def test_context_lookup_populates_new_fields(self):
        stats_csv = (
            "season,week,player_display_name,team,opponent_team,position,passing_yards\n"
            "2025,10,Patrick Mahomes,KC,BUF,QB,310\n"
        )
        context_lookup = {
            ("KC", 2025, 10): {"is_home": True, "surface": "grass", "is_primetime": False, "bad_weather": False}
        }
        rows = parse_player_stats(stats_csv, context_lookup=context_lookup)
        assert rows[0].is_home is True
        assert rows[0].surface == "grass"
        assert rows[0].is_primetime is False
        assert rows[0].bad_weather is False

    def test_no_context_lookup_leaves_fields_null(self):
        stats_csv = (
            "season,week,player_display_name,team,opponent_team,position,passing_yards\n"
            "2025,10,Patrick Mahomes,KC,BUF,QB,310\n"
        )
        rows = parse_player_stats(stats_csv)
        assert rows[0].is_home is None
        assert rows[0].surface is None

    def test_position_is_stored_on_the_row(self):
        csv_text = (
            "season,week,player_display_name,team,opponent_team,position,passing_yards\n"
            "2025,10,Patrick Mahomes,KC,LV,QB,300.0\n"
        )
        rows = parse_player_stats(csv_text)
        assert rows[0].position == "QB"


class TestNewSplitDimensions:
    def _game(self, is_home=True, is_primetime=False, bad_weather=False, surface="grass",
              passing_yards=275.0, season=2025, week=1):
        return PlayerGame(
            sport="americanfootball_nfl", season=season, week=week,
            player="Patrick Mahomes", team="Kansas City Chiefs", opponent="Buffalo Bills",
            is_home=is_home, surface=surface, is_primetime=is_primetime, bad_weather=bad_weather,
            passing_yards=passing_yards,
        )

    def test_home_and_away_splits_present(self):
        games = [self._game(is_home=True, week=1), self._game(is_home=False, week=2, passing_yards=200.0)]
        splits = compute_prop_splits(games, "passing_yards", 250.0)
        assert splits["home"] == (1, 1)
        assert splits["away"] == (0, 1)

    def test_primetime_split(self):
        games = [self._game(is_primetime=True, week=1), self._game(is_primetime=False, week=2, passing_yards=200.0)]
        splits = compute_prop_splits(games, "passing_yards", 250.0)
        assert splits["primetime"] == (1, 1)

    def test_weather_split(self):
        games = [self._game(bad_weather=True, week=1, passing_yards=200.0), self._game(bad_weather=False, week=2)]
        splits = compute_prop_splits(games, "passing_yards", 250.0)
        assert splits["weather"] == (0, 1)

    def test_games_with_null_weather_are_excluded_from_the_weather_split(self):
        game = self._game(week=1)
        game.bad_weather = None
        splits = compute_prop_splits([game], "passing_yards", 250.0)
        assert splits["weather"] == (0, 0)

    def test_surface_split_only_present_when_upcoming_surface_given(self):
        games = [self._game(surface="grass", week=1)]
        no_surface = compute_prop_splits(games, "passing_yards", 250.0)
        assert "surface" not in no_surface
        with_surface = compute_prop_splits(games, "passing_yards", 250.0, upcoming_surface="grass")
        assert with_surface["surface"] == (1, 1)

    def test_surface_split_filters_to_matching_surface_only(self):
        games = [
            self._game(surface="grass", week=1, passing_yards=300.0),
            self._game(surface="fieldturf", week=2, passing_yards=100.0),
        ]
        splits = compute_prop_splits(games, "passing_yards", 250.0, upcoming_surface="grass")
        assert splits["surface"] == (1, 1)


class TestPositionMatchupSplit:
    def test_position_matchup_included_when_provided(self):
        games = [_pg(1, 300.0)]
        splits = compute_prop_splits(games, "passing_yards", 275.5, position_matchup=(6, 10))
        assert splits["position_matchup"] == (6, 10)

    def test_position_matchup_absent_when_not_provided(self):
        games = [_pg(1, 300.0)]
        splits = compute_prop_splits(games, "passing_yards", 275.5)
        assert "position_matchup" not in splits


async def test_opponent_position_rate_queries_across_players(session_factory):
    from fairline.matchup import _opponent_position_rate

    async with session_factory() as session:
        session.add_all([
            _pg(1, 300.0),  # Patrick Mahomes, QB, vs Las Vegas Raiders (default opponent)
            PlayerGame(
                sport="americanfootball_nfl", season=2025, week=2,
                game_date=NOW - timedelta(days=7 * 18),
                player="Josh Allen", team="Buffalo Bills", opponent="Las Vegas Raiders",
                position="QB", passing_yards=280.0,
            ),
            PlayerGame(
                sport="americanfootball_nfl", season=2025, week=3,
                game_date=NOW - timedelta(days=7 * 17),
                player="Derrick Henry", team="Baltimore Ravens", opponent="Las Vegas Raiders",
                position="RB", rushing_yards=150.0,
            ),
        ])
        await session.commit()

    async with session_factory() as session:
        rate = await _opponent_position_rate(
            session, "americanfootball_nfl", "Las Vegas Raiders", "QB", "passing_yards", 275.5
        )

    # Two QBs (Mahomes, Allen) faced the Raiders, both over 275.5. Henry's row
    # is irrelevant: he's an RB, not a QB.
    assert rate == (2, 2)


async def test_opponent_position_rate_returns_none_with_no_matching_games(session_factory):
    from fairline.matchup import _opponent_position_rate

    async with session_factory() as session:
        rate = await _opponent_position_rate(
            session, "americanfootball_nfl", "Las Vegas Raiders", "TE", "receiving_yards", 40.5
        )
    assert rate is None


def test_player_current_team_resolves_most_recent_not_fetch_order():
    from fairline.matchup import _player_current_team

    old_team_game = _pg(1, 250.0, season=2024)
    new_team_game = PlayerGame(
        sport="americanfootball_nfl", season=2025, week=5,
        game_date=NOW, player="Patrick Mahomes", team="New York Jets",
        opponent="Buffalo Bills", position="QB", passing_yards=200.0,
    )
    assert _player_current_team([old_team_game, new_team_game]) == "New York Jets"
    # Order in the fetched list must not matter.
    assert _player_current_team([new_team_game, old_team_game]) == "New York Jets"


def test_position_from_games_resolves_most_recent():
    from fairline.matchup import _position_from_games

    older = _pg(1, 250.0, season=2024, position="RB")
    newer = PlayerGame(
        sport="americanfootball_nfl", season=2025, week=5,
        game_date=NOW, player="Patrick Mahomes", team="Kansas City Chiefs",
        opponent="Buffalo Bills", position="QB", passing_yards=200.0,
    )
    assert _position_from_games([older, newer]) == "QB"
    # Order in the fetched list must not matter.
    assert _position_from_games([newer, older]) == "QB"


def test_position_from_games_returns_none_when_unresolved():
    from fairline.matchup import _position_from_games

    assert _position_from_games([]) is None


async def test_team_home_surface_reads_most_recent_home_game():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from fairline.db.models import Base
    from fairline.matchup import _team_home_surface

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        session.add_all([
            PlayerGame(sport="americanfootball_nfl", season=2024, week=1, player="X",
                       team="Kansas City Chiefs", opponent="Buffalo Bills", is_home=True, surface="turf"),
            PlayerGame(sport="americanfootball_nfl", season=2025, week=1, player="X",
                       team="Kansas City Chiefs", opponent="Buffalo Bills", is_home=True, surface="grass"),
        ])
        await session.commit()

    async with factory() as session:
        surface = await _team_home_surface(session, "Kansas City Chiefs", "americanfootball_nfl")
    assert surface == "grass"
    await engine.dispose()


async def test_team_home_surface_returns_none_with_no_home_games():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from fairline.db.models import Base
    from fairline.matchup import _team_home_surface

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        surface = await _team_home_surface(session, "Kansas City Chiefs", "americanfootball_nfl")
    assert surface is None
    await engine.dispose()


# grade_prop_picks and its selection parser held seven partial conditionals, and
# the two that matter are a losing prop and an "Under" selection: neither had
# ever been exercised, so the loss branch and the second loop iteration in
# _parse_prop_selection were dead in the suite while live in production.


def _prop_pick(**overrides):
    from fairline.db.models import Pick

    fields = dict(
        id="prop-x",
        user_id="u1",
        run_id="matchup:1",
        sport="americanfootball_nfl",
        game_id="evt-1",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW - timedelta(days=70),
        market="player_pass_yds",
        selection="Patrick Mahomes Over 275.5",
        book="draftkings",
        price=105,
        sharp_probability=0.51,
        blended_probability=0.51,
        edge_pct=0.03,
        ev_pct=0.04,
        confidence="medium",
        rationale="test",
        source="matchup",
        approved_at=NOW - timedelta(days=71),
    )
    fields.update(overrides)
    return Pick(**fields)


class TestParsePropSelection:
    def test_under_takes_the_second_loop_iteration(self):
        """Only " Over " selections had ever been parsed, so the loop never
        reached its second element and Under was untested."""
        from fairline.matchup import _parse_prop_selection

        assert _parse_prop_selection("Patrick Mahomes Under 275.5") == (
            "Patrick Mahomes",
            "Under",
            275.5,
        )

    def test_selection_naming_neither_side_returns_none(self):
        from fairline.matchup import _parse_prop_selection

        assert _parse_prop_selection("Patrick Mahomes 275.5") is None

    def test_unparseable_line_returns_none(self):
        from fairline.matchup import _parse_prop_selection

        assert _parse_prop_selection("Patrick Mahomes Over three hundred") is None


async def test_grade_prop_picks_grades_a_loss(session_factory):
    """The loss branch was never taken. A prop that misses has to write
    profit_units -1.0, not leave the pick ungraded."""
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    async with session_factory() as session:
        session.add(_pg(10, 240.0))
        session.add(_prop_pick(selection="Patrick Mahomes Over 275.5"))
        await session.commit()
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
        pg = (await session.execute(select(PlayerGame))).scalars().one()
        pick.commence_time = pg.game_date
        await session.commit()

    assert await grade_prop_picks(session_factory) == {"graded": 1, "missed": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.result == "loss"
    assert pick.profit_units == pytest.approx(-1.0)


async def test_grade_prop_picks_grades_an_under_that_wins(session_factory):
    """Under flips the diff, so a low actual is the winning side."""
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    async with session_factory() as session:
        session.add(_pg(10, 240.0))
        session.add(_prop_pick(selection="Patrick Mahomes Under 275.5"))
        await session.commit()
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
        pg = (await session.execute(select(PlayerGame))).scalars().one()
        pick.commence_time = pg.game_date
        await session.commit()

    assert await grade_prop_picks(session_factory) == {"graded": 1, "missed": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    assert pick.result == "win"


async def test_grade_prop_picks_counts_an_unparseable_selection_as_missed(session_factory):
    """A selection the parser refuses is missed, not an exception. Nothing
    retried later will make it parse."""
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    async with session_factory() as session:
        session.add(_prop_pick(selection="Patrick Mahomes 275.5"))
        await session.commit()

    assert await grade_prop_picks(session_factory) == {"graded": 0, "missed": 1}
    async with session_factory() as session:
        assert (await session.execute(select(Pick))).scalars().one().result is None


async def test_grade_prop_picks_walks_past_a_row_that_does_not_match(session_factory):
    """Two box scores for the same player: one outside the window, one inside.
    The loop has to keep going rather than taking the first row it sees."""
    from fairline.db.models import Pick
    from fairline.matchup import grade_prop_picks

    async with session_factory() as session:
        session.add(_pg(3, 999.0))   # weeks earlier, far outside the one-day window
        session.add(_pg(10, 291.0))  # the game the pick is for
        session.add(_prop_pick())
        await session.commit()
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
        rows = (await session.execute(select(PlayerGame))).scalars().all()
        target = max(rows, key=lambda r: r.game_date)
        pick.commence_time = target.game_date
        await session.commit()

    assert await grade_prop_picks(session_factory) == {"graded": 1, "missed": 0}
    async with session_factory() as session:
        pick = (await session.execute(select(Pick))).scalars().one()
    # 291 against 275.5 is a win; had it grabbed the week-3 row it would also
    # win, so assert the units came from price 105 and not from a 999 blowout
    assert pick.result == "win"
    assert pick.profit_units == pytest.approx(1.05)


async def test_grade_prop_picks_accepts_aware_datetimes_from_the_database():
    """SQLite returns naive datetimes, so every test above takes the re-stamp
    branch. Postgres returns aware ones and that path has to work too."""
    from fairline.matchup import grade_prop_picks

    pick = _prop_pick(commence_time=NOW)

    class _Row:
        player = "Patrick Mahomes"
        game_date = NOW  # tz-aware, as Postgres returns it
        passing_yards = 291.0

    class _Result:
        def __init__(self, rows):
            self._rows = rows

        def scalars(self):
            return self

        def all(self):
            return self._rows

    class _Session:
        def __init__(self):
            self._calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, _stmt):
            self._calls += 1
            return _Result([pick] if self._calls == 1 else [_Row()])

        async def commit(self):
            return None

    assert await grade_prop_picks(lambda: _Session()) == {"graded": 1, "missed": 0}
    assert pick.result == "win"


# Four more partials, all the skip-this-row side of a guard or a result bucket
# that had only ever seen one outcome.


async def test_angle_report_counts_losses_pushes_and_a_missing_clv(session_factory):
    """Every graded pick the report had seen was a win with a CLV, so the loss
    bucket, the push fall-through, and the clv-is-None skip were all dead."""
    from fairline.matchup import angle_report

    async with session_factory() as session:
        session.add(_prop_pick(id="w", angles="road_dog", result="win", profit_units=1.05, clv=0.01))
        session.add(_prop_pick(id="l", angles="road_dog", result="loss", profit_units=-1.0, clv=-0.02))
        session.add(_prop_pick(id="p", angles="road_dog", result="push", profit_units=0.0, clv=None))
        await session.commit()

    report = await angle_report(session_factory)

    assert report["road_dog"]["count"] == 3
    assert report["road_dog"]["wins"] == 1
    assert report["road_dog"]["losses"] == 1
    # the push is counted and banked but is neither a win nor a loss
    assert report["road_dog"]["units"] == pytest.approx(0.05)
    # averaged over the two picks that have one, not over all three
    assert report["road_dog"]["avg_clv"] == pytest.approx(-0.005)


def test_game_context_skips_a_row_with_a_blank_team_code():
    """A blank home or away code would otherwise key the context dict on "",
    which then matches every player whose team lookup failed."""
    from fairline.matchup import build_game_context

    csv_text = (
        "season,week,home_team,away_team,weekday,gametime,surface,temp,wind\n"
        "2025,10,KC,,Sunday,13:00,grass,55,8\n"
    )
    context = build_game_context(csv_text)

    assert ("KC", 2025, 10) in context
    assert ("", 2025, 10) not in context
    assert len(context) == 1


def test_parse_player_stats_skips_an_unknown_team_code():
    """NFL_TEAMS is the whitelist. A relocation or a typo upstream should drop
    the row rather than store a null team."""
    csv_text = (
        "player_display_name,position,recent_team,opponent_team,season,week,"
        "passing_yards,rushing_yards,receiving_yards,receptions\n"
        "Patrick Mahomes,QB,KC,LV,2025,10,291,12,,\n"
        "Someone Else,QB,ZZZ,LV,2025,10,250,0,,\n"
    )
    rows = parse_player_stats(csv_text, {("KC", 2025, 10): NOW, ("ZZZ", 2025, 10): NOW})

    assert [r.player for r in rows] == ["Patrick Mahomes"]


def test_parse_player_stats_skips_a_row_with_no_numeric_stats():
    """Non-numeric in every stat column is the same as an empty row: there is
    nothing to grade a prop against."""
    csv_text = (
        "player_display_name,position,recent_team,opponent_team,season,week,"
        "passing_yards,rushing_yards,receiving_yards,receptions\n"
        "Patrick Mahomes,QB,KC,LV,2025,10,291,12,,\n"
        "Ghost Player,QB,KC,LV,2025,10,n/a,n/a,n/a,n/a\n"
    )
    rows = parse_player_stats(csv_text, {("KC", 2025, 10): NOW})

    assert [r.player for r in rows] == ["Patrick Mahomes"]


def test_splits_use_the_opponent_passed_in_rather_than_the_last_one_played():
    """Every existing call let opponent default to None, so the branch that
    honours an explicit opponent was never taken. create_matchup_candidates
    passes the upcoming opponent, so that is the production path: the
    vs_opponent split has to be about who is next, not who was last."""
    games = [
        _pg(10, 300.0, opponent="Las Vegas Raiders"),
        _pg(9, 310.0, opponent="Denver Broncos"),
        _pg(8, 200.0, opponent="Denver Broncos"),
    ]

    inferred = compute_prop_splits(games, "passing_yards", 275.5)
    explicit = compute_prop_splits(games, "passing_yards", 275.5, opponent="Denver Broncos")

    # most recent game is week 10 against the Raiders, so the default infers them
    assert inferred["vs_opponent"] == (1, 1)
    # passed explicitly, it pools the two Denver games: one over 275.5, one under
    assert explicit["vs_opponent"] == (1, 2)


def test_splits_with_no_played_games_are_all_empty():
    """No box scores at all: every split is (0, 0) rather than an IndexError on
    played[0]."""
    splits = compute_prop_splits([], "passing_yards", 275.5)

    assert splits["last_5"] == (0, 0)
    assert splits["season"] == (0, 0)
    assert splits["vs_opponent"] == (0, 0)


def test_combine_splits_falls_back_to_the_market_when_no_split_has_attempts():
    """Zero total weight means no split carried any information. Returning the
    market number is the humility clause: with nothing to say, say what the
    market says rather than dividing by zero."""
    splits = {"last_5": (0, 0), "season": (0, 0), "vs_opponent": (0, 0)}

    assert combine_splits(splits, base_rate=0.5, market_fair=0.53) == 0.53


# The last four partials in matchup.py, all inside create_matchup_candidates.
# Each is an early exit the happy-path tests never reach, and each one is the
# difference between queueing a candidate and queueing nothing.


def _prop_outcome(side, price, player, point=275.5):
    from fairline.state import Outcome

    return Outcome(name=side, price=price, point=point, description=player)


def _prop_snapshot(bookmakers):
    from fairline.state import GameSnapshot

    return GameSnapshot(
        game_id="evt-guard",
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=NOW,
        bookmakers=bookmakers,
    )


async def test_create_matchup_candidates_returns_zero_without_opening_a_session(
    session_factory,
):
    """No sharp book means no fair number to compare retail against, so there is
    nothing to have an edge over.

    Asserting on the return value alone does not test this guard: without it the
    loop finds nothing and still returns 0. What the guard actually buys is not
    opening a session, so that is what is asserted.
    """
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, MarketOdds

    opened = 0

    def _counting_factory():
        nonlocal opened
        opened += 1
        return session_factory()

    snapshot = _prop_snapshot(
        [
            BookmakerOdds(
                key="draftkings",
                title="DK",
                markets=[
                    MarketOdds(
                        key="player_pass_yds",
                        outcomes=[
                            _prop_outcome("Over", 100, "Patrick Mahomes"),
                            _prop_outcome("Under", -120, "Patrick Mahomes"),
                        ],
                    )
                ],
            )
        ]
    )

    assert await create_matchup_candidates(_counting_factory, snapshot) == 0
    assert opened == 0, "bailed out but still opened a database session"


async def test_create_matchup_candidates_skips_a_retail_point_the_sharp_book_does_not_price(
    session_factory,
):
    """Retail hanging 250.5 while the sharp book prices 275.5 is not an edge, it
    is a different bet. fair_by_key is keyed on the point, so the lookup misses.

    The player is also priced at 275.5 so that players_needed includes him and
    his history loads. Without that the next guard (no box scores) catches the
    250.5 pair first and this one is untestable: two guards in sequence, and the
    second masks the removal of the first.
    """
    from fairline.db.models import SteamCandidate
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, MarketOdds

    async with session_factory() as session:
        for w in range(1, 11):
            session.add(_pg(w, 300.0))
        await session.commit()

    snapshot = _prop_snapshot(
        [
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _prop_outcome("Over", -110, "Patrick Mahomes", point=275.5),
                    _prop_outcome("Under", -110, "Patrick Mahomes", point=275.5),
                ])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _prop_outcome("Over", 100, "Patrick Mahomes", point=275.5),
                    _prop_outcome("Under", -120, "Patrick Mahomes", point=275.5),
                    _prop_outcome("Over", 100, "Patrick Mahomes", point=250.5),
                    _prop_outcome("Under", -120, "Patrick Mahomes", point=250.5),
                ])
            ]),
        ]
    )

    await create_matchup_candidates(session_factory, snapshot)

    async with session_factory() as session:
        rows = (await session.execute(select(SteamCandidate))).scalars().all()
    # whatever happens with the priced point, the unpriced one must not queue
    assert not [r for r in rows if "250.5" in r.selection]


async def test_create_matchup_candidates_skips_a_player_with_no_box_scores(
    session_factory,
):
    """Both books price the same prop, so the lookup hits, but there is no
    history to build splits from. Skipped rather than queued off a (0, 0)."""
    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, MarketOdds

    snapshot = _prop_snapshot(
        [
            BookmakerOdds(key="pinnacle", title="P", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _prop_outcome("Over", -110, "Nobody Onrecord"),
                    _prop_outcome("Under", -110, "Nobody Onrecord"),
                ])
            ]),
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="player_pass_yds", outcomes=[
                    _prop_outcome("Over", 100, "Nobody Onrecord"),
                    _prop_outcome("Under", -120, "Nobody Onrecord"),
                ])
            ]),
        ]
    )

    assert await create_matchup_candidates(session_factory, snapshot) == 0


async def test_create_matchup_candidates_skips_the_history_query_when_nothing_matches():
    """Sharp prices 275.5, retail only hangs 250.5, so no pair is both priced
    and a known prop market and players_needed comes out empty.

    Like the no-sharp-price guard, this one changes no return value: an empty
    IN () clause is valid SQL that returns nothing. What it avoids is the query,
    so the test counts PlayerGame selects rather than asserting on the result.
    """
    from sqlalchemy import event

    from fairline.matchup import create_matchup_candidates
    from fairline.state import BookmakerOdds, MarketOdds

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async with factory() as session:
        for w in range(1, 11):
            session.add(_pg(w, 300.0))
        await session.commit()

    history_queries = 0

    def _count(conn, cursor, statement, *args, **kwargs):
        nonlocal history_queries
        # _team_home_surface reads player_games before the guard, so count only
        # the batched lookup, which is the one keyed on a player list.
        low = statement.lower()
        if "player_games" in low and "select" in low and "player" in low and " in (" in low:
            history_queries += 1

    event.listen(engine.sync_engine, "before_cursor_execute", _count)
    try:
        snapshot = _prop_snapshot(
            [
                BookmakerOdds(key="pinnacle", title="P", markets=[
                    MarketOdds(key="player_pass_yds", outcomes=[
                        _prop_outcome("Over", -110, "Patrick Mahomes", point=275.5),
                        _prop_outcome("Under", -110, "Patrick Mahomes", point=275.5),
                    ])
                ]),
                BookmakerOdds(key="draftkings", title="DK", markets=[
                    MarketOdds(key="player_pass_yds", outcomes=[
                        _prop_outcome("Over", 100, "Patrick Mahomes", point=250.5),
                        _prop_outcome("Under", -120, "Patrick Mahomes", point=250.5),
                    ])
                ]),
            ]
        )
        assert await create_matchup_candidates(factory, snapshot) == 0
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", _count)
        await engine.dispose()

    assert history_queries == 0, "queried player history with nothing to look up"


def test_a_sunday_game_with_an_unreadable_kickoff_is_not_primetime():
    from fairline.matchup import build_game_context

    header = (
        "game_id,season,week,gameday,weekday,gametime,home_team,away_team,"
        "home_score,away_score,spread_line,total_line\n"
    )
    csv_text = (
        header
        + "2025_10_LV_KC,2025,10,2025-11-09,Sunday,,KC,LV,27,20,3.5,44.5\n"
        + "2025_11_DEN_KC,2025,11,2025-11-16,Sunday,20:20,KC,DEN,24,21,2.5,41.0\n"
    )

    context = build_game_context(csv_text)

    # A blank gametime is normal in the feed for a game not yet scheduled.
    # Guessing primetime from a missing time would label a 1pm kickoff as a
    # night game, which is a real input to the prop model.
    assert context[("KC", 2025, 10)]["is_primetime"] is False
    assert context[("KC", 2025, 11)]["is_primetime"] is True


def test_a_player_row_with_an_unreadable_week_is_skipped():
    from fairline.matchup import parse_player_stats

    header = (
        "player_display_name,position,team,opponent_team,season,week,passing_yards\n"
    )
    csv_text = (
        header
        + "Patrick Mahomes,QB,KC,LV,2025,wk10,312\n"
        + "Patrick Mahomes,QB,KC,LV,2025,11,287\n"
    )

    rows = parse_player_stats(csv_text, {}, {})

    # season and week are the join key into the game context, so a row that
    # cannot produce them has nothing to attach and would land with a blank
    # context that reads as a real one.
    assert [r.week for r in rows] == [11]
