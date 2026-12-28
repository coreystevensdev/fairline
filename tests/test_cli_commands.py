"""The CLI command bodies.

test_cli_dispatch proves argv reaches the right function with the right
arguments. This file is about what those functions then do: the API requests
they decline to make, the loop that has to exit under --once, and the two
report printers that format a None average.

Everything is patched at its source module, because each command imports
inside its own body and `from X import y` resolves X.y at call time.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import fairline.__main__ as cli
from fairline.db.models import Base, MlbPlayerGame, NbaPlayerGame, NhlPlayerGame
from fairline.state import GameSnapshot

NOW = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
async def factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def use_factory(monkeypatch, factory):
    monkeypatch.setattr("fairline.db.session.get_session_factory", lambda: factory)
    return factory


def _game(game_id="g1", sport="americanfootball_nfl", hours=2) -> GameSnapshot:
    return GameSnapshot(
        game_id=game_id,
        sport=sport,
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=datetime.now(timezone.utc) + timedelta(hours=hours),
        bookmakers=[],
    )


async def test_fetch_odds_for_all_costs_one_request_per_league(monkeypatch):
    asked = []

    async def fake_fetch_odds(client, sport):
        asked.append(sport)
        return [_game(game_id=f"{sport}-1", sport=sport)]

    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", fake_fetch_odds)

    async with httpx.AsyncClient() as client:
        games = await cli._fetch_odds_for(client, "all")

    # The --sport help text promises exactly this cost, and the Odds API quota
    # is the thing that runs out first.
    assert asked == cli.SPORT_CHOICES
    assert len(games) == len(cli.SPORT_CHOICES)

    asked.clear()
    async with httpx.AsyncClient() as client:
        await cli._fetch_odds_for(client, "basketball_nba")
    assert asked == ["basketball_nba"]


async def test_watch_runs_one_cycle_under_once_and_never_sleeps(
    monkeypatch, use_factory, capsys
):
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_odds", _odds_returning([_game()])
    )
    monkeypatch.setattr(
        "fairline.steam.games_in_window", lambda games, now, window_hours: games
    )
    monkeypatch.setattr("fairline.steam.record_snapshots", _async_returning(4))
    monkeypatch.setattr("fairline.steam.scan_recent_steam", _async_returning([]))

    await cli._watch(120, 3.0, True, "americanfootball_nfl")

    # --once is the cron mode. A cycle that falls through to the sleep would
    # leave a cron job running until the next one overlaps it.
    assert slept == []
    assert "games=1 rows=4 steam=0 candidates=0" in capsys.readouterr().out


async def test_watch_with_no_games_in_window_writes_nothing(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_odds", _odds_returning([_game(hours=40)])
    )
    monkeypatch.setattr(
        "fairline.steam.games_in_window", lambda games, now, window_hours: []
    )

    wrote = []

    async def must_not_run(*args, **kwargs):
        wrote.append(args)
        return 0

    monkeypatch.setattr("fairline.steam.record_snapshots", must_not_run)

    await cli._watch(120, 3.0, False, "americanfootball_nfl")

    assert "no games within 3.0h; exiting" in capsys.readouterr().out
    assert wrote == []


async def _no_route(self, url, **kwargs):
    raise httpx.ConnectError("no route to host")


def _answers(status: int):
    async def post(self, url, **kwargs):
        return httpx.Response(status, request=httpx.Request("POST", url))

    return post


@pytest.mark.parametrize(
    "post,logged",
    [
        pytest.param(_answers(200), [], id="delivered"),
        # what Slack and Discord answer once a webhook has been deleted
        pytest.param(_answers(404), ["webhook refused the alert: 404"], id="refused"),
        pytest.param(_no_route, ["webhook post failed: no route to host"], id="unreachable"),
    ],
)
async def test_watch_goes_on_and_logs_an_alert_the_webhook_lost(
    monkeypatch, use_factory, capsys, caplog, post, logged
):
    monkeypatch.setenv("FAIRLINE_WEBHOOK_URL", "https://hooks.example.invalid/token-that-must-not-leak")
    monkeypatch.setattr("asyncio.sleep", _async_returning(None))
    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_odds", _odds_returning([_game()])
    )
    monkeypatch.setattr(
        "fairline.steam.games_in_window", lambda games, now, window_hours: games
    )
    monkeypatch.setattr("fairline.steam.record_snapshots", _async_returning(1))
    monkeypatch.setattr("fairline.steam.scan_recent_steam", _async_returning(["evt"]))
    monkeypatch.setattr("fairline.steam.create_steam_candidates", _async_returning(1))
    monkeypatch.setattr(
        "fairline.steam.format_steam_event", lambda e: "KC -3.5 moved 1.0"
    )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    await cli._watch(120, 3.0, True, "americanfootball_nfl")

    # The webhook is a courtesy. Losing it must not cost the line snapshots
    # the cycle already wrote, so the event still prints.
    assert "KC -3.5 moved 1.0" in capsys.readouterr().out
    assert [r.getMessage() for r in caplog.records if r.name == cli.logger.name] == logged
    # a Slack or Discord webhook's address is its password
    assert "token-that-must-not-leak" not in caplog.text


def _async_returning(value):
    async def fn(*args, **kwargs):
        return value

    return fn


def _odds_returning(games):
    async def fn(client, sport):
        return games

    return fn


def _prop_pick(pid, game_id, hours_out, market="player_pass_yds"):
    from fairline.db.models import Pick

    kickoff = datetime.now(timezone.utc) + timedelta(hours=hours_out)
    return Pick(
        id=pid,
        user_id="u1",
        run_id="r1",
        sport="americanfootball_nfl",
        game_id=game_id,
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=kickoff,
        market=market,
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
        approved_at=kickoff - timedelta(hours=3),
    )


async def test_settle_only_buys_props_for_events_inside_the_window(
    monkeypatch, use_factory, capsys
):
    async with use_factory() as session:
        session.add(_prop_pick("inside", "evt-soon", hours_out=0.2))
        session.add(_prop_pick("outside", "evt-later", hours_out=48))
        session.add(_prop_pick("spread", "evt-spread", hours_out=0.2, market="spreads"))
        await session.commit()

    asked = []

    async def fake_event_props(client, sport, game_id, **kwargs):
        asked.append(game_id)
        return None

    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", _odds_returning([]))
    monkeypatch.setattr("fairline.clients.odds_api.fetch_event_props", fake_event_props)
    monkeypatch.setattr(
        "fairline.clv.settle_closing_lines",
        _async_returning({"settled": 2, "missed": 0, "pending": 1}),
    )

    await cli._settle(30, "americanfootball_nfl")

    # One request per event, so the window and the prop-market filter are both
    # spend decisions. A spreads pick is settled by the game-line path and must
    # not trigger a props request of its own.
    assert asked == ["evt-soon"]
    out = capsys.readouterr().out
    assert "settled=2 missed=0 pending=1" in out
    assert "props_settled=0" in out


async def test_settle_skips_rows_a_real_database_cannot_produce(
    monkeypatch, use_factory
):
    """commence_time is NOT NULL and Postgres returns aware values.

    Neither row below can come from SQLite, so the guards that handle them are
    only reachable through a stubbed session. They are still the guards that
    keep a deploy against Postgres from comparing aware to naive.
    """
    aware = datetime.now(timezone.utc) + timedelta(hours=48)
    rows = [
        ("evt-null", "americanfootball_nfl", None),
        ("evt-aware", "americanfootball_nfl", aware),
    ]

    class _Result:
        def all(self):
            return rows

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def execute(self, *a, **kw):
            return _Result()

        async def commit(self):
            pass

    monkeypatch.setattr(
        "fairline.db.session.get_session_factory", lambda: lambda: _Session()
    )
    asked = []

    async def fake_event_props(client, sport, game_id, **kwargs):
        asked.append(game_id)
        return None

    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", _odds_returning([]))
    monkeypatch.setattr("fairline.clients.odds_api.fetch_event_props", fake_event_props)
    monkeypatch.setattr(
        "fairline.clv.settle_closing_lines",
        _async_returning({"settled": 0, "missed": 0, "pending": 0}),
    )
    monkeypatch.setattr(
        "fairline.props.settle_prop_picks",
        _async_returning({"settled": 0, "point_moved": 0, "missed": 0, "pending": 0}),
    )

    await cli._settle(30, "americanfootball_nfl")

    # Null commence is unusable and the aware row is 48h out, so neither
    # should buy a request.
    assert asked == []


async def test_grade_fans_out_across_every_league(monkeypatch, use_factory, capsys):
    asked = []

    async def fake_scores(client, sport, days_from):
        asked.append((sport, days_from))
        return [f"{sport}-score"]

    recorded = []

    async def fake_record(scores, factory, sport):
        recorded.append(sport)
        return len(scores)

    monkeypatch.setattr("fairline.clients.odds_api.fetch_scores", fake_scores)
    monkeypatch.setattr("fairline.trends.record_game_results", fake_record)
    monkeypatch.setattr(
        "fairline.clv.grade_results",
        _async_returning({"graded": 3, "pending": 1, "missed": 0}),
    )
    monkeypatch.setattr(
        "fairline.matchup.grade_prop_picks",
        _async_returning({"graded": 2, "missed": 1}),
    )

    await cli._grade(3, "all")

    assert [s for s, _ in asked] == cli.SPORT_CHOICES
    assert recorded == cli.SPORT_CHOICES
    # results_recorded sums across leagues rather than reporting the last one
    assert f"results_recorded={len(cli.SPORT_CHOICES)}" in capsys.readouterr().out


async def test_props_prints_each_edge_and_counts_them(monkeypatch, capsys):
    from fairline.props import PropEdge

    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_odds",
        _odds_returning([_game("evt-1"), _game("evt-2", hours=3)]),
    )

    async def fake_event_props(client, sport, game_id, markets=None):
        return None if game_id == "evt-2" else _game(game_id)

    monkeypatch.setattr("fairline.clients.odds_api.fetch_event_props", fake_event_props)
    monkeypatch.setattr(
        "fairline.props.find_prop_edges",
        lambda snap, min_edge: [
            PropEdge(
                market="player_pass_yds",
                player="Patrick Mahomes",
                point=275.5,
                side="Over",
                book="draftkings",
                price=105,
                fair_prob=0.52,
                implied_prob=0.488,
                edge_pct=0.032,
            )
        ],
    )

    await cli._props("americanfootball_nfl", "player_pass_yds", 0.03, 5)

    out = capsys.readouterr().out
    assert "Patrick Mahomes Over 275.5" in out
    assert "+105 at draftkings" in out
    # evt-2 had no props, so two events yielded one edge
    assert "events=2 edges=1" in out


_GAMES_CSV = (
    "game_id,season,week,gameday,home_team,away_team,"
    "home_score,away_score,spread_line,total_line\n"
    "2024_10_LV_KC,2024,10,2024-11-09,KC,LV,27,20,3.5,44.5\n"
    "2025_10_LV_KC,2025,10,2025-11-09,KC,LV,24,21,1.5,43.0\n"
)


@pytest.mark.asyncio
@pytest.mark.respx
async def test_backfill_nfl_writes_only_the_requested_seasons(
    monkeypatch, use_factory, capsys, respx_mock
):
    from fairline.db.models import GameResult
    from fairline.sim import NFLVERSE_GAMES_URL

    respx_mock.get(NFLVERSE_GAMES_URL).mock(
        return_value=httpx.Response(200, text=_GAMES_CSV)
    )

    await cli._backfill_nfl([2025])

    async with use_factory() as session:
        stored = (await session.execute(select(GameResult))).scalars().all()

    # The feed carries every season nflverse has. Importing all of them on a
    # --seasons 2025 run would silently widen what the model trains on.
    assert [r.game_id for r in stored] == ["2025_10_LV_KC"]
    assert "backfilled 1 games for seasons [2025]" in capsys.readouterr().out


def _player_game(season: int):
    from fairline.db.models import PlayerGame

    # id is an autoincrement integer, so it is the database's to assign.
    return PlayerGame(
        sport="americanfootball_nfl",
        season=season,
        week=10,
        player="Patrick Mahomes",
        team="Kansas City Chiefs",
        opponent="Las Vegas Raiders",
    )


@pytest.mark.asyncio
@pytest.mark.respx
async def test_backfill_players_replaces_a_season_rather_than_appending(
    monkeypatch, use_factory, capsys, respx_mock
):
    from fairline.db.models import PlayerGame
    from fairline.matchup import PLAYER_STATS_URL
    from fairline.sim import NFLVERSE_GAMES_URL

    # One good row and one with a non-numeric week: the lookup build has to
    # skip the bad row rather than abort the whole season.
    bad_row_csv = (
        _GAMES_CSV + "2025_xx_LV_KC,2025,week-ten,2025-11-16,KC,LV,10,7,1.0,40.0\n"
    )
    respx_mock.get(NFLVERSE_GAMES_URL).mock(
        return_value=httpx.Response(200, text=bad_row_csv)
    )
    respx_mock.get(PLAYER_STATS_URL.format(season=2025)).mock(
        return_value=httpx.Response(200, text="player,team\n")
    )

    calls = {"n": 0}

    def fake_parse(text, date_lookup, context_lookup):
        calls["n"] += 1
        return [
            _player_game(2025),
            _player_game(2025),
        ]

    monkeypatch.setattr("fairline.matchup.parse_player_stats", fake_parse)

    await cli._backfill_players([2025])
    await cli._backfill_players([2025])

    async with use_factory() as session:
        rows = (await session.execute(select(PlayerGame))).scalars().all()

    # Re-running a season is routine when the feed is revised. Without the
    # delete it would double every player's game count.
    assert len(rows) == 2
    assert "backfilled 2 player games" in capsys.readouterr().out


async def test_a_night_game_prop_grades_against_the_backfilled_box_score(
    use_factory, respx_mock
):
    from fairline.matchup import PLAYER_STATS_URL, grade_prop_picks
    from fairline.sim import NFLVERSE_GAMES_URL

    respx_mock.get(NFLVERSE_GAMES_URL).mock(
        return_value=httpx.Response(200, text=_GAMES_CSV)
    )
    respx_mock.get(PLAYER_STATS_URL.format(season=2025)).mock(
        return_value=httpx.Response(
            200,
            text="season,week,player_display_name,position,team,opponent_team,passing_yards\n"
            "2025,10,Patrick Mahomes,QB,KC,LV,291\n",
        )
    )
    await cli._backfill_players([2025])

    pick = _prop_pick("p1", "evt-1", hours_out=0)
    # 8:20 pm Eastern on November 9, the date nflverse gives this game
    pick.commence_time = datetime(2025, 11, 10, 1, 20, tzinfo=timezone.utc)
    async with use_factory() as session:
        session.add(pick)
        await session.commit()

    assert await grade_prop_picks(use_factory) == {"graded": 1, "missed": 0}


async def test_backfill_mlb_players_persists_what_the_client_returns(
    monkeypatch, use_factory, capsys
):
    rows = [
        MlbPlayerGame(
            season=2024,
            game_date=datetime(2024, 4, 13, tzinfo=timezone.utc),
            player="Aaron Judge",
            team="New York Yankees",
            opponent="Boston Red Sox",
            is_home=True,
            day_night="day",
            hits=2,
            total_bases=5,
            strikeouts=1,
        )
    ]
    monkeypatch.setattr(
        "fairline.mlb_stats.fetch_mlb_batter_games", _async_returning(rows)
    )

    await cli._backfill_mlb_players("2024-04-01", "2024-04-30")

    async with use_factory() as session:
        stored = (await session.execute(select(MlbPlayerGame))).scalars().all()
    assert [r.player for r in stored] == ["Aaron Judge"]
    assert (
        "backfilled 1 MLB batter games from 2024-04-01 to 2024-04-30"
        in capsys.readouterr().out
    )


async def test_backfill_nhl_players_persists_what_the_client_returns(
    monkeypatch, use_factory, capsys
):
    rows = [
        NhlPlayerGame(
            season="20252026",
            game_date=datetime(2025, 12, 1, tzinfo=timezone.utc),
            player="Connor McDavid",
            team="EDM",
            opponent="CGY",
            is_home=True,
            goals=1,
            assists=2,
            shots_on_goal=4,
        )
    ]
    monkeypatch.setattr(
        "fairline.nhl_stats.fetch_nhl_skater_games", _async_returning(rows)
    )

    await cli._backfill_nhl_players("EDM", "20252026")

    async with use_factory() as session:
        stored = (await session.execute(select(NhlPlayerGame))).scalars().all()
    assert [r.player for r in stored] == ["Connor McDavid"]
    assert (
        "backfilled 1 NHL skater games for EDM season 20252026"
        in capsys.readouterr().out
    )


PLAYER_BACKFILLS = [
    pytest.param(
        "fairline.mlb_stats.fetch_mlb_batter_games",
        lambda: cli._backfill_mlb_players("2025-12-01", "2025-12-01"),
        MlbPlayerGame,
        {"day_night": "day"},
        id="mlb",
    ),
    pytest.param(
        "fairline.nhl_stats.fetch_nhl_skater_games",
        lambda: cli._backfill_nhl_players("EDM", "20252026"),
        NhlPlayerGame,
        {},
        id="nhl",
    ),
    pytest.param(
        "fairline.nba_stats.fetch_nba_player_games",
        lambda: cli._backfill_nba_players("2025-26", None),
        NbaPlayerGame,
        {},
        id="nba",
    ),
]


@pytest.mark.parametrize("fetch,load,table,extra", PLAYER_BACKFILLS)
async def test_loading_games_again_replaces_only_those_games(
    monkeypatch, use_factory, fetch, load, table, extra
):
    def game(team, day):
        return table(
            season=2025,
            game_date=datetime(2025, 12, day, tzinfo=timezone.utc),
            player="Sam Carter",
            team=team,
            opponent="CGY",
            is_home=True,
            **extra,
        )

    async with use_factory() as session:
        session.add_all([game("EDM", 2), game("SEA", 1)])
        await session.commit()

    for _ in range(2):
        monkeypatch.setattr(fetch, _async_returning([game("EDM", 1)]))
        await load()

    async with use_factory() as session:
        stored = (await session.execute(select(table.team, table.game_date))).all()
    # "last 10" is the newest ten rows, so a second copy of each game makes it five
    assert sorted((team, day.day) for team, day in stored) == [("EDM", 1), ("EDM", 2), ("SEA", 1)]


@pytest.mark.parametrize("fetch,load,table,extra", PLAYER_BACKFILLS)
async def test_a_backfill_that_finds_no_games_is_not_an_error(
    monkeypatch, use_factory, capsys, fetch, load, table, extra
):
    monkeypatch.setattr(fetch, _async_returning([]))

    await load()

    assert "backfilled 0 " in capsys.readouterr().out


async def test_angles_reports_nothing_before_any_pick_is_graded(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr("fairline.matchup.angle_report", _async_returning({}))

    await cli._angles()

    assert "no graded matchup picks yet" in capsys.readouterr().out


async def test_angles_prints_na_for_an_angle_with_no_clv(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr(
        "fairline.matchup.angle_report",
        _async_returning(
            {
                "rest_edge": {
                    "wins": 3,
                    "losses": 1,
                    "units": 1.84,
                    "avg_clv": 0.0121,
                    "count": 4,
                },
                "pace_up": {
                    "wins": 1,
                    "losses": 1,
                    "units": -0.05,
                    "avg_clv": None,
                    "count": 2,
                },
            }
        ),
    )

    await cli._angles()

    out = capsys.readouterr().out
    # An angle whose picks all settled without a closing line has avg_clv None,
    # and "+.4f" on None raises. The n/a branch is the only thing between a
    # real data state and a crashed report.
    assert "pace_up: 1-1 units=-0.05 avg_clv=n/a n=2" in out
    assert "rest_edge: 3-1 units=+1.84 avg_clv=+0.0121 n=4" in out


async def test_agents_reports_nothing_before_any_pick_settles(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr("fairline.clv.agent_report", _async_returning({}))

    await cli._agents()

    assert "no settled picks yet" in capsys.readouterr().out


async def test_agents_prints_a_row_per_source(monkeypatch, use_factory, capsys):
    monkeypatch.setattr(
        "fairline.clv.agent_report",
        _async_returning(
            {
                "matchup": {
                    "record": "5-2-0",
                    "avg_clv": 0.0188,
                    "profit_units": 2.73,
                    "count": 7,
                }
            }
        ),
    )

    await cli._agents()

    assert "matchup: 5-2-0 avg_clv=+0.0188 units=+2.73 n=7" in capsys.readouterr().out


async def test_sim_report_prints_na_for_an_empty_bucket(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr(
        "fairline.clv.sim_clv_report",
        _async_returning(
            {
                "agree": {"count": 4, "avg_clv": 0.0204, "profit_units": 1.5},
                "disagree": {"count": 0, "avg_clv": None, "profit_units": 0.0},
            }
        ),
    )

    await cli._sim_report(0.02)

    out = capsys.readouterr().out
    # Same None-formatting trap as _angles, and an empty bucket is the normal
    # state early on rather than an edge case.
    assert "disagree: count=0 avg_clv=n/a profit_units=+0.00" in out
    assert "agree: count=4 avg_clv=+0.0204 profit_units=+1.50" in out


async def test_seed_demo_says_so_when_rows_already_exist(
    monkeypatch, use_factory, capsys
):
    monkeypatch.setattr(
        "fairline.seed.seed_demo", _async_returning({"picks": 0, "candidates": 0})
    )

    await cli._seed_demo(False)

    out = capsys.readouterr().out
    assert "demo rows already present, nothing written" in out
    assert "sample data" not in out


async def test_seed_demo_reports_what_it_wrote(monkeypatch, use_factory, capsys):
    monkeypatch.setattr(
        "fairline.seed.seed_demo", _async_returning({"picks": 6, "candidates": 3})
    )

    await cli._seed_demo(True)

    out = capsys.readouterr().out
    assert "wrote 6 picks and 3 candidates" in out
    assert "label these rows as sample data" in out


async def test_create_user_prints_the_key_and_stores_only_its_hash(use_factory, capsys):
    from fairline.db.models import User

    await cli._create_user("marcus@example.com")

    out = capsys.readouterr().out
    key = next(
        line.split("=", 1)[1]
        for line in out.splitlines()
        if line.startswith("api_key=")
    )
    assert key.startswith("fl_")

    async with use_factory() as session:
        user = (await session.execute(select(User))).scalars().one()

    # The printed key is the only copy that ever exists. If the plaintext
    # reached the row, a database read would be enough to authenticate.
    assert user.api_key_hash is not None
    assert user.api_key_hash != key
    assert key not in str(user.api_key_hash)
    assert "only its hash is kept" in out


async def test_watch_sleeps_between_cycles_when_not_running_once(
    monkeypatch, use_factory, capsys
):
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    cycles = {"n": 0}

    async def odds(client, sport):
        cycles["n"] += 1
        return [_game()] if cycles["n"] == 1 else []

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", odds)
    monkeypatch.setattr(
        "fairline.steam.games_in_window", lambda games, now, window_hours: games
    )
    monkeypatch.setattr("fairline.steam.record_snapshots", _async_returning(2))
    monkeypatch.setattr("fairline.steam.scan_recent_steam", _async_returning(["evt"]))
    monkeypatch.setattr("fairline.steam.create_steam_candidates", _async_returning(1))
    monkeypatch.setattr(
        "fairline.steam.format_steam_event", lambda e: "KC -3.5 moved 1.0"
    )
    monkeypatch.delenv("FAIRLINE_WEBHOOK_URL", raising=False)

    await cli._watch(45, 3.0, False, "americanfootball_nfl")

    # Two cycles: the first finds a game and sleeps, the second finds none and
    # exits. Without the sleep this is a hot loop on the Odds API quota.
    assert slept == [45]
    assert cycles["n"] == 2
    # And with no webhook configured the event still prints to stdout.
    assert "KC -3.5 moved 1.0" in capsys.readouterr().out


def _refused(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://api.the-odds-api.com/v4/sports/x/odds/")
    return httpx.HTTPStatusError(str(status), request=request, response=httpx.Response(status, request=request))


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(_refused(429), id="rate-limited"),
        pytest.param(_refused(503), id="server-error"),
        pytest.param(httpx.ReadTimeout("timed out"), id="timeout"),
        pytest.param(json.JSONDecodeError("Expecting value", "<html>", 0), id="error-page-with-a-200"),
    ],
)
async def test_watch_waits_out_a_failure_that_can_pass(monkeypatch, use_factory, caplog, failure):
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    answers = [failure, []]

    async def odds(client, sport):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", odds)

    await cli._watch(45, 3.0, False, "americanfootball_nfl")

    assert answers == [], "the loop never polled again"
    assert slept == [45]
    assert str(failure) in caplog.text


@pytest.mark.parametrize(
    "status,once",
    [
        pytest.param(401, False, id="refused-key"),
        pytest.param(403, False, id="forbidden"),
        pytest.param(422, False, id="bad-request"),
        # the next try belongs to cron, which only reports a run that fails
        pytest.param(429, True, id="rate-limited-under-cron"),
    ],
)
async def test_watch_stops_when_waiting_here_would_not_help(monkeypatch, use_factory, status, once):
    answers = [_refused(status)]

    async def odds(client, sport):
        raise answers.pop()

    monkeypatch.setattr("asyncio.sleep", _async_returning(None))
    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", odds)

    with pytest.raises(httpx.HTTPStatusError):
        await cli._watch(45, 3.0, once, "americanfootball_nfl")


async def test_settle_passes_the_fetched_snapshots_to_the_prop_settler(
    monkeypatch, use_factory, capsys
):
    async with use_factory() as session:
        session.add(_prop_pick("inside", "evt-soon", hours_out=0.2))
        await session.commit()

    snap = _game("evt-soon")
    received = []

    async def fake_settle_props(snapshots, factory, window_minutes):
        received.extend(snapshots)
        return {"settled": 1, "point_moved": 0, "missed": 0, "pending": 0}

    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", _odds_returning([]))
    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_event_props", _async_returning(snap)
    )
    monkeypatch.setattr(
        "fairline.clv.settle_closing_lines",
        _async_returning({"settled": 0, "missed": 0, "pending": 0}),
    )
    monkeypatch.setattr("fairline.props.settle_prop_picks", fake_settle_props)

    await cli._settle(30, "americanfootball_nfl")

    # The fetch and the settle are separate calls, so a snapshot dropped
    # between them costs a request and settles nothing.
    assert [s.game_id for s in received] == ["evt-soon"]
    assert "props_settled=1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command,said",
    [
        pytest.param(lambda: cli._watch(120, 3.0, True, "americanfootball_nfl"), "games=1", id="watch"),
        pytest.param(lambda: cli._props("americanfootball_nfl", "player_pass_yds", 0.03, 5), "events=1", id="props"),
        pytest.param(lambda: cli._matchup("americanfootball_nfl", "player_pass_yds", 0.03, 5), "events=1", id="matchup"),
    ],
)
async def test_kickoff_is_read_from_a_real_reply(monkeypatch, use_factory, capsys, respx_mock, command, said):
    """The other tests build their games by hand, time zone included. The client
    used to drop it, so all three commands crashed on the first real game."""
    monkeypatch.setenv("ODDS_API_KEY", "test-key")
    kickoff = datetime.now(timezone.utc) + timedelta(hours=2)
    game = {
        "id": "g1",
        "sport_key": "americanfootball_nfl",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "commence_time": kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bookmakers": [],
    }
    respx_mock.get(path__regex="/odds/$").respond(json=[game])
    respx_mock.get(path__regex="/events/g1/odds$").mock(return_value=httpx.Response(200, json=game))

    await command()

    assert said in capsys.readouterr().out


async def test_props_with_nothing_upcoming_says_so(monkeypatch, capsys):
    asked = []

    async def props_must_not_run(client, sport, game_id, markets=None):
        asked.append(game_id)
        return None

    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_odds", _odds_returning([_game(hours=-5)])
    )
    monkeypatch.setattr(
        "fairline.clients.odds_api.fetch_event_props", props_must_not_run
    )

    await cli._props("americanfootball_nfl", "player_pass_yds", 0.03, 5)

    assert "no upcoming events" in capsys.readouterr().out
    assert asked == []


async def test_trends_prints_a_teams_record_from_stored_results(use_factory, capsys):
    from fairline.db.models import GameResult

    async with use_factory() as session:
        for i in range(1, 4):
            session.add(
                GameResult(
                    game_id=f"g{i}",
                    sport="americanfootball_nfl",
                    home_team="Kansas City Chiefs",
                    away_team="Las Vegas Raiders",
                    commence_time=NOW - timedelta(days=7 * i),
                    home_score=27,
                    away_score=20,
                    closing_spread_home=-3.5,
                    closing_total=44.5,
                )
            )
        await session.commit()

    await cli._trends("Kansas City Chiefs", 2)

    # last_n is a window, not a filter on the query: all three rows are
    # fetched and the most recent two are counted.
    assert "Kansas City Chiefs: 2-0-0 SU" in capsys.readouterr().out


async def test_trends_reads_both_sides_of_the_fixture(use_factory, capsys):
    from fairline.db.models import GameResult

    async with use_factory() as session:
        session.add(
            GameResult(
                game_id="g1",
                sport="americanfootball_nfl",
                home_team="Kansas City Chiefs",
                away_team="Las Vegas Raiders",
                commence_time=NOW - timedelta(days=7),
                home_score=27,
                away_score=20,
                closing_spread_home=-3.5,
                closing_total=44.5,
            )
        )
        await session.commit()

    await cli._trends("Las Vegas Raiders", 10)

    # The or_ in the query is what makes a road game count. Filtering on
    # home_team alone would report every away team as having no history.
    assert "Las Vegas Raiders: 0-1-0 SU" in capsys.readouterr().out
