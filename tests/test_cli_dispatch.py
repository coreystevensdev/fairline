"""The CLI dispatch table: every subcommand reaches its own function, with its own arguments.

Nothing else in the suite parses argv. A dispatch arm pointing at the wrong
function, or an argument order that drifts from a function's signature, would
break every invocation of that command and no test would notice. The two
string-only commands are the dangerous ones: swapping --start and --end, or
--team and --season, type-checks fine and silently ingests the wrong range.
"""

from __future__ import annotations

import logging

import httpx
import pytest
import respx

import fairline.__main__ as cli

_MARKETS = "player_pass_yds,player_rush_yds,player_reception_yds,player_receptions"
_SEASONS = [2023, 2024, 2025]

# argv (without the program name), the coroutine it must reach, its arguments
DISPATCH = [
    (["settle"], "_settle", (30, "americanfootball_nfl")),
    (["grade"], "_grade", (3, "americanfootball_nfl")),
    (["seed-demo"], "_seed_demo", (False,)),
    (["record-demo", "--out", "/tmp/run.json"], "_record_demo", ("/tmp/run.json",)),
    (
        ["create-user", "--email", "marcus@example.com"],
        "_create_user",
        ("marcus@example.com",),
    ),
    (["watch"], "_watch", (120, 3.0, False, "americanfootball_nfl")),
    (["props"], "_props", ("americanfootball_nfl", _MARKETS, 0.03, 5)),
    (["agents"], "_agents", ()),
    (["angles"], "_angles", ()),
    (["backfill-nfl"], "_backfill_nfl", (_SEASONS,)),
    (["backfill-players"], "_backfill_players", (_SEASONS,)),
    (
        ["backfill-mlb-players", "--start", "2024-04-01", "--end", "2024-09-29"],
        "_backfill_mlb_players",
        ("2024-04-01", "2024-09-29"),
    ),
    (
        ["backfill-nhl-players", "--team", "EDM", "--season", "20252026"],
        "_backfill_nhl_players",
        ("EDM", "20252026"),
    ),
    (
        ["backfill-nba-players", "--season", "2024-25"],
        "_backfill_nba_players",
        ("2024-25", None),
    ),
    (["matchup"], "_matchup", ("americanfootball_nfl", _MARKETS, 0.03, 5)),
    (["trends", "--team", "Kansas City Chiefs"], "_trends", ("Kansas City Chiefs", 10)),
    (["sim-report"], "_sim_report", (0.02,)),
]


def _record(monkeypatch, name):
    """Replace one command coroutine with a recorder and hand back its log."""
    seen = []

    async def recorder(*args):
        seen.append(args)

    monkeypatch.setattr(cli, name, recorder)
    return seen


@pytest.mark.parametrize("argv,fn,expected", DISPATCH, ids=[c[0][0] for c in DISPATCH])
def test_each_subcommand_reaches_its_own_function(monkeypatch, argv, fn, expected):
    seen = _record(monkeypatch, fn)
    monkeypatch.setattr("sys.argv", ["fairline", *argv])

    cli.main()

    assert seen == [expected]


@respx.mock
def test_a_command_never_logs_the_odds_key(monkeypatch, caplog):
    """httpx logs every address it calls at INFO, and the odds key is in the address."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("ODDS_API_KEY", "key-that-must-not-leak")
    respx.get(url__startswith="https://api.the-odds-api.com").mock(return_value=httpx.Response(200, json=[]))

    async def fetch_once():
        async with httpx.AsyncClient() as client:
            await cli._fetch_odds_for(client, "americanfootball_nfl")

    monkeypatch.setattr(cli, "_agents", fetch_once)
    monkeypatch.setattr("sys.argv", ["fairline", "agents"])
    cli.main()

    assert respx.calls.call_count == 1
    assert "key-that-must-not-leak" not in caplog.text


def test_every_subcommand_is_covered_by_the_table():
    import argparse

    parsers = []
    real = argparse._SubParsersAction.add_parser

    def spy(self, name, **kw):
        parsers.append(name)
        return real(self, name, **kw)

    argparse._SubParsersAction.add_parser = spy
    try:
        with pytest.raises(SystemExit):
            # --help exits after building every parser
            import sys

            sys.argv = ["fairline", "--help"]
            cli.main()
    finally:
        argparse._SubParsersAction.add_parser = real

    # A new subcommand added without a dispatch test would otherwise land
    # untested, which is exactly how the arms drift.
    assert sorted(parsers) == sorted(c[0][0] for c in DISPATCH)


def test_overridden_values_flow_through_in_the_right_order(monkeypatch):
    seen = _record(monkeypatch, "_watch")
    monkeypatch.setattr(
        "sys.argv",
        [
            "fairline",
            "watch",
            "--interval-seconds",
            "5",
            "--window-hours",
            "0.5",
            "--once",
            "--sport",
            "basketball_nba",
        ],
    )

    cli.main()

    assert seen == [(5, 0.5, True, "basketball_nba")]


def test_a_missing_command_is_an_error():
    import sys

    sys.argv = ["fairline"]
    # dest="command" is required, so argparse exits rather than falling off
    # the end of the dispatch chain and doing nothing.
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_an_unknown_sport_is_rejected_before_any_work(monkeypatch):
    seen = _record(monkeypatch, "_settle")
    monkeypatch.setattr("sys.argv", ["fairline", "settle", "--sport", "cricket_ipl"])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    # choices has to reject it at parse time; reaching _settle would spend an
    # Odds API request on a league the client cannot query.
    assert seen == []


@pytest.mark.parametrize("command", ["props", "matchup"])
def test_prop_commands_take_one_league_at_a_time(monkeypatch, capsys, command):
    """Each league has its own prop markets, so one --markets list can't cover all four."""
    seen = _record(monkeypatch, f"_{command}")
    monkeypatch.setattr("sys.argv", ["fairline", command, "--sport", "all"])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 2
    assert "invalid choice: 'all'" in capsys.readouterr().err
    assert seen == []


@pytest.mark.parametrize("command", ["settle", "grade", "watch"])
def test_the_season_jobs_still_take_every_league(monkeypatch, command):
    seen = _record(monkeypatch, f"_{command}")
    monkeypatch.setattr("sys.argv", ["fairline", command, "--sport", "all"])

    cli.main()

    assert [args[-1] for args in seen] == ["all"]
