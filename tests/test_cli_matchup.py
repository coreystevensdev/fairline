"""CLI wiring: the default matchup path, and the two cases that create nothing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fairline.state import GameSnapshot


def _game(game_id="g1", hours=2) -> GameSnapshot:
    return GameSnapshot(
        game_id=game_id,
        sport="americanfootball_nfl",
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        commence_time=datetime.now(timezone.utc) + timedelta(hours=hours),
        bookmakers=[],
    )


def _stub_odds(monkeypatch, games, props):
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setattr("fairline.clients.odds_api.fetch_odds", games)
    monkeypatch.setattr("fairline.clients.odds_api.fetch_event_props", props)


@pytest.mark.asyncio
async def test_matchup_falls_through_to_the_nfl_path(monkeypatch):
    import fairline.__main__ as cli_module

    seen = {}

    async def fake_create(session_factory, snapshot, min_edge):
        seen.update(sport=snapshot.sport, min_edge=min_edge)
        return 2

    monkeypatch.setattr("fairline.matchup.create_matchup_candidates", fake_create)

    async def odds(client, sport):
        return [_game()]

    async def props(client, sport, game_id, markets):
        return _game(game_id=game_id)

    _stub_odds(monkeypatch, odds, props)

    # mlb, nhl and nba each have their own wiring test. This is the else, which
    # is what any sport nobody special-cased lands on.
    await cli_module._matchup("americanfootball_nfl", "player_pass_yds", 0.04, 5)

    assert seen == {"sport": "americanfootball_nfl", "min_edge": 0.04}


@pytest.mark.asyncio
async def test_matchup_with_nothing_upcoming_fetches_no_props(monkeypatch, capsys):
    import fairline.__main__ as cli_module

    calls = {"props": 0}

    async def odds(client, sport):
        return [_game(hours=-3)]

    async def props(client, sport, game_id, markets):
        calls["props"] += 1
        return _game(game_id=game_id)

    _stub_odds(monkeypatch, odds, props)

    await cli_module._matchup("americanfootball_nfl", "player_pass_yds", 0.03, 5)

    assert "no upcoming events" in capsys.readouterr().out
    # Props cost one API call per event, so the bail-out has to come first.
    assert calls["props"] == 0


@pytest.mark.asyncio
async def test_matchup_skips_an_event_with_no_props(monkeypatch, capsys):
    import fairline.__main__ as cli_module

    created = {"calls": 0}

    async def fake_create(session_factory, snapshot, min_edge):
        created["calls"] += 1
        return 1

    monkeypatch.setattr("fairline.matchup.create_matchup_candidates", fake_create)

    async def odds(client, sport):
        return [_game("g1"), _game("g2", hours=3)]

    async def props(client, sport, game_id, markets):
        # The props endpoint comes back empty for an event with no player
        # markets posted yet, which is normal early in a week.
        return None if game_id == "g1" else _game(game_id=game_id)

    _stub_odds(monkeypatch, odds, props)

    await cli_module._matchup("americanfootball_nfl", "player_pass_yds", 0.03, 5)

    assert created["calls"] == 1, "the propless event must not reach candidate creation"
    assert "events=2 candidates=1" in capsys.readouterr().out
