"""The thin nba_api wrappers.

Three functions whose whole job is to build a kwargs dict and hand it to
nba_api. The one thing worth pinning is the proxy: stats.nba.com blocks most
cloud and datacenter IPs, so the kwarg is how a deployed backfill works at
all, and passing proxy=None explicitly is not the same as omitting it.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def fake_nba_api(monkeypatch):
    from nba_api.stats.endpoints import commonteamroster, leaguegamelog
    from nba_api.stats.static import teams

    import pandas as pd

    seen = {}

    class _Roster:
        def __init__(self, **kwargs):
            seen["roster"] = kwargs

        def get_data_frames(self):
            return [pd.DataFrame([{"PLAYER": "LeBron James", "POSITION": "Forward"}])]

    class _GameLog:
        def __init__(self, **kwargs):
            seen["gamelog"] = kwargs

    monkeypatch.setattr(commonteamroster, "CommonTeamRoster", _Roster)
    monkeypatch.setattr(leaguegamelog, "LeagueGameLog", _GameLog)
    monkeypatch.setattr(teams, "get_teams", lambda: [{"id": 1610612747, "abbreviation": "LAL"}])
    return seen


def test_get_teams_returns_the_static_table(fake_nba_api):
    from fairline.clients.nba_roster_client import _get_teams

    assert _get_teams() == [{"id": 1610612747, "abbreviation": "LAL"}]


def test_team_roster_omits_the_proxy_when_there_is_none(fake_nba_api):
    from fairline.clients.nba_roster_client import _call_team_roster

    df = _call_team_roster(1610612747, "2025-26", None, 60.0)

    # Omitted rather than passed as None: nba_api forwards it to requests,
    # where proxies=None and no proxies argument are different calls.
    assert "proxy" not in fake_nba_api["roster"]
    assert fake_nba_api["roster"] == {
        "team_id": 1610612747,
        "season": "2025-26",
        "timeout": 60.0,
    }
    assert list(df["PLAYER"]) == ["LeBron James"]


def test_team_roster_passes_the_proxy_when_given_one(fake_nba_api):
    from fairline.clients.nba_roster_client import _call_team_roster

    _call_team_roster(1610612747, "2025-26", "10.0.0.1:8080", 30.0)

    assert fake_nba_api["roster"]["proxy"] == "10.0.0.1:8080"


def test_league_game_log_asks_for_player_rows_of_the_regular_season(fake_nba_api):
    from fairline.clients.nba_stats_client import _call_league_game_log

    _call_league_game_log("2024-25", None, 45.0)

    # "P" is player rows rather than team rows, and the season type decides
    # whether playoff games land in the same table. Both are the query, not
    # defaults worth drifting.
    assert fake_nba_api["gamelog"] == {
        "season": "2024-25",
        "season_type_all_star": "Regular Season",
        "player_or_team_abbreviation": "P",
        "timeout": 45.0,
    }


def test_league_game_log_passes_the_proxy_when_given_one(fake_nba_api):
    from fairline.clients.nba_stats_client import _call_league_game_log

    _call_league_game_log("2024-25", "10.0.0.1:8080", 45.0)

    assert fake_nba_api["gamelog"]["proxy"] == "10.0.0.1:8080"
