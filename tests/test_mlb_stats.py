"""Tests for MLB Statcast aggregation: per-game batter totals, starter derivation,
day/night and home/away context. Uses a small literal DataFrame fixture, never a
live pybaseball call."""

from __future__ import annotations

import pandas as pd
import pytest

from fairline.mlb_stats import (
    _aggregate_batter_games,
    _derive_starters,
    _doubleheader_game_numbers,
    _lookup_schedule_context,
)

# One game (game_pk=1), Yankees at home vs Red Sox. Judge goes 2-for-4 with a
# home run (1 (single) + 4 (home run) = 5 total bases), 1 strikeout, faces
# starter Brayan Bello the whole game.
_STATCAST_FIXTURE = pd.DataFrame(
    [
        {
            "game_pk": 1,
            "game_date": "2025-06-14",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 592450,
            "pitcher": 700242,
            "events": "single",
            "bat_score": 0,
            "post_bat_score": 0,
            "inning": 1,
            "inning_topbot": "Bot",
        },
        {
            "game_pk": 1,
            "game_date": "2025-06-14",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 592450,
            "pitcher": 700242,
            "events": "strikeout",
            "bat_score": 0,
            "post_bat_score": 0,
            "inning": 3,
            "inning_topbot": "Bot",
        },
        {
            "game_pk": 1,
            "game_date": "2025-06-14",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 592450,
            "pitcher": 700242,
            "events": "home_run",
            "bat_score": 0,
            "post_bat_score": 3,
            "inning": 5,
            "inning_topbot": "Bot",
        },
        {
            "game_pk": 1,
            "game_date": "2025-06-14",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 592450,
            "pitcher": 700242,
            "events": "field_out",
            "bat_score": 3,
            "post_bat_score": 3,
            "inning": 7,
            "inning_topbot": "Bot",
        },
        # a non-batter-outcome row (ball/strike, no terminal event) must be ignored for AB/hit counting
        {
            "game_pk": 1,
            "game_date": "2025-06-14",
            "home_team": "NYY",
            "away_team": "BOS",
            "batter": 592450,
            "pitcher": 700242,
            "events": float("nan"),
            "bat_score": 3,
            "post_bat_score": 3,
            "inning": 7,
            "inning_topbot": "Bot",
        },
    ]
)

_TEAM_NAMES = {"NYY": "New York Yankees", "BOS": "Boston Red Sox"}
_STARTER_NAMES = {700242: "Brayan Bello"}
_BATTER_NAMES = {592450: "Aaron Judge"}


class TestAggregateBatterGames:
    def test_counts_ab_hits_hr_rbi_total_bases_k_bb(self):
        rows = _aggregate_batter_games(
            _STATCAST_FIXTURE,
            team_names=_TEAM_NAMES,
            player_names=_BATTER_NAMES,
        )
        assert len(rows) == 1
        row = rows[0]
        assert (
            row["at_bats"] == 4
        )  # single, strikeout, home_run, field_out all count as AB (2-for-4)
        assert row["hits"] == 2  # single + home_run
        assert row["home_runs"] == 1
        assert row["total_bases"] == 5  # 1 (single) + 4 (home run)
        assert row["strikeouts"] == 1
        assert row["walks"] == 0
        assert row["rbis"] == 3  # post_bat_score - bat_score on the home_run row
        assert row["team"] == "New York Yankees"
        assert row["opponent"] == "Boston Red Sox"
        assert row["is_home"] is True
        assert row["player"] == "Aaron Judge"

    def test_walk_does_not_count_as_at_bat(self):
        walk_df = pd.DataFrame(
            [
                {
                    "game_pk": 2,
                    "game_date": "2025-06-15",
                    "home_team": "BOS",
                    "away_team": "NYY",
                    "batter": 592450,
                    "pitcher": 700242,
                    "events": "walk",
                    "bat_score": 0,
                    "post_bat_score": 0,
                    "inning": 1,
                    "inning_topbot": "Top",
                }
            ]
        )
        rows = _aggregate_batter_games(
            walk_df, team_names=_TEAM_NAMES, player_names=_BATTER_NAMES
        )
        assert rows[0]["at_bats"] == 0
        assert rows[0]["walks"] == 1
        assert rows[0]["is_home"] is False  # NYY is the away team in this row

    def test_intent_walk_counts_as_walk_not_at_bat(self):
        # intentional walk is scored the same as a regular walk: a walk, never an AB
        ibb_df = pd.DataFrame(
            [
                {
                    "game_pk": 3,
                    "game_date": "2025-06-16",
                    "home_team": "BOS",
                    "away_team": "NYY",
                    "batter": 592450,
                    "pitcher": 700242,
                    "events": "intent_walk",
                    "bat_score": 0,
                    "post_bat_score": 0,
                    "inning": 1,
                    "inning_topbot": "Top",
                }
            ]
        )
        rows = _aggregate_batter_games(
            ibb_df, team_names=_TEAM_NAMES, player_names=_BATTER_NAMES
        )
        assert rows[0]["walks"] == 1
        assert rows[0]["at_bats"] == 0
        assert rows[0]["hits"] == 0

    def test_fielders_choice_out_counts_as_at_bat_not_hit(self):
        # reaching on a fielder's choice where a runner is out is an AB, not a hit
        fco_df = pd.DataFrame(
            [
                {
                    "game_pk": 4,
                    "game_date": "2025-06-17",
                    "home_team": "BOS",
                    "away_team": "NYY",
                    "batter": 592450,
                    "pitcher": 700242,
                    "events": "fielders_choice_out",
                    "bat_score": 0,
                    "post_bat_score": 0,
                    "inning": 1,
                    "inning_topbot": "Top",
                }
            ]
        )
        rows = _aggregate_batter_games(
            fco_df, team_names=_TEAM_NAMES, player_names=_BATTER_NAMES
        )
        assert rows[0]["at_bats"] == 1
        assert rows[0]["hits"] == 0
        assert rows[0]["walks"] == 0


class TestDeriveStarters:
    def test_starter_is_pitcher_on_first_pitch_of_each_half_inning_group(self):
        starters = _derive_starters(_STATCAST_FIXTURE, pitcher_names=_STARTER_NAMES)
        assert starters[(1, "Bot")] == "Brayan Bello"


class TestDoubleheaderGameNumbers:
    def test_two_teams_each_with_a_doubleheader_get_independent_ordinals(self):
        # Yankees play game_pk 10 then 20 on 2025-06-14; Red Sox play game_pk
        # 15 then 16 on the same date. Ordinals are per-team, so BOS's lower
        # game_pks (15, 16) don't shift NYY's ordinals (10, 20).
        aggregated = [
            {"team": "New York Yankees", "game_pk": 20, "game_date": "2025-06-14"},
            {"team": "New York Yankees", "game_pk": 10, "game_date": "2025-06-14"},
            {"team": "Boston Red Sox", "game_pk": 16, "game_date": "2025-06-14"},
            {"team": "Boston Red Sox", "game_pk": 15, "game_date": "2025-06-14"},
        ]
        game_numbers = _doubleheader_game_numbers(aggregated)
        assert game_numbers[("New York Yankees", 10)] == 1
        assert game_numbers[("New York Yankees", 20)] == 2
        assert game_numbers[("Boston Red Sox", 15)] == 1
        assert game_numbers[("Boston Red Sox", 16)] == 2

    def test_single_game_on_a_date_gets_ordinal_one(self):
        aggregated = [
            {"team": "New York Yankees", "game_pk": 30, "game_date": "2025-06-20"},
        ]
        game_numbers = _doubleheader_game_numbers(aggregated)
        assert game_numbers[("New York Yankees", 30)] == 1


# Real schedule_and_record Date format, verified live against the 2024 NYY
# schedule: "Weekday, Mon D" with no year, and a "(1)"/"(2)" suffix on
# doubleheader dates (e.g. "Saturday, Apr 13 (1)" / "Saturday, Apr 13 (2)").
_DOUBLEHEADER_SCHEDULE = pd.DataFrame(
    [
        {"Date": "Saturday, Apr 13 (1)", "D/N": "D"},
        {"Date": "Saturday, Apr 13 (2)", "D/N": "N"},
        {"Date": "Sunday, Apr 14", "D/N": "D"},
    ]
)


class TestLookupScheduleContext:
    def test_disambiguates_doubleheader_by_game_number(self):
        first_game = _lookup_schedule_context(
            _DOUBLEHEADER_SCHEDULE, "2024-04-13", game_number=1
        )
        second_game = _lookup_schedule_context(
            _DOUBLEHEADER_SCHEDULE, "2024-04-13", game_number=2
        )
        assert first_game["day_night"] == "day"
        assert second_game["day_night"] == "night"

    def test_single_game_date_ignores_game_number(self):
        context = _lookup_schedule_context(
            _DOUBLEHEADER_SCHEDULE, "2024-04-14", game_number=1
        )
        assert context["day_night"] == "day"

    def test_no_matching_date_returns_empty(self):
        assert (
            _lookup_schedule_context(
                _DOUBLEHEADER_SCHEDULE, "2024-05-01", game_number=1
            )
            == {}
        )


def test_parse_schedule_date_rejects_an_unparseable_field():
    from fairline.mlb_stats import _parse_schedule_date

    # Baseball-Reference has changed this field's shape before; a miss has to
    # mean "no context" rather than a crash partway through a season's rows.
    assert _parse_schedule_date("2024-04-13") is None
    assert _parse_schedule_date("") is None
    assert _parse_schedule_date("Saturday, Smarch 13") is None


def test_lookup_schedule_context_tolerates_four_shapes_of_missing_schedule():
    # None, empty, present-but-wrong-columns, and a Date column with no rows
    # are four different scrape failures and each has to return {}.
    assert _lookup_schedule_context(None, "2024-04-13") == {}
    assert _lookup_schedule_context(pd.DataFrame(), "2024-04-13") == {}
    assert _lookup_schedule_context(pd.DataFrame({"D/N": ["N"]}), "2024-04-13") == {}
    # A team page scraped before opening day looks like this.
    assert (
        _lookup_schedule_context(pd.DataFrame({"Date": [], "D/N": []}), "2024-04-13")
        == {}
    )
    # Note: the guard's `schedule.empty` half survives deletion. An empty frame
    # carrying a Date column falls through to the `match.empty` return below and
    # gives the same answer, so no input separates the two. Kept as a stated
    # precondition rather than deleted to win a mutation.


def test_lookup_schedule_context_falls_back_when_the_game_number_is_absent():
    sched = pd.DataFrame(
        {"Date": ["Saturday, Apr 13 (1)", "Saturday, Apr 13 (2)"], "D/N": ["D", "N"]}
    )

    assert _lookup_schedule_context(sched, "2024-04-13", game_number=2) == {
        "day_night": "night"
    }
    # There is no game 3. Taking the first game of the day beats returning {}
    # and dropping context for a game that did happen.
    assert _lookup_schedule_context(sched, "2024-04-13", game_number=3) == {
        "day_night": "day"
    }


def _statcast_rows(game_pk, home, away, batter, pitcher, half, date="2025-06-14", n=4):
    """n plate appearances for one batter in one game."""
    return [
        {
            "game_pk": game_pk,
            "game_date": date,
            "home_team": home,
            "away_team": away,
            "batter": batter,
            "pitcher": pitcher,
            "events": "single" if i == 0 else "strikeout",
            "bat_score": 0,
            "post_bat_score": 0,
            "inning": i + 1,
            "inning_topbot": half,
        }
        for i in range(n)
    ]


@pytest.fixture
def stub_pybaseball(monkeypatch):
    """Nothing here reaches Baseball Savant or Baseball-Reference."""
    import pybaseball

    calls = {"statcast": 0, "schedules": [], "lookups": []}
    state = {"statcast": pd.DataFrame(), "schedule": pd.DataFrame(), "names": {}}

    def fake_statcast(start_dt, end_dt):
        calls["statcast"] += 1
        return state["statcast"]

    def fake_schedule(season, team_code):
        calls["schedules"].append((season, team_code))
        return state["schedule"]

    def fake_lookup(ids, key_type):
        calls["lookups"].append(list(ids))
        pid = int(ids[0])
        if pid not in state["names"]:
            return pd.DataFrame()
        first, last = state["names"][pid]
        return pd.DataFrame([{"name_first": first, "name_last": last}])

    monkeypatch.setattr(pybaseball, "statcast", fake_statcast)
    monkeypatch.setattr(pybaseball, "schedule_and_record", fake_schedule)
    monkeypatch.setattr(pybaseball, "playerid_reverse_lookup", fake_lookup)
    return calls, state


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [pd.DataFrame(), None], ids=["empty-frame", "none"])
async def test_an_empty_statcast_range_does_no_further_work(stub_pybaseball, empty):
    from fairline.mlb_stats import fetch_mlb_batter_games

    calls, state = stub_pybaseball
    state["statcast"] = empty

    assert await fetch_mlb_batter_games("2025-06-14", "2025-06-14") == []

    # An off-day or a date typo returns nothing, and the two lookups below it
    # scrape Baseball-Reference per team, which is slow and rate limited.
    assert calls["schedules"] == []
    assert calls["lookups"] == []


@pytest.mark.asyncio
async def test_the_opposing_pitcher_comes_from_the_other_half_inning(stub_pybaseball):
    from fairline.mlb_stats import fetch_mlb_batter_games

    calls, state = stub_pybaseball
    # Judge bats in the bottom (home), so the pitcher he faces is the one who
    # threw in the bottom half. Devers bats in the top for Boston.
    state["statcast"] = pd.DataFrame(
        _statcast_rows(1, "NYY", "BOS", batter=592450, pitcher=700242, half="Bot")
        + _statcast_rows(1, "NYY", "BOS", batter=646240, pitcher=543037, half="Top")
    )
    state["names"] = {
        592450: ("aaron", "judge"),
        646240: ("rafael", "devers"),
        700242: ("brayan", "bello"),
        543037: ("gerrit", "cole"),
    }

    rows = await fetch_mlb_batter_games("2025-06-14", "2025-06-14")

    by_player = {r.player: r for r in rows}
    # Swapping the two halves gives every batter their own team's starter,
    # which is a plausible-looking matchup and the wrong one.
    assert by_player["Aaron Judge"].opposing_pitcher == "Brayan Bello"
    assert by_player["Rafael Devers"].opposing_pitcher == "Gerrit Cole"
    assert by_player["Aaron Judge"].is_home is True
    assert by_player["Rafael Devers"].is_home is False
    # No schedule row for the date, so the default stands.
    assert by_player["Aaron Judge"].day_night == "day"


@pytest.mark.asyncio
async def test_the_schedule_is_fetched_once_per_team_not_once_per_batter(stub_pybaseball):
    from fairline.mlb_stats import fetch_mlb_batter_games

    calls, state = stub_pybaseball
    rows = []
    for batter in (592450, 646240, 519317):
        rows += _statcast_rows(1, "NYY", "BOS", batter=batter, pitcher=700242, half="Bot")
    state["statcast"] = pd.DataFrame(rows)
    state["names"] = {
        592450: ("aaron", "judge"),
        646240: ("rafael", "devers"),
        519317: ("giancarlo", "stanton"),
        700242: ("brayan", "bello"),
    }

    await fetch_mlb_batter_games("2025-06-14", "2025-06-14")

    # Three batters on one team. schedule_and_record scrapes a full season
    # page, so one request per batter-game would be hundreds for a week.
    assert calls["schedules"] == [(2025, "NYY")]


@pytest.mark.asyncio
async def test_day_night_comes_from_the_team_schedule(stub_pybaseball):
    from fairline.mlb_stats import fetch_mlb_batter_games

    calls, state = stub_pybaseball
    state["statcast"] = pd.DataFrame(
        _statcast_rows(1, "NYY", "BOS", batter=592450, pitcher=700242, half="Bot")
    )
    state["names"] = {592450: ("aaron", "judge"), 700242: ("brayan", "bello")}
    state["schedule"] = pd.DataFrame(
        {"Date": ["Saturday, Jun 14"], "D/N": ["N"]}
    )

    rows = await fetch_mlb_batter_games("2025-06-14", "2025-06-14")

    # Statcast carries no day/night flag at all, which is the only reason the
    # schedule is scraped.
    assert rows[0].day_night == "night"


def test_player_names_are_title_cased_and_gaps_are_skipped(stub_pybaseball, caplog):
    import logging

    from fairline.mlb_stats import _lookup_player_names

    calls, state = stub_pybaseball
    state["names"] = {592450: ("aaron", "judge")}

    with caplog.at_level(logging.WARNING, logger="fairline.mlb_stats"):
        names = _lookup_player_names([592450, float("nan"), 111111])

    # Statcast writes names lowercase, and a batter id with no Chadwick entry
    # is normal for a recent call-up. Neither is worth losing the game over.
    assert names == {592450: "Aaron Judge"}
    assert [111111] in calls["lookups"]
    assert not any(any(pd.isna(i) for i in c) for c in calls["lookups"])

    # The isna guard changes no return value: int(nan) raises inside the broad
    # except below it and the id is skipped either way. What it prevents is a
    # warning per null id on every range, which is the noise that hides a real
    # lookup failure.
    assert not any("nan" in r.message for r in caplog.records)


def test_a_failing_player_lookup_does_not_lose_the_rest(
    stub_pybaseball, monkeypatch, caplog
):
    import logging

    import pybaseball

    from fairline.mlb_stats import _lookup_player_names

    calls, state = stub_pybaseball
    state["names"] = {592450: ("aaron", "judge")}
    stubbed = pybaseball.playerid_reverse_lookup

    def sometimes_raises(ids, key_type):
        if int(ids[0]) == 999999:
            raise RuntimeError("chadwick register unreachable")
        return stubbed(ids, key_type)

    monkeypatch.setattr(pybaseball, "playerid_reverse_lookup", sometimes_raises)

    with caplog.at_level(logging.WARNING, logger="fairline.mlb_stats"):
        names = _lookup_player_names([999999, 592450])

    # pybaseball's lookup has no documented exception type, so one bad id must
    # not take the whole date range with it.
    assert names == {592450: "Aaron Judge"}
    assert any("player lookup failed" in r.message for r in caplog.records)


def test_schedule_for_team_passes_season_and_code_through(stub_pybaseball):
    from fairline.mlb_stats import _schedule_for_team

    calls, state = stub_pybaseball
    state["schedule"] = pd.DataFrame({"Date": ["Saturday, Jun 14"], "D/N": ["D"]})

    df = _schedule_for_team("NYY", 2025)

    assert calls["schedules"] == [(2025, "NYY")]
    assert list(df["D/N"]) == ["D"]
