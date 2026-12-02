"""Tests for pick_agent's sim matching. The Claude call itself is not tested
here; matching and blending are pure and run before/after it."""

from __future__ import annotations

import pytest

from datetime import datetime, timezone

from fairline.agents.pick import (
    _best_retail_price,
    _build_prompt,
    _compute_ev,
    _format_steam,
    _format_team_stats,
    _format_trends,
    _sim_probability,
    build_candidates,
)
from fairline.state import BookmakerOdds, FairLine, GameSnapshot, MarketOdds, Outcome, SimLine

GAME = GameSnapshot(
    game_id="game-1",
    sport="americanfootball_nfl",
    home_team="Kansas City Chiefs",
    away_team="Las Vegas Raiders",
    commence_time=datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc),
    bookmakers=[],
)


def _sim(**overrides) -> SimLine:
    fields = dict(
        home_team="Kansas City Chiefs",
        away_team="Las Vegas Raiders",
        market="spreads",
        selection="Kansas City Chiefs -3.5",
        probability=0.58,
    )
    fields.update(overrides)
    return SimLine(**fields)


def test_sim_matches_by_teams_market_and_selection():
    prob = _sim_probability([_sim()], GAME, "spreads", "Kansas City Chiefs")
    assert prob == 0.58


def test_sim_ignores_other_games():
    other = _sim(home_team="Buffalo Bills", away_team="Miami Dolphins")
    assert _sim_probability([other], GAME, "spreads", "Kansas City Chiefs") is None


def test_sim_ignores_other_markets():
    assert _sim_probability([_sim(market="totals", selection="Over 47.5")], GAME, "spreads", "Kansas City Chiefs") is None


def test_no_sims_returns_none():
    assert _sim_probability([], GAME, "spreads", "Kansas City Chiefs") is None


class TestFormatTeamStats:
    def test_formats_up_to_six_numeric_fields_sorted_by_key(self):
        stats = {
            "Kansas City Chiefs": {
                "points": 420, "turnovers": 12, "yards": 5900,
                "sacks": 45, "takeaways": 20, "penalties": 88, "wins": 14,
            }
        }
        text = _format_team_stats(stats, "Kansas City Chiefs")
        assert text.startswith("Kansas City Chiefs: ")
        assert text.count("=") == 6

    def test_empty_for_unknown_team(self):
        assert _format_team_stats({}, "Kansas City Chiefs") == ""

    def test_skips_non_numeric_fields(self):
        stats = {"Kansas City Chiefs": {"team": {"id": 1}, "points": 420}}
        assert _format_team_stats(stats, "Kansas City Chiefs") == "Kansas City Chiefs: points=420"


class TestFormatSteam:
    def test_formats_events_for_a_game(self):
        signal = {"game-1": ["STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +0.033 in 6m via pinnacle"]}
        text = _format_steam(signal, "game-1")
        assert text == "\n  Steam moves: STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +0.033 in 6m via pinnacle"

    def test_empty_for_unknown_game(self):
        assert _format_steam({}, "game-1") == ""


def test_build_prompt_includes_stats_and_steam_sections():
    from fairline.agents.pick import _build_prompt
    from fairline.state import FairLine

    game = GAME
    fair_line = FairLine(
        game_id="game-1", market="h2h", outcomes=["Kansas City Chiefs", "Las Vegas Raiders"],
        fair_probs=[0.58, 0.42], source_book="pinnacle",
    )
    prompt = _build_prompt(
        [game], [fair_line],
        team_stats={"Kansas City Chiefs": {"points": 420}},
        steam_signal={"game-1": ["STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +0.033 in 6m via pinnacle"]},
    )
    assert "points=420" in prompt
    assert "Steam moves: STEAM" in prompt


# Thirteen partial branches in this module, and the two worth naming first:
# _compute_ev had never been given a negative price, which is every favourite,
# and _format_trends had never formatted anything, because the only calls hit
# its missing-team guard and returned "".


class TestComputeEv:
    def test_underdog_price_pays_more_than_a_unit(self):
        # +150 risks 1 to win 1.5
        assert _compute_ev(0.50, 150) == pytest.approx(0.5 * 1.5 - 0.5)

    def test_favourite_price_pays_less_than_a_unit(self):
        """The negative branch. Every favourite takes it, and nothing had."""
        # -200 risks 1 to win 0.5
        assert _compute_ev(0.70, -200) == pytest.approx(0.70 * 0.5 - 0.30)

    def test_even_money_is_symmetric(self):
        assert _compute_ev(0.50, 100) == pytest.approx(0.0)


class TestFormatTrends:
    def test_missing_team_is_empty(self):
        assert _format_trends({}, "Kansas City Chiefs") == ""

    def test_formats_the_record_line(self):
        """The guard above was the only path ever taken, so this line had never
        been built."""
        trends = {"Kansas City Chiefs": {"su": "7-3", "ats": "6-4", "ou": "5-5", "n": 10}}

        assert _format_trends(trends, "Kansas City Chiefs") == (
            "Kansas City Chiefs: 7-3 SU, 6-4 ATS, 5-5 O/U (last 10)"
        )

    def test_rest_days_are_appended(self):
        trends = {
            "Kansas City Chiefs": {
                "su": "7-3", "ats": "6-4", "ou": "5-5", "n": 10, "rest_days": 6,
            }
        }

        assert _format_trends(trends, "Kansas City Chiefs").endswith(", 6d rest")

    def test_back_to_back_says_so_instead_of_a_day_count(self):
        trends = {
            "Kansas City Chiefs": {
                "su": "7-3", "ats": "6-4", "ou": "5-5", "n": 10,
                "rest_days": 0, "b2b": True,
            }
        }

        assert _format_trends(trends, "Kansas City Chiefs").endswith(", B2B")

    def test_a_congested_week_is_flagged(self):
        trends = {
            "Kansas City Chiefs": {
                "su": "7-3", "ats": "6-4", "ou": "5-5", "n": 10,
                "rest_days": 1, "games_last_7": 4,
            }
        }

        assert _format_trends(trends, "Kansas City Chiefs").endswith(", 4 games in 7d")

    def test_two_games_in_seven_days_is_not_flagged(self):
        trends = {
            "Kansas City Chiefs": {
                "su": "7-3", "ats": "6-4", "ou": "5-5", "n": 10,
                "rest_days": 3, "games_last_7": 2,
            }
        }

        assert "games in 7d" not in _format_trends(trends, "Kansas City Chiefs")


def test_team_stats_with_no_numeric_fields_is_empty():
    """A stats payload of strings has nothing to put in a prompt. Returning ""
    keeps the section out rather than printing a row of labels."""
    assert _format_team_stats({"Kansas City Chiefs": {"coach": "Reid", "venue": "GEHA"}},
                              "Kansas City Chiefs") == ""


def _retail_game(bookmakers) -> GameSnapshot:
    return GAME.model_copy(update={"bookmakers": bookmakers})


class TestBestRetailPrice:
    def test_skips_a_retail_book_that_does_not_price_the_market(self):
        """One book has totals only, the other has the spread. The price has to
        come from the second rather than the search giving up on the first."""
        game = _retail_game([
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="totals", outcomes=[Outcome(name="Over", price=-110, point=47.5)])
            ]),
            BookmakerOdds(key="fanduel", title="FD", markets=[
                MarketOdds(key="spreads", outcomes=[
                    Outcome(name="Kansas City Chiefs", price=-105, point=-3.5)
                ])
            ]),
        ])

        assert _best_retail_price(game, "spreads", "Kansas City Chiefs") == ("fanduel", -105)

    def test_returns_none_when_no_retail_book_prices_the_selection(self):
        game = _retail_game([
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="spreads", outcomes=[
                    Outcome(name="Las Vegas Raiders", price=-105, point=3.5)
                ])
            ]),
        ])

        assert _best_retail_price(game, "spreads", "Kansas City Chiefs") is None


def _fl(market="spreads", game_id="game-1") -> FairLine:
    return FairLine(
        game_id=game_id,
        market=market,
        outcomes=["Kansas City Chiefs", "Las Vegas Raiders"],
        fair_probs=[0.55, 0.45],
        source_book="pinnacle",
    )


class TestBuildPromptSections:
    def test_a_game_with_no_fair_lines_is_left_out(self):
        """Nothing to reason about, so the game should not appear at all rather
        than appear with an empty probability block."""
        prompt = _build_prompt([GAME], [_fl(game_id="other-game")])

        assert "game-1" not in prompt

    def test_injuries_appear_when_present(self):
        """The injuries section had never been built: every prompt in the suite
        was assembled with no injury data."""
        prompt = _build_prompt(
            [GAME],
            [_fl()],
            team_injuries={
                "Kansas City Chiefs": {"notes": ["WR questionable", "LT out", "S doubtful"]}
            },
        )

        assert "Injuries: Kansas City Chiefs: WR questionable, LT out, S doubtful" in prompt

    def test_only_the_first_four_injury_notes_are_included(self):
        prompt = _build_prompt(
            [GAME],
            [_fl()],
            team_injuries={"Kansas City Chiefs": {"notes": [f"note{i}" for i in range(6)]}},
        )

        assert "note3" in prompt
        assert "note4" not in prompt

    def test_weather_wind_only(self):
        """wind is unconditional once weather exists; temp and precip are not."""
        prompt = _build_prompt([GAME], [_fl()], game_weather={"game-1": {"wind_mph": 18.4}})

        assert "Weather: wind 18 mph" in prompt
        assert "F," not in prompt
        assert "precip" not in prompt

    def test_weather_with_temperature_and_precipitation(self):
        prompt = _build_prompt(
            [GAME],
            [_fl()],
            game_weather={"game-1": {"wind_mph": 18.4, "temp_f": 28.6, "precip_prob": 40}},
        )

        assert "Weather: wind 18 mph, 29F, precip 40%" in prompt

    def test_weather_with_precipitation_but_no_temperature(self):
        prompt = _build_prompt(
            [GAME],
            [_fl()],
            game_weather={"game-1": {"wind_mph": 5.0, "precip_prob": 10}},
        )

        assert "Weather: wind 5 mph, precip 10%" in prompt


class TestBuildCandidatesSkips:
    def test_a_pick_naming_an_unknown_game_is_dropped(self):
        picks = [{"game_id": "nope", "market": "spreads", "selection": "Kansas City Chiefs"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_a_fair_line_whose_game_is_absent_is_dropped(self):
        """game and fl are looked up separately, and this is the case that tells
        the two halves of the guard apart: the fair line exists but the snapshot
        it refers to is not in this run."""
        picks = [{"game_id": "ghost", "market": "spreads", "selection": "Kansas City Chiefs"}]

        assert build_candidates({}, [GAME], [_fl(game_id="ghost")], picks) == []

    def test_a_pick_naming_a_market_with_no_fair_line_is_dropped(self):
        picks = [{"game_id": "game-1", "market": "totals", "selection": "Over 47.5"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_a_selection_matching_no_outcome_is_dropped(self):
        picks = [{"game_id": "game-1", "market": "spreads", "selection": "Denver Broncos"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_falls_back_to_the_models_price_when_no_retail_book_has_one(self):
        """No retail price on the board, so the only number available is the one
        the model reported. Worth pinning because it is the single place a
        figure in the output did not come from a book this code read."""
        picks = [
            {
                "game_id": "game-1",
                "market": "spreads",
                "selection": "Kansas City Chiefs",
                "best_book": "betmgm",
                "best_price": 120,
            }
        ]

        candidates = build_candidates({}, [GAME], [_fl()], picks)

        assert len(candidates) == 1
        assert (candidates[0].best_book, candidates[0].best_price) == ("betmgm", 120)

    def test_the_fallback_price_defaults_to_minus_110(self):
        picks = [{"game_id": "game-1", "market": "spreads", "selection": "Kansas City Chiefs"}]

        candidates = build_candidates({}, [GAME], [_fl()], picks)

        assert len(candidates) == 1
        assert candidates[0].best_price == -110


def test_a_bad_sim_weight_env_var_falls_back_to_the_default():
    import os
    from unittest.mock import patch

    from fairline.agents.pick import _DEFAULT_SIM_WEIGHT, _sim_weight

    with patch.dict(os.environ, {"FAIRLINE_SIM_WEIGHT": "a lot"}):
        # A typo in a deploy env must not blend at an undefined weight, and it
        # must not crash a pick run either.
        assert _sim_weight() == _DEFAULT_SIM_WEIGHT

    with patch.dict(os.environ, {"FAIRLINE_SIM_WEIGHT": "0.4"}):
        assert _sim_weight() == 0.4


def test_call_model_sends_the_tool_and_the_configured_model():
    import os
    from unittest.mock import patch

    from fairline.agents import pick as pick_mod

    sent = {}

    def capture(**kwargs):
        sent.update(kwargs)
        return "response"

    with (
        patch.object(pick_mod.anthropic, "Anthropic") as MockClient,
        patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "CLAUDE_MODEL": "claude-test"}),
    ):
        MockClient.return_value.messages.create.side_effect = capture
        assert pick_mod._call_model("prompt text") == "response"

    # Split out so the cost guard round it can be tested without a live key,
    # which left the call itself untested.
    assert sent["model"] == "claude-test"
    assert sent["tools"] == [pick_mod._SUBMIT_PICKS_TOOL]
    assert sent["max_tokens"] == pick_mod.cost.MAX_OUTPUT_TOKENS
