"""Tests for pick_agent's sim matching. The Claude call itself is not tested
here; matching and blending are pure and run before/after it."""

from __future__ import annotations

import pytest

from datetime import datetime, timezone

from fairline.agents.pick import (
    SUBMIT_PICKS_TOOL,
    _best_retail_price,
    _build_prompt,
    _compute_ev,
    _format_steam,
    _format_team_stats,
    _format_trends,
    _selection_label,
    _side_sim_probability,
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
        signal = {"game-1": ["STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +3.3 pp in 6m via pinnacle"]}
        text = _format_steam(signal, "game-1")
        assert text == "\n  Steam moves: STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +3.3 pp in 6m via pinnacle"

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
        steam_signal={"game-1": ["STEAM Kansas City Chiefs (h2h) -110 -> -125 prob +3.3 pp in 6m via pinnacle"]},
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

        assert _best_retail_price(game, "spreads", "Kansas City Chiefs", -3.5) == ("fanduel", -105)

    def test_returns_none_when_no_retail_book_prices_the_selection(self):
        game = _retail_game([
            BookmakerOdds(key="draftkings", title="DK", markets=[
                MarketOdds(key="spreads", outcomes=[
                    Outcome(name="Las Vegas Raiders", price=-105, point=3.5)
                ])
            ]),
        ])

        assert _best_retail_price(game, "spreads", "Kansas City Chiefs", -3.5) is None

    def test_a_price_at_another_point_is_not_the_best_price(self):
        game = _retail_game([BookmakerOdds(key="fanduel", title="FD", markets=[MarketOdds(key="spreads", outcomes=[
            Outcome(name="Kansas City Chiefs", price=100, point=-2.5)])])])
        assert _best_retail_price(game, "spreads", "Kansas City Chiefs", -3.5) is None


def _fl(market="spreads", game_id="game-1") -> FairLine:
    return FairLine(
        game_id=game_id,
        market=market,
        outcomes=["Kansas City Chiefs", "Las Vegas Raiders"],
        fair_probs=[0.55, 0.45],
        source_book="pinnacle",
    )


PINNACLE_SPREADS = BookmakerOdds(key="pinnacle", title="Pinnacle", markets=[MarketOdds(key="spreads", outcomes=[
    Outcome(name="Kansas City Chiefs", price=-120, point=-3.5),
    Outcome(name="Las Vegas Raiders", price=100, point=3.5)])])


def _over(price, point, book="draftkings"):
    return BookmakerOdds(key=book, title=book, markets=[
        MarketOdds(key="totals", outcomes=[Outcome(name="Over", price=price, point=point)])])


def _totals_game(*retail):
    pinnacle = BookmakerOdds(key="pinnacle", title="Pinnacle", markets=[MarketOdds(key="totals", outcomes=[
        Outcome(name="Over", price=-105, point=44.5), Outcome(name="Under", price=-105, point=44.5)])])
    return _retail_game([pinnacle, *retail])


def _totals_fl():
    return FairLine(game_id="game-1", market="totals", outcomes=["Over", "Under"],
                    fair_probs=[0.5, 0.5], source_book="pinnacle")


def _pick(side, market="totals"):
    return {"game_id": "game-1", "market": market, "side": side,
            "confidence": "low", "rationale": "r"}


class TestPricedAtTheSharpPoint:
    def test_a_better_price_at_another_point_does_not_count(self):
        """FanDuel's +110 is on 46.5, so the side prices at DraftKings' -110 on the sharp 44.5 and misses the floor."""
        game = _totals_game(_over(-110, 44.5), _over(110, 46.5, book="fanduel"))
        assert build_candidates({}, [game], [_totals_fl()], [_pick("Over")]) == []

    def test_the_label_is_written_from_the_sharp_point(self):
        game = _totals_game(_over(110, 44.5))
        [cand] = build_candidates({}, [game], [_totals_fl()], [_pick("Over")])
        assert (cand.selection, cand.best_book, cand.best_price) == ("Over 44.5", "draftkings", 110)
        assert cand.edge_pct == pytest.approx(0.02381, abs=1e-5)
        assert cand.ev_pct == pytest.approx(0.05)

    def test_without_a_sharp_book_a_pointed_quote_matches_nothing(self):
        """No sharp book means no sharp point, and 44.5 never equals a missing one, so the point match drops this quote.

        test_a_retail_quote_with_no_point_is_not_a_price_either is the one that pins the fail-closed rule.
        """
        game = _retail_game([_over(120, 44.5)])
        assert build_candidates({}, [game], [_totals_fl()], [_pick("Over")]) == []

    def test_a_retail_quote_with_no_point_is_not_a_price_either(self):
        """None equals None in the point match, so only the fail-closed rule keeps this side unpriced."""
        game = _retail_game([_over(120, None)])
        assert build_candidates({}, [game], [_totals_fl()], [_pick("Over")]) == []

    def test_a_moneyline_prices_with_no_point_anywhere(self):
        game = _retail_game([BookmakerOdds(key="draftkings", title="DK", markets=[MarketOdds(key="h2h", outcomes=[
            Outcome(name="Kansas City Chiefs", price=-110), Outcome(name="Las Vegas Raiders", price=-110)])])])
        [cand] = build_candidates({}, [game], [_fl(market="h2h")], [_pick("Kansas City Chiefs", market="h2h")])
        assert (cand.selection, cand.best_book, cand.best_price) == ("Kansas City Chiefs", "draftkings", -110)

    def test_spread_labels_are_signed_and_total_labels_are_not(self):
        assert _selection_label("spreads", "Las Vegas Raiders", 3.5) == "Las Vegas Raiders +3.5"
        assert _selection_label("totals", "Over", 44.5) == "Over 44.5"
        assert _selection_label("h2h", "Kansas City Chiefs", None) == "Kansas City Chiefs"


def _h2h_game(away_price):
    return _retail_game([BookmakerOdds(key="draftkings", title="DK", markets=[MarketOdds(key="h2h", outcomes=[
        Outcome(name="Kansas City Chiefs", price=-200), Outcome(name="Las Vegas Raiders", price=away_price)])])])


HOME_SIM = {"sim_lines": [_sim(market="h2h", selection="Kansas City Chiefs", probability=0.70)]}
RAIDERS = [_pick("Las Vegas Raiders", market="h2h")]


class TestBothSidesSeeTheSim:
    def test_the_away_side_takes_the_complement_of_the_home_sim(self):
        """Home is 55% sharp and 70% in the sim, so the Raiders blend to 41.25%, under the 41.7% +140 implies."""
        assert build_candidates(HOME_SIM, [_h2h_game(140)], [_fl(market="h2h")], RAIDERS) == []

    def test_a_complemented_side_clears_the_floor_at_a_longer_price(self):
        [cand] = build_candidates(HOME_SIM, [_h2h_game(160)], [_fl(market="h2h")], RAIDERS)
        assert cand.sim_probability == pytest.approx(0.30)
        assert cand.blended_probability == pytest.approx(0.4125)
        assert cand.edge_pct == pytest.approx(0.027885, abs=1e-6)

    def test_a_line_for_the_side_itself_wins_over_the_complement(self):
        lines = HOME_SIM["sim_lines"] + [_sim(market="h2h", selection="Las Vegas Raiders", probability=0.40)]
        assert _side_sim_probability(lines, GAME, "h2h", ["Kansas City Chiefs", "Las Vegas Raiders"], 1) == 0.40

    def test_no_complement_outside_a_two_way_market(self):
        outcomes = ["Kansas City Chiefs", "Las Vegas Raiders", "Draw"]
        assert _side_sim_probability(HOME_SIM["sim_lines"], GAME, "h2h", outcomes, 1) is None


def test_the_schema_asks_the_model_for_no_price():
    item = SUBMIT_PICKS_TOOL["input_schema"]["properties"]["picks"]["items"]
    assert {"best_book", "best_price"}.isdisjoint(item["properties"])
    assert {"best_book", "best_price"}.isdisjoint(item["required"])
    assert "analyst_notes" not in SUBMIT_PICKS_TOOL["input_schema"]["properties"]


class TestBuildPromptSections:
    def test_a_game_with_no_fair_lines_is_left_out(self):
        """Nothing to reason about, so the game should not appear at all rather
        than appear with an empty probability block."""
        prompt = _build_prompt([GAME], [_fl(game_id="other-game")])

        assert "game-1" not in prompt

    def test_each_game_names_the_markets_it_has_a_sharp_line_for(self):
        """Before the brief listed each game's markets, the demo's first turn spent
        five calls on markets the games did not have, then hit the 8-call cap
        before pricing the one totals line that did exist."""
        prompt = _build_prompt([GAME], [_fl(market="h2h"), _fl(market="totals")])

        assert "  game_id: game-1\n  Markets with a sharp no-vig line: h2h, totals\n" in prompt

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
        picks = [{"game_id": "nope", "market": "spreads", "side": "Kansas City Chiefs"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_a_fair_line_whose_game_is_absent_is_dropped(self):
        """game and fl are looked up separately, and this is the case that tells
        the two halves of the guard apart: the fair line exists but the snapshot
        it refers to is not in this run."""
        picks = [{"game_id": "ghost", "market": "spreads", "side": "Kansas City Chiefs"}]

        assert build_candidates({}, [GAME], [_fl(game_id="ghost")], picks) == []

    def test_a_pick_naming_a_market_with_no_fair_line_is_dropped(self):
        picks = [{"game_id": "game-1", "market": "totals", "side": "Over"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_a_side_that_only_starts_with_an_outcome_is_dropped(self):
        game = _totals_game(_over(110, 44.5))
        raw = [{"game_id": "game-1", "market": "totals", "side": "Over 44.5", "confidence": "low", "rationale": "r"}]
        assert build_candidates({"sim_lines": []}, [game], [_totals_fl()], raw) == []

    def test_a_selection_matching_no_outcome_is_dropped(self):
        picks = [{"game_id": "game-1", "market": "spreads", "side": "Denver Broncos"}]

        assert build_candidates({}, [GAME], [_fl()], picks) == []

    def test_a_price_the_model_typed_is_never_used(self):
        """The model's numbers are not prices."""
        picks = [
            {
                "game_id": "game-1",
                "market": "spreads",
                "side": "Kansas City Chiefs",
                "best_book": "betmgm",
                "best_price": 120,
            }
        ]

        assert build_candidates({}, [_retail_game([PINNACLE_SPREADS])], [_fl()], picks) == []

    def test_a_side_no_retail_book_prices_is_dropped(self):
        """A side nobody deals at the sharp point is not a pick."""
        picks = [{"game_id": "game-1", "market": "spreads", "side": "Kansas City Chiefs"}]

        assert build_candidates({}, [_retail_game([PINNACLE_SPREADS])], [_fl()], picks) == []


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


def test_call_model_sends_the_request_with_auto_tool_choice():
    import os
    from unittest.mock import patch

    from fairline.agents import pick as pick_mod

    messages = [{"role": "user", "content": "brief"}]

    with (
        patch.object(pick_mod.anthropic, "Anthropic") as MockClient,
        patch.dict(os.environ, {"CLAUDE_MODEL": "claude-test"}),
    ):
        create = MockClient.return_value.messages.create
        create.return_value = "response"
        assert pick_mod._call_model({"tools": [SUBMIT_PICKS_TOOL], "messages": messages}) == "response"

    create.assert_called_once_with(
        model="claude-test",
        max_tokens=pick_mod.cost.MAX_OUTPUT_TOKENS,
        tool_choice={"type": "auto"},
        tools=[SUBMIT_PICKS_TOOL],
        messages=messages,
    )


def test_the_client_finds_its_own_credentials():
    from unittest.mock import patch

    from fairline.agents import pick as pick_mod

    with patch.object(pick_mod.anthropic, "Anthropic") as MockClient:
        pick_mod._call_model({"tools": [], "messages": []})

    MockClient.assert_called_once_with()


def test_a_blank_model_setting_reads_as_unset():
    import os
    from unittest.mock import patch

    from fairline.agents.pick import _model

    with patch.dict(os.environ):
        os.environ.pop("CLAUDE_MODEL", None)
        unset = _model()
    with patch.dict(os.environ, {"CLAUDE_MODEL": ""}):
        assert _model() == unset
