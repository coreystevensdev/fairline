"""Integration tests for The Odds API client using respx HTTP mocking.

All tests intercept at the httpx transport layer so no real network calls
are made. ODDS_API_KEY is set to a fake value via monkeypatch.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
import httpx
import respx

from fairline.clients.odds_api import (
    RETAIL_BOOKS,
    SHARP_PRIORITY,
    _api_key,
    _parse_game,
    _parse_score,
    fetch_event_props,
    fetch_odds,
    fetch_scores,
    fetch_sports,
)


_FAKE_KEY = "test-api-key"
_ODDS_BASE = "https://api.the-odds-api.com/v4"

_NFL_GAME_FIXTURE = {
    "id": "abc123",
    "sport_key": "americanfootball_nfl",
    "sport_title": "NFL",
    "commence_time": "2026-01-15T20:00:00Z",
    "home_team": "Kansas City Chiefs",
    "away_team": "Las Vegas Raiders",
    "bookmakers": [
        {
            "key": "pinnacle",
            "title": "Pinnacle",
            "last_update": "2026-01-15T18:00:00Z",
            "markets": [
                {
                    "key": "h2h",
                    "outcomes": [
                        {"name": "Kansas City Chiefs", "price": -165},
                        {"name": "Las Vegas Raiders", "price": 148},
                    ],
                },
                {
                    "key": "spreads",
                    "outcomes": [
                        {"name": "Kansas City Chiefs", "price": -110, "point": -3.5},
                        {"name": "Las Vegas Raiders", "price": -110, "point": 3.5},
                    ],
                },
            ],
        },
        {
            "key": "fanduel",
            "title": "FanDuel",
            "last_update": "2026-01-15T18:00:00Z",
            "markets": [
                {
                    "key": "h2h",
                    "outcomes": [
                        {"name": "Kansas City Chiefs", "price": -170},
                        {"name": "Las Vegas Raiders", "price": 145},
                    ],
                }
            ],
        },
    ],
}


@pytest.fixture(autouse=True)
def set_api_key(monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", _FAKE_KEY)


@pytest.mark.asyncio
@respx.mock
async def test_fetch_nfl_odds_happy_path():
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, json=[_NFL_GAME_FIXTURE])
    )
    async with httpx.AsyncClient() as client:
        games = await fetch_odds(client, "americanfootball_nfl")
    assert len(games) == 1
    game = games[0]
    assert game.game_id == "abc123"
    assert game.home_team == "Kansas City Chiefs"
    assert game.away_team == "Las Vegas Raiders"
    assert len(game.bookmakers) == 2


@pytest.mark.asyncio
@respx.mock
async def test_fetch_nfl_odds_empty_off_season():
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, json=[])
    )
    async with httpx.AsyncClient() as client:
        games = await fetch_odds(client, "americanfootball_nfl")
    assert games == []


@pytest.mark.asyncio
@respx.mock
async def test_fetch_nfl_odds_quota_exceeded_raises():
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(401, json={"message": "You are not subscribed..."})
    )
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError):
            await fetch_odds(client, "americanfootball_nfl")


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda c: fetch_odds(c, "americanfootball_nfl"), id="odds"),
        pytest.param(lambda c: fetch_scores(c, "americanfootball_nfl"), id="scores"),
        pytest.param(lambda c: fetch_event_props(c, "americanfootball_nfl", "abc123"), id="props"),
        pytest.param(fetch_sports, id="sports"),
    ],
)
async def test_a_refused_request_never_repeats_the_key(call):
    respx.get(url__startswith=_ODDS_BASE).mock(return_value=httpx.Response(401))
    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await call(client)
    assert _FAKE_KEY not in str(exc.value)
    assert "401" in str(exc.value)
    # odds_agent reads the status off the response to name the failure
    assert exc.value.response.status_code == 401


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    "call,payload",
    [
        pytest.param(lambda c: fetch_odds(c, "americanfootball_nfl"), [_NFL_GAME_FIXTURE], id="odds"),
        pytest.param(
            lambda c: fetch_event_props(c, "americanfootball_nfl", "abc123"), _NFL_GAME_FIXTURE, id="props"
        ),
    ],
)
async def test_price_requests_name_every_book_the_code_reads(call, payload):
    route = respx.get(url__startswith=_ODDS_BASE).mock(return_value=httpx.Response(200, json=payload))
    async with httpx.AsyncClient() as client:
        await call(client)
    params = route.calls.last.request.url.params
    books = params["bookmakers"].split(",")
    assert set(books) == {*SHARP_PRIORITY, *RETAIL_BOOKS}
    assert "pinnacle" in books
    # an eleventh name would double what each request costs
    assert len(books) <= 10


@pytest.mark.asyncio
@respx.mock
async def test_fetch_sports_returns_list():
    respx.get(f"{_ODDS_BASE}/sports/").mock(
        return_value=httpx.Response(
            200,
            json=[{"key": "americanfootball_nfl", "title": "NFL", "active": True}],
        )
    )
    async with httpx.AsyncClient() as client:
        sports = await fetch_sports(client)
    assert len(sports) == 1
    assert sports[0]["key"] == "americanfootball_nfl"


def test_parse_game_maps_bookmakers():
    game = _parse_game(_NFL_GAME_FIXTURE)
    assert game.game_id == "abc123"
    assert len(game.bookmakers) == 2
    pinnacle = next(b for b in game.bookmakers if b.key == "pinnacle")
    assert len(pinnacle.markets) == 2


def test_parse_game_spread_has_point():
    game = _parse_game(_NFL_GAME_FIXTURE)
    pinnacle = next(b for b in game.bookmakers if b.key == "pinnacle")
    spreads = next(m for m in pinnacle.markets if m.key == "spreads")
    chiefs = next(o for o in spreads.outcomes if "Chiefs" in o.name)
    assert chiefs.point == -3.5
    assert chiefs.price == -110


def test_parse_game_h2h_no_point():
    game = _parse_game(_NFL_GAME_FIXTURE)
    fanduel = next(b for b in game.bookmakers if b.key == "fanduel")
    h2h = next(m for m in fanduel.markets if m.key == "h2h")
    assert all(o.point is None for o in h2h.outcomes)


def test_parse_game_missing_required_field_returns_none():
    bad = {k: v for k, v in _NFL_GAME_FIXTURE.items() if k != "home_team"}
    assert _parse_game(bad) is None


def test_parse_game_skips_malformed_outcome():
    fixture = {
        "id": "g1",
        "sport_key": "americanfootball_nfl",
        "commence_time": "2026-01-15T20:00:00Z",
        "home_team": "A",
        "away_team": "B",
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "A", "price": -110},
                            {"name": "B"},  # missing price, must be skipped
                        ],
                    }
                ],
            }
        ],
    }
    game = _parse_game(fixture)
    assert game is not None
    h2h = game.bookmakers[0].markets[0]
    assert len(h2h.outcomes) == 1
    assert h2h.outcomes[0].name == "A"


@pytest.mark.asyncio
@respx.mock
async def test_fetch_nfl_odds_skips_malformed_game():
    malformed = {"id": "broken", "bookmakers": []}  # no home/away/commence_time
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, json=[malformed, _NFL_GAME_FIXTURE])
    )
    async with httpx.AsyncClient() as client:
        games = await fetch_odds(client, "americanfootball_nfl")
    assert len(games) == 1
    assert games[0].game_id == "abc123"


_NFL_SCORE_FIXTURE = {
    "id": "abc123",
    "sport_key": "americanfootball_nfl",
    "commence_time": "2026-01-15T20:00:00Z",
    "completed": True,
    "home_team": "Kansas City Chiefs",
    "away_team": "Las Vegas Raiders",
    "scores": [
        {"name": "Kansas City Chiefs", "score": "27"},
        {"name": "Las Vegas Raiders", "score": "20"},
    ],
    "last_update": "2026-01-16T00:10:00Z",
}


@pytest.mark.asyncio
@respx.mock
async def test_fetch_nfl_scores_parses_final_scores():
    upcoming = {
        "id": "def456",
        "completed": False,
        "home_team": "Buffalo Bills",
        "away_team": "Miami Dolphins",
        "scores": None,
    }
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/scores/").mock(
        return_value=httpx.Response(200, json=[_NFL_SCORE_FIXTURE, upcoming])
    )
    async with httpx.AsyncClient() as client:
        scores = await fetch_scores(client, "americanfootball_nfl")

    assert len(scores) == 2
    final = scores[0]
    assert final.game_id == "abc123"
    assert final.completed is True
    assert final.home_score == 27
    assert final.away_score == 20
    assert scores[1].completed is False
    assert scores[1].home_score is None


@pytest.mark.asyncio
@respx.mock
async def test_fetch_odds_hits_the_requested_sport():
    from fairline.clients.odds_api import fetch_odds

    route = respx.get(f"{_ODDS_BASE}/sports/basketball_nba/odds/").mock(
        return_value=httpx.Response(200, json=[])
    )
    async with httpx.AsyncClient() as client:
        games = await fetch_odds(client, "basketball_nba")

    assert route.called
    assert games == []


@pytest.mark.asyncio
async def test_fetch_odds_rejects_unknown_sport():
    from fairline.clients.odds_api import fetch_odds

    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError):
            await fetch_odds(client, "cricket_ipl")


# Eight partial branches in this module, every one a malformed-payload or
# bad-argument path. These are the only places the client decides what to do
# with something the vendor sent that it did not expect, so they are worth
# pinning even though none of them is reachable from a happy-path test.


def test_api_key_missing_raises_rather_than_sending_an_empty_key(monkeypatch):
    """An empty apiKey would be sent as a query parameter and come back 401,
    which reads as an outage. Failing here names the cause."""
    monkeypatch.delenv("ODDS_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="ODDS_API_KEY is not set"):
        _api_key()


def test_parse_game_skips_a_bookmaker_with_no_key_or_title():
    """A bookmaker entry with either field missing cannot be matched against
    RETAIL_BOOKS or the sharp list, so keeping it would put a nameless book in
    the snapshot."""
    raw = {
        "id": "g1",
        "sport_key": "americanfootball_nfl",
        "commence_time": "2026-01-15T20:00:00Z",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "bookmakers": [
            {"key": "pinnacle", "markets": []},          # no title
            {"title": "DraftKings", "markets": []},       # no key
            {
                "key": "fanduel",
                "title": "FanDuel",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "price": -120},
                            {"name": "Las Vegas Raiders", "price": 100},
                        ],
                    }
                ],
            },
        ],
    }

    game = _parse_game(raw)

    assert game is not None
    assert [bm.key for bm in game.bookmakers] == ["fanduel"]


def test_parse_game_skips_a_market_with_no_key():
    """Markets are looked up by key everywhere downstream, so a keyless one is
    unreachable data rather than a market with an empty name."""
    raw = {
        "id": "g1",
        "sport_key": "americanfootball_nfl",
        "commence_time": "2026-01-15T20:00:00Z",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "bookmakers": [
            {
                "key": "fanduel",
                "title": "FanDuel",
                "markets": [
                    # absent key and empty-string key are different inputs: the
                    # first is what .get() returns, the second is what the feed
                    # has actually sent, and only the falsy check catches both
                    {"outcomes": [{"name": "Kansas City Chiefs", "price": -120}]},
                    {"key": "", "outcomes": [{"name": "Kansas City Chiefs", "price": -120}]},
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "price": -120},
                            {"name": "Las Vegas Raiders", "price": 100},
                        ],
                    },
                ],
            }
        ],
    }

    game = _parse_game(raw)

    assert game is not None
    assert [m.key for m in game.bookmakers[0].markets] == ["h2h"]


@respx.mock
async def test_fetch_odds_drops_a_game_the_parser_refuses():
    """One good game and one missing its teams. The bad one is skipped rather
    than taking the whole fetch down, because a single malformed row should not
    cost the other games on the slate."""
    payload = [
        {"id": "broken", "sport_key": "americanfootball_nfl"},  # no teams
        {
            "id": "ok",
            "sport_key": "americanfootball_nfl",
            "commence_time": "2026-01-15T20:00:00Z",
            "home_team": "Kansas City Chiefs",
            "away_team": "Las Vegas Raiders",
            "bookmakers": [],
        },
    ]
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, json=payload)
    )

    async with httpx.AsyncClient() as client:
        games = await fetch_odds(client, "americanfootball_nfl")

    assert [g.game_id for g in games] == ["ok"]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'{"message": "try again soon"}', id="an-object"),
        pytest.param(b'[{"id": "\xff"}]', id="not-utf-8"),
    ],
)
@respx.mock
async def test_an_unreadable_200_fails_the_way_broken_json_does(body):
    # the watcher waits this error out and the odds agent calls it malformed
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/odds/").mock(
        return_value=httpx.Response(200, content=body)
    )

    async with httpx.AsyncClient() as client:
        with pytest.raises(json.JSONDecodeError):
            await fetch_odds(client, "americanfootball_nfl")


async def test_fetch_scores_rejects_an_unsupported_sport():
    """Raises before the request is built, so an unsupported sport costs no API
    call against the monthly quota."""
    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="unsupported sport"):
            await fetch_scores(client, "cricket_ipl")


async def test_fetch_event_props_rejects_an_unsupported_sport():
    from fairline.clients.odds_api import fetch_event_props

    async with httpx.AsyncClient() as client:
        with pytest.raises(ValueError, match="unsupported sport"):
            await fetch_event_props(client, "cricket_ipl", "evt-1")


class TestParseScore:
    def test_missing_id_or_teams_returns_none(self):
        assert _parse_score({"home_team": "A", "away_team": "B"}) is None
        assert _parse_score({"id": "g1", "away_team": "B"}) is None
        assert _parse_score({"id": "g1", "home_team": "A"}) is None

    def test_a_score_entry_naming_neither_team_is_ignored(self):
        """The feed has carried entries for a third name before. Matching on
        neither branch has to leave both scores alone rather than assign the
        value to whichever was checked last."""
        score = _parse_score({
            "id": "g1",
            "completed": True,
            "home_team": "Kansas City Chiefs",
            "away_team": "Las Vegas Raiders",
            "scores": [
                {"name": "Kansas City Chiefs", "score": "27"},
                {"name": "Las Vegas Raiders", "score": "20"},
                # last on purpose: an else: instead of the elif would overwrite
                # away_score with this, and an earlier position would be masked
                # by the Raiders entry landing after it
                {"name": "Some Other Team", "score": "99"},
            ],
        })

        assert (score.home_score, score.away_score) == (27, 20)


@respx.mock
async def test_fetch_scores_drops_a_score_the_parser_refuses():
    """Same shape as the odds fetch: one malformed row should not cost the rest
    of the slate. This is the scores loop rather than the odds loop; they have
    separate parsers and separate skip branches."""
    payload = [
        {"id": "broken"},  # no teams
        {
            "id": "ok",
            "completed": True,
            "home_team": "Kansas City Chiefs",
            "away_team": "Las Vegas Raiders",
            "scores": [
                {"name": "Kansas City Chiefs", "score": "27"},
                {"name": "Las Vegas Raiders", "score": "20"},
            ],
        },
    ]
    respx.get(f"{_ODDS_BASE}/sports/americanfootball_nfl/scores/").mock(
        return_value=httpx.Response(200, json=payload)
    )

    async with httpx.AsyncClient() as client:
        scores = await fetch_scores(client, "americanfootball_nfl")

    assert [s.game_id for s in scores] == ["ok"]
    assert (scores[0].home_score, scores[0].away_score) == (27, 20)


def test_kickoffs_keep_the_utc_the_api_sends():
    kickoff = datetime(2026, 1, 15, 20, tzinfo=timezone.utc)

    assert _parse_game(_NFL_GAME_FIXTURE).commence_time == kickoff
    assert _parse_score(_NFL_GAME_FIXTURE).commence_time == kickoff


def test_a_game_with_an_unparseable_kickoff_is_skipped(caplog):
    import logging

    from fairline.clients.odds_api import _parse_game

    base = {
        "id": "evt-1",
        "sport_key": "americanfootball_nfl",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "bookmakers": [],
    }

    with caplog.at_level(logging.WARNING, logger="fairline.clients.odds_api"):
        # A string the parser rejects, and a non-string, which raises a
        # different exception. Both have to be the same skip.
        assert _parse_game({**base, "commence_time": "not-a-timestamp"}) is None
        assert _parse_game({**base, "commence_time": 1731196800}) is None

    # Dropping one malformed game is right; a ValueError out of the parser
    # would take the whole slate with it.
    assert sum("bad commence_time" in r.message for r in caplog.records) == 2


def test_an_outcome_with_an_unusable_price_is_dropped_without_the_market(caplog):
    import logging

    from fairline.clients.odds_api import _parse_game

    raw = {
        "id": "evt-1",
        "sport_key": "americanfootball_nfl",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "commence_time": "2026-01-15T20:00:00Z",
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "price": "even"},
                            {"name": "Las Vegas Raiders", "price": -110},
                        ],
                    }
                ],
            }
        ],
    }

    with caplog.at_level(logging.WARNING, logger="fairline.clients.odds_api"):
        game = _parse_game(raw)

    # The good side of the market survives. Devig needs both sides, so the
    # pair is refused downstream rather than here, but losing the whole book
    # over one bad price would also lose every other market it posted.
    outcomes = game.bookmakers[0].markets[0].outcomes
    assert [o.name for o in outcomes] == ["Las Vegas Raiders"]
    assert any("bad price/point" in r.message for r in caplog.records)


@pytest.mark.parametrize("kickoff", ["whenever", 1731196800])
def test_a_score_payload_with_a_bad_kickoff_keeps_the_scores(kickoff):
    from fairline.clients.odds_api import _parse_score

    raw = {
        "id": "evt-1",
        "sport_key": "americanfootball_nfl",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "commence_time": kickoff,
        "completed": True,
        "scores": [
            {"name": "Kansas City Chiefs", "score": "27"},
            {"name": "Las Vegas Raiders", "score": "20"},
        ],
    }

    score = _parse_score(raw)

    # Grading needs the scores, not the kickoff, so an unreadable timestamp
    # must not discard a completed result.
    assert score.commence_time is None
    assert (score.home_score, score.away_score) == (27, 20)


def test_a_non_numeric_score_entry_is_ignored():
    from fairline.clients.odds_api import _parse_score

    raw = {
        "id": "evt-1",
        "sport_key": "americanfootball_nfl",
        "home_team": "Kansas City Chiefs",
        "away_team": "Las Vegas Raiders",
        "commence_time": "2026-01-15T20:00:00Z",
        "completed": False,
        "scores": [
            {"name": "Kansas City Chiefs", "score": None},
            {"name": "Las Vegas Raiders", "score": "20"},
        ],
    }

    score = _parse_score(raw)

    # A game in progress can carry a null score for one side. int(None) would
    # end the whole grading pass.
    assert score.home_score is None
    assert score.away_score == 20
