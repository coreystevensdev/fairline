"""OddsAgent node.

Fetches live odds for whichever league the run asks for, computes no-vig fair
probabilities from a sharp-line reference, and stores both the raw game
snapshots and the derived fair lines on the state.

Four leagues are supported and NFL is only the default, so a run that sets
state["sport"] gets NBA, MLB or NHL from the same path.

A game with none of the three sharp books is dropped, not priced against
whatever book happens to be present. That is the point: the whole model rests
on a sharp line being the market's best estimate, and a fair probability
derived from a recreational book's vig is a worse number wearing the same name.
"""

from __future__ import annotations

import json
import logging

import httpx

from fairline.clients.odds_api import SHARP_PRIORITY, fetch_odds
from fairline.state import (
    FairLine,
    GameSnapshot,
    FairlineState,
    american_to_prob,
    remove_vig,
)

logger = logging.getLogger(__name__)


def best_sharp_book(game: GameSnapshot) -> str | None:
    """None when the game has none of the three, and odds_agent drops it."""
    book_keys = {bm.key for bm in game.bookmakers}
    for key in SHARP_PRIORITY:
        if key in book_keys:
            return key
    return None


def book_points(game: GameSnapshot, market: str, book: str | None) -> dict[str, float]:
    bm = next((b for b in game.bookmakers if b.key == book), None)
    mkt = next((m for m in bm.markets if m.key == market), None) if bm else None
    if mkt is None:
        return {}
    return {o.name: o.point for o in mkt.outcomes if o.point is not None}


def _derive_fair_line(game: GameSnapshot, market_key: str, source_book: str) -> FairLine | None:
    bm = next((b for b in game.bookmakers if b.key == source_book), None)
    if not bm:
        return None
    mkt = next((m for m in bm.markets if m.key == market_key), None)
    if not mkt or len(mkt.outcomes) < 2:
        return None
    raw_probs = [american_to_prob(o.price) for o in mkt.outcomes]
    fair = remove_vig(raw_probs)
    return FairLine(
        game_id=game.game_id,
        market=market_key,
        outcomes=[o.name for o in mkt.outcomes],
        fair_probs=fair,
        source_book=source_book,
    )


def fair_lines_for(games: list[GameSnapshot]) -> list[FairLine]:
    """Derive no-vig fair lines from each game's sharp reference book.

    Split out of odds_agent so the demo route derives its lines through this
    path instead of restating probabilities it did not compute. odds_agent
    keeps the network call; this is the arithmetic that follows it.
    """
    fair_lines: list[FairLine] = []
    for game in games:
        sharp_book = best_sharp_book(game)
        if not sharp_book:
            logger.warning("game=%s has no sharp-line reference -- skipping", game.game_id)
            continue
        for market in ("h2h", "spreads", "totals"):
            fl = _derive_fair_line(game, market, sharp_book)
            if fl:
                fair_lines.append(fl)
    return fair_lines


async def odds_agent(state: FairlineState, client: httpx.AsyncClient) -> dict:
    """Fetch current NFL odds and compute fair lines from the sharp reference."""
    sport = state.get("sport", "americanfootball_nfl")
    logger.info("odds_agent: fetching %s odds for date=%s", sport, state.get("target_date"))
    try:
        games = await fetch_odds(client, sport)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        # a month with no credits left is a 401 too, and only the body says so
        if "OUT_OF_USAGE_CREDITS" in exc.response.text:
            kind = "quota exceeded"
        elif status in (401, 403):
            kind = "authentication/authorization error"
        elif status == 429:
            kind = "rate limited"
        else:
            kind = f"HTTP {status} error"
        logger.error("odds_agent: %s: %s", kind, exc)
        return {"error": f"Odds fetch failed: {kind}: {exc}", "games": [], "fair_lines": []}
    except httpx.TimeoutException as exc:
        logger.error("odds_agent: request timed out: %s", exc)
        return {"error": f"Odds fetch failed: request timed out: {exc}", "games": [], "fair_lines": []}
    except httpx.RequestError as exc:
        logger.error("odds_agent: network error: %s", exc)
        return {"error": f"Odds fetch failed: network error: {exc}", "games": [], "fair_lines": []}
    except json.JSONDecodeError as exc:
        logger.error("odds_agent: malformed response body: %s", exc)
        return {"error": f"Odds fetch failed: malformed response body: {exc}", "games": [], "fair_lines": []}
    except (RuntimeError, ValueError) as exc:
        logger.error("odds_agent: configuration error: %s", exc)
        return {"error": f"Odds fetch failed: configuration error: {exc}", "games": [], "fair_lines": []}

    fair_lines = fair_lines_for(games)

    logger.info(
        "odds_agent: found %d games, derived %d fair lines",
        len(games),
        len(fair_lines),
    )
    return {"games": games, "fair_lines": fair_lines, "error": None}
