"""LangGraph state schema and Pydantic models for Fairline.

All agent nodes operate on FairlineState. The HITL interrupt checkpoint
lives between pick_agent and validate_agent. The graph checkpoints to
MemorySaver, so a pending approval does not survive a restart; the runs,
picks and CLV rows do, because those are written to Postgres directly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Outcome(BaseModel):
    name: str
    price: int  # American odds
    point: float | None = None  # spread, total, or prop line
    description: str | None = None  # player name on prop markets


class MarketOdds(BaseModel):
    key: str  # "h2h" | "spreads" | "totals"
    outcomes: list[Outcome]


class BookmakerOdds(BaseModel):
    key: str  # e.g. "pinnacle", "draftkings"
    title: str
    markets: list[MarketOdds]


class GameSnapshot(BaseModel):
    game_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: datetime
    bookmakers: list[BookmakerOdds]


class GameScore(BaseModel):
    """Final or in-progress score from the Odds API scores endpoint."""
    game_id: str
    completed: bool
    commence_time: datetime | None = None
    home_team: str
    away_team: str
    home_score: int | None = None
    away_score: int | None = None


def american_to_prob(odds: int) -> float:
    """Convert American odds to raw implied probability (before vig removal)."""
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)


def remove_vig(probs: list[float]) -> list[float]:
    """Normalize a list of raw implied probabilities to sum to 1.0."""
    total = sum(probs)
    if total <= 0:
        return probs
    return [p / total for p in probs]


def blend_probability(sharp_prob: float, sim_prob: float | None, sim_weight: float) -> float:
    """Weighted blend of the sharp no-vig probability and a simulation estimate.

    Sharp-dominant by design: the sim earns weight only through demonstrated
    CLV on picks where it disagreed with the market (see `fairline sim-report`).
    """
    if sim_prob is None:
        return sharp_prob
    w = min(1.0, max(0.0, sim_weight))
    return (1 - w) * sharp_prob + w * sim_prob


class SimLine(BaseModel):
    """Caller-supplied simulation probability for one side of a market."""
    home_team: str
    away_team: str
    market: str
    selection: str
    probability: float = Field(ge=0.0, le=1.0)


class FairLine(BaseModel):
    """No-vig fair probability derived from a single bookmaker's market."""
    game_id: str
    market: str
    outcomes: list[str]
    fair_probs: list[float]  # indexed to match outcomes; sum to 1.0
    source_book: str


class PickCandidate(BaseModel):
    pick_id: str
    game_id: str
    sport: str = "americanfootball_nfl"
    home_team: str
    away_team: str
    commence_time: datetime
    market: str  # "spreads" | "totals" | "h2h"
    selection: str  # e.g., "Kansas City Chiefs -3.5"
    best_book: str
    best_price: int  # American odds
    sharp_probability: float  # no-vig Pinnacle (or best sharp) fair prob
    sim_probability: float | None = None  # model simulation if available
    blended_probability: float  # final blended fair prob
    implied_probability: float  # retail book's raw implied prob (pre-vig)
    edge_pct: float  # blended_probability - implied_probability
    ev_pct: float  # expected value as a % of wager
    confidence: Literal["high", "medium", "low"]
    rationale: str
    source: str = "model"  # which agent produced this pick; the leaderboard groups by it
    risk_flags: list[str] = Field(default_factory=list)
    approved: bool | None = None


class ApprovedPick(BaseModel):
    pick: PickCandidate
    approved_at: datetime
    user_id: str


class BetSlip(BaseModel):
    pick_id: str
    selection: str
    book: str
    price: int
    stake_units: float
    prepared_at: datetime


class FairlineState(TypedDict):
    # Input
    sport: str
    target_date: str  # ISO date, e.g., "2026-01-15"
    user_id: str
    sim_lines: list[SimLine]
    sim_scenarios: dict
    pick_messages: list[dict]
    pick_turns: int
    pick_tool_names: list[str]

    # OddsAgent output
    games: list[GameSnapshot]
    fair_lines: list[FairLine]

    # TrendsAgent output: team -> {"su", "ats", "ou", "n"} records
    team_trends: dict

    # WeatherAgent output: game_id -> {"wind_mph", "temp_f", "precip_prob"}
    game_weather: dict

    # InjuryAgent output: team -> {"adjustment", "notes"}
    team_injuries: dict

    # StatsAgent output: team -> BALLDONTLIE season stat dict
    team_stats: dict

    # StatsAgent output: team -> list of player season stat dicts (NFL/MLB only)

    # SignalAgent output: game_id -> list of formatted steam-move event strings
    steam_signal: dict

    # PickAgent output
    candidates: list[PickCandidate]

    # HITL approval (populated after interrupt + resume)
    approved_picks: list[ApprovedPick]

    # Bet slip preparation
    bet_slips: list[BetSlip]

    # Run metadata
    run_id: str
    error: str | None
