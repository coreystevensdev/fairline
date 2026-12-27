# Known limitations, in full

This document supplements the README with platform and sport-specific data-source limitations.

## Platform and data sources

- **The clv number ignores point drift.** A spread bet at -3.5 that closes at -4.0 is compared by price only. The closing line is stored in `closing_point`, so the drift is queryable (`SELECT selection, closing_point FROM picks`), but it is not folded into the single `clv` float; converting a half point of NFL spread movement to probability requires a push-chart model that is out of scope.
- **Grading has a 3-day window.** The scores endpoint reaches back at most 3 days. A pick whose game finished more than 3 days before `fairline grade` runs stays ungraded permanently; run it at least twice a week during the season.
- **API keys are minimal.** One key per user, no scopes, no expiry, rotation only via `create-user` re-run. Lookups compare SHA-256 hashes through a unique index; there is no per-key rate limiting, so a leaked key is fully capable until rotated. The review queue is shared between keys too. Anyone with a key can approve or reject a steam or matchup candidate, which takes it out of the queue for everybody, and an approved pick belongs to whoever approved it.
- **The sim weight is static.** `FAIRLINE_SIM_WEIGHT` applies uniformly to every pick and only changes when an operator reads `sim-report` and decides to change it. A calibrated system would fit the weight from the disagreement-bucket CLV; here that judgment is deliberately left to the human.
- **A caller's sim line is matched to a side by name, not by number.** The pick step reads the side at the front of `SimLine.selection` and ignores the number after it, so a line sent for Kansas City -2.5 is blended into Kansas City -3.5 when that is the sharp book's number, and its complement into the other side. The sim agent's own lines are always written at the sharp book's number, so only caller-supplied lines can miss. The gap is widest when the two numbers straddle 3, the most common NFL margin, as -2.5 and -3.5 do.
- **NHL and MLB totals spread the overtime goal across every game.** The scoring rates are fit from final scores, so the overtime or shootout goal is already in the mean. But that goal only lands on a game tied after regulation, which is always an even total, and the Poisson total spreads it over every game. A 3-3 tie finishes at 7 and crosses 6.5, while a 2-2 tie finishes at 5 and never crosses 5.5. With rates near 3 goals a side, and measured against the same model with the tie goal placed where it lands, the sim prices Over 6.5 about 2.3 points low, Over 5.5 about 2.7 points high, and a whole 6 within 0.3. The default 0.25 sim weight passes 0.6 to 0.7 points of that to a pick, and the Under takes the complement, so it carries the same error the other way. Extra innings do the same to MLB totals, unmeasured. Fixing it takes regulation-only rates plus the tie goal, and `game_results` stores final scores only.
- **BALLDONTLIE's free tier caps at 5 requests/minute.** Stats fetch failures, including rate-limit responses, degrade to skipping that team's stats for the run rather than blocking picks.
- **Player-level context comes only from the matchup engine's bulk endpoints** (nflverse, nba_api, pybaseball), so a sport that engine does not cover has no player-level context at all. `stats_agent` fetches team-level stats only: it used to also fetch per-team player stats from BALLDONTLIE, which nothing read while doubling the request count against a tier that caps at 5 requests/minute.
- **NFL's `position_matchup` split is bucketed by the player's own most-recently-recorded `PlayerGame.position`, not by which prop market is being bet.** A traditional RB used as a receiver on a given slate is still pooled with running backs, not wide receivers, since nflverse's own position label is what gets stored.
- **There is no prompt caching on the pick loop.** Every turn resends the full transcript and the tool definitions at the normal input price, so cost grows with each turn. The committed recording cost $0.078321 (about $0.08) for 3 turns, and a run that uses all 6 turns costs more.
- **`POST /api/runs` holds the request open for up to six model calls.** The pick step runs inside the request, not as a background job, so a slow run is a slow response. Model calls run one at a time per process, behind a module-level `asyncio` lock in `src/fairline/agents/pick.py`, so concurrent runs queue behind each other's model calls.
- **The demo replays one recorded run.** `/demo` shows a single recording of the loop, taken once against the live API, and prices it with the real functions. It never calls a model, so every visitor sees the same lookups, the same two picks and the same rationales.

## MLB

- **MLB batter props only.** Pitcher-strikeout props need a separate pitcher-grouped aggregation not built yet.
- **The vs-specific-pitcher split is now wired into live picking via MLB's official Stats API, but probable starters are frequently unannounced more than a day or two out, and can change after being announced (a scratched start).** `vs_pitcher` reflects whatever the schedule API has listed at the moment a candidate is generated, which may differ from the pitcher who actually takes the mound.
- **Park factors are a static table from FanGraphs' 2025 season data**, refreshed by hand once a year, not a live feed.
- **pybaseball has no documented API contract.** It scrapes Baseball Reference, Baseball Savant, and FanGraphs directly and can break if those sites change their HTML structure.
- **Teammate-out correlated splits are not implemented.** They need a lineups/roster source this codebase doesn't have.
- **The weather split is historical only** (how has this player performed in past bad-weather games), not a forecast for the specific upcoming game; wiring a live forecast into the CLI matchup path is future work.
- **Primetime detection uses a fixed Sunday-kickoff-hour heuristic** (19:00 or later) plus Monday/Thursday. A schedule change outside this heuristic, a Saturday game, won't get flagged as primetime.
- **"Bad weather" is a fixed wind/temperature heuristic** (wind >= 15 mph or temp <= 32F), not a graded scale. Games with no recorded temp or wind, typically domes, are excluded from the weather split rather than assumed good weather.

## NHL

- **The vs-specific-goalie split is computed and tested but not wired into live picking.** It needs the opposing starting goalie for an upcoming game, which isn't confirmed until pre-game, the same limitation MLB's vs-pitcher split had before its Stats API wiring.
- **No day/night split exists for NHL.** Every game is played indoors, so the dimension carries no information.
- **Rest days are derived from consecutive schedule dates, not a field the NHL's API provides directly.** A team's first backfilled game in a date range has no rest-days value.
- **The NHL's official API has no published OpenAPI spec or documented stability guarantee.** Every field this integration reads was verified against a real live response during development, not assumed from third-party documentation.

## NBA

- **stats.nba.com (nba_api's data source) is documented to block requests from cloud/datacenter IPs.** The backfill command may not run reliably from a typical cloud host. No free, reliable mitigation exists; a residential-IP relay or a non-hyperscaler VPS is the realistic option, passed via the `--proxy` flag.
- **No vs-specific-defender split exists for NBA**, unlike MLB's vs-pitcher and NHL's vs-goalie. No verified per-game defender-matchup data source was found; the one endpoint that identifies who guarded whom is season-aggregate only.
- **No day/night or surface split exists for NBA**; every game is played indoors on a standardized court.
- **Defense-vs-position uses broad position buckets (Guard/Forward/Center), not the granular PG/SG/SF/PF/C breakdown**; nba_api's own position data doesn't expose that level of detail.
- **Position data comes from a season's current roster snapshot (`CommonTeamRoster`), not a per-game record.** A player who changed teams or position designation mid-season may have a stale bucket until the next backfill.
- **A player-name mismatch between the box-score feed and the roster feed leaves that player's position unresolved (`None`).** The `position_matchup` split is silently omitted for their picks rather than guessed.
- **Rest days are derived from consecutive game dates, not a field nba_api provides directly.**
