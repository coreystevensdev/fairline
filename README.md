# Fairline

[![CI](https://github.com/coreystevensdev/fairline/actions/workflows/ci.yml/badge.svg)](https://github.com/coreystevensdev/fairline/actions)
[![807 tests](https://img.shields.io/badge/tests-807-brightgreen)](https://github.com/coreystevensdev/fairline/actions)
[![18-case eval](https://img.shields.io/badge/eval-18%20cases-blue)](eval/dataset.jsonl)

Fairline is a Python research application for sports market data and human-reviewed model outputs. It uses LangGraph to coordinate data collection, a bounded Claude tool loop and an approval checkpoint before recording candidates.

[Public dashboard](https://fairline.coreystevens.dev/) · [Recorded approval demo](https://fairline.coreystevens.dev/demo)

The dashboard uses labeled sample data. The interactive demo replays a recorded agent run without calling a model. Neither demonstrates real-world returns, and the application does not place wagers.

## Architecture

```mermaid
flowchart TD
    A[POST /api/runs] --> B[odds_agent: fetch Pinnacle odds, strip vig]
    B -->|error| Z[END]
    B -->|success, fan out via Send| C[weather_agent]
    B -->|success, fan out via Send| D[injury_agent]
    B -->|success, fan out via Send| S[stats_agent]
    B -->|success, fan out via Send| G1[signal_agent]
    C --> E[trends_agent]
    D --> E
    S --> E
    G1 --> E
    E --> F[sim_agent]
    F --> G[pick_agent: Claude tool loop]
    G -->|tool calls| T[pick_tools: price_check, line_history, simulate]
    T -->|results, or a rejected submit| G
    T -->|submit_picks accepted| H{hitl_review: LangGraph interrupt}
    G -->|error, or nothing to price| H
    H --> I[User reviews candidates via GET /api/runs/id]
    I --> J[POST /api/runs/id/approve]
    J --> K[validate_agent: record CLV baseline]
    K --> L[END]
```

`weather_agent`, `injury_agent`, `stats_agent`, and `signal_agent` run in parallel via LangGraph's `Send()` API and share no data dependency; all four converge on `trends_agent` before the sim runs.

Weather, injury, statistics and signal nodes run concurrently using LangGraph's Send API. The pick agent is the only model-directed step; the remaining graph follows a fixed sequence. Code validates submitted candidates before the human approval checkpoint. PostgreSQL stores approved records and run status.

## Engineering highlights

- Structured tool calls with bounded execution and deterministic output validation.
- Human approval through LangGraph interrupt and resume.
- API-key authentication with server-side ownership checks.
- Model spending controls through the rolling-cost-cap Python package.
- LangSmith tracing for graph execution and approval.
- Historical records and closing-line comparison for research.

## Technology stack

| Layer | Tools |
| --- | --- |
| API | Python, FastAPI, httpx |
| Orchestration | LangGraph, Anthropic Claude |
| Data | PostgreSQL, SQLAlchemy |
| Testing | pytest, respx |
| Observability | LangSmith |
| Billing integration | Stripe webhooks |

## Getting started

```bash
cp .env.example .env
# fill in ANTHROPIC_API_KEY, ODDS_API_KEY, BALLDONTLIE_API_KEY
docker compose up
```

API is available at `http://localhost:8000`. The `/health` endpoint confirms the service is running.

Without `DATABASE_URL` the service still runs picks end to end but skips persistence, logging a warning at boot. Set `FAIRLINE_ENV=production` to turn that fallback into a boot failure; a deployment that silently drops pick history has no CLV record.

**Create a user and API key:**

```bash
python -m fairline create-user --email you@example.com
```

The key is printed once; only its SHA-256 hash is stored. Identity comes from the key on every request, so there is no user_id field anywhere in the API. Without `DATABASE_URL` (local demo), requests run as a fixed `demo` principal and no key is needed.

**Start a picks run:**

```bash
curl -s -X POST http://localhost:8000/api/runs \
  -H "Authorization: Bearer $FAIRLINE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"sport": "americanfootball_nfl"}' | jq
```

**Approve candidates:**

```bash
curl -s -X POST http://localhost:8000/api/runs/{run_id}/approve \
  -H "Authorization: Bearer $FAIRLINE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"approved_pick_ids": ["pick-uuid-1", "pick-uuid-2"]}' | jq
```

### Tracing

Add your LangSmith key to `.env` to enable run tracing:

```bash
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=fairline
```

Each picks run produces two traces in the LangSmith UI:

- `picks/americanfootball_nfl/2026-01-15` -- covers odds fetch, fair-line derivation, Claude pick generation, and the HITL pause
- `approve/<run_id[:8]>` -- covers the resume and pick persistence

Tracing is optional. The service starts and runs normally without `LANGCHAIN_API_KEY` set.

**Run tests (no API keys needed):**

```bash
pip install -e ".[dev]"
pytest -q
```

---

## Testing and evaluation

The repository reports 807 automated tests and an 18-case deterministic evaluation dataset. The evaluation covers probability normalization, expected value calculations, closing-line calculations, filtering and structural validity. It does not measure model prediction quality.

Run the offline evaluation without API keys:

```bash
pip install -e ".[dev]"
python -m eval
```

The documented result is 18/18 passing. The expected-value calculation in the harness duplicates the production formula; other core calculations are imported from the application.

## Known limitations

- Pending approvals and agent transcripts are stored in memory and do not survive restarts.
- Closing-line data is a near-start snapshot, not necessarily the final market price.
- The public dashboard uses seeded data; there is no evidence that the agent improves prediction performance.
- Stripe updates the subscription flag, but application features do not currently enforce it.
- The spending ledger is process-local and resets on restart.
- Figure validation does not establish that narrative claims, directions or arithmetic are correct.
- Data availability varies by sport and provider.

See [engineering reference](docs/readme-engineering-reference.md#known-limitations) and [additional limitations](docs/known-limitations.md).

## Documentation

- [Engineering reference](docs/readme-engineering-reference.md): data sources, implementation details, operational commands and evaluation.
- [Matchup agent design](docs/matchup-agent-design.md)
- [Known limitations](docs/known-limitations.md)
- [Evaluation dataset](eval/dataset.jsonl)
