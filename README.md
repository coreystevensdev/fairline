# Fairline

[![CI](https://github.com/coreystevensdev/fairline/actions/workflows/ci.yml/badge.svg)](https://github.com/coreystevensdev/fairline/actions/workflows/ci.yml)
[![810 tests](https://img.shields.io/badge/tests-810-brightgreen)](https://github.com/coreystevensdev/fairline/actions/workflows/ci.yml)

Fairline is a research tool for sports betting prices. An AI agent looks for odds that seem mispriced, code checks the agent's work, and a person approves every pick.

**[Try the live demo](https://fairline.coreystevens.dev/demo)** or [see the dashboard](https://fairline.coreystevens.dev/)

Built with Python, LangGraph, Claude, FastAPI and PostgreSQL.

![Fairline's approval step. Two suggested picks are listed with their prices and expected value, and the run is paused until a person confirms the ticked ones or declines them all.](docs/demo.png)

> [!NOTE]
> The public site uses sample data, and Fairline never places a bet.

## Problem

Every sportsbook sets its own price on a game, and each price has a fee built in. Finding a good one means comparing many books and repeating the same math. An AI agent can do that legwork, but it can also invent a number or sound too sure of itself.

## Solution

Fairline collects odds, injuries, weather and team stats, takes the built-in fee out of the prices, and simulates each game from past results. The AI agent then looks up what it needs and suggests picks.

Code checks the picks before a person sees them. The whole list goes back to the agent, with the reasons, if any pick:

- names a game or bet that does not exist
- quotes a percentage or price that is not in the data
- claims more confidence than the prices support

A person then approves or declines them. Approved picks are saved last, by the step the picture calls the validator.

## Evaluation

| Check | Result | What it tells you |
| --- | --- | --- |
| Math cases | 18 of 18 pass | Removing the fee and comparing with the closing price match worked examples. The other ten test a copied formula or sample picks, so they prove less |
| Automated tests | 810 pass | The code, including the rules that send picks back, does what it should |
| Quality of the picks | Not measured | There is no evidence yet that the agent's picks win |

## Architecture

```mermaid
flowchart LR
    O["Get odds,<br/>remove the fee"] --> R["Weather, injuries, stats and<br/>line moves, all at once"]
    R --> S["Trends, then<br/>simulations"]
    S --> C["Claude chooses<br/>its lookups"]
    C <--> K["Prices, line history,<br/>simulations"]
    C --> V{"Code checks<br/>the picks"}
    V -->|sent back with a reason| C
    V -->|passed| H{"Person<br/>approves"}
    H --> D[("PostgreSQL")]
```

Only the Claude step decides what to do next, and it gets at most 6 turns with 8 lookups each. Everything else runs in a fixed order. The [full graph](docs/readme-engineering-reference.md#how-it-works) has 11 nodes.

## Tech stack

| Layer | Technology | Why |
| --- | --- | --- |
| Workflow | LangGraph | Runs the research steps side by side and can stop for a person's approval |
| AI model | Claude with tool use | Chooses its own lookups, but every call has to fit a strict format |
| Odds | The Odds API | One request returns a reference price and the retail prices it is compared with |
| API | FastAPI with hashed API keys | The server reads the user from the key, so a caller cannot claim to be someone else |
| Storage | PostgreSQL | Keeps approved picks, so each price can be compared with the last one before the game |
| Spending limit | [rolling-cost-cap](https://github.com/coreystevensdev/rolling-cost-cap) | Checks what a model call could cost before making it, so a runaway job stops at the budget |

## Getting started

```bash
git clone https://github.com/coreystevensdev/fairline.git
cd fairline
cp .env.example .env     # add your Anthropic, Odds API and BALLDONTLIE keys
docker compose up        # then open http://localhost:8000
```

The [engineering reference](docs/readme-engineering-reference.md#getting-started) shows how to create a user, start a run and approve it. Simulations stay empty until you [load past results](docs/readme-engineering-reference.md#running-a-season).

## Testing

```bash
pip install -e ".[dev]"
pytest -q          # no API keys or network needed
python -m eval     # the 18 math cases
```

CI requires 100% statement and branch coverage.

## Known limitations

- Nothing here shows that the agent's picks win. The demo replays one recorded run on sample data.
- The code check confirms that each price and percentage appears somewhere in the data, not that it belongs to that game. It can't judge the agent's reasoning.
- Runs waiting for approval and the spending total are held in memory. A restart drops the runs and sets the total back to zero.
- Pinnacle is its first choice for a reference price, but live requests only ask for US sportsbooks, so they would use BetOnline or MyBookie.

[The full list](docs/readme-engineering-reference.md#known-limitations) has more, and [known-limitations.md](docs/known-limitations.md) covers each sport's data.

## Documentation

- [Engineering reference](docs/readme-engineering-reference.md): data sources, simulation model, commands and tracing
- [Matchup agent design](docs/matchup-agent-design.md) and [simulation design](docs/sim-design.md)
- [Evaluation cases](eval/dataset.jsonl)

## License

[MIT](LICENSE)
