"""The gate a submit_picks call passes before anything is priced."""

from __future__ import annotations

from fairline.agents.pick import build_candidates
from fairline.figures import untraced_figures
from fairline.state import FairlineState, PickCandidate

CONFIDENCES = ("high", "medium", "low")


def _figure_sources(messages: list[dict]) -> list[str]:
    sources = [messages[0]["content"]]
    for message in messages[1:]:
        if message["role"] != "user":
            continue
        sources += [
            block["content"]
            for block in message["content"]
            if block["type"] == "tool_result" and not block["is_error"]
        ]
    return sources


def check_submit(state: FairlineState, picks: list[dict]) -> tuple[list[PickCandidate], list[str]]:
    games = {g.game_id for g in state["games"]}
    lines = {(fl.game_id, fl.market): fl for fl in state["fair_lines"]}
    sources = _figure_sources(state["pick_messages"])

    errors: list[str] = []
    first_seen: dict[tuple[str, str, str], int] = {}
    for i, pick in enumerate(picks, 1):
        game_id = pick.get("game_id", "")
        market = pick.get("market", "")
        side = pick.get("side", "")

        if game_id not in games:
            errors.append(f'pick {i}: unknown game_id "{game_id}"')
            continue
        line = lines.get((game_id, market))
        if line is None:
            errors.append(f"pick {i}: no {market} line for {game_id}")
            continue
        if side not in line.outcomes:
            outcomes = ", ".join(f'"{o}"' for o in line.outcomes)
            errors.append(f'pick {i}: side "{side}" is not an outcome of {game_id} {market}. Outcomes: {outcomes}')
            continue

        earlier = first_seen.setdefault((game_id, market, side), i)
        if earlier != i:
            errors.append(f"pick {i}: duplicate of pick {earlier}")
        confidence = pick.get("confidence", "")
        if confidence not in CONFIDENCES:
            errors.append(f'pick {i}: confidence "{confidence}" is not one of {", ".join(CONFIDENCES)}')
        cited = " | ".join([pick.get("rationale", ""), *pick.get("risk_flags", [])])
        if untraced := untraced_figures(cited, sources):
            errors.append(f"pick {i}: cites {', '.join(untraced)}, not found in the brief or any tool result")

    if errors:
        return [], errors
    return build_candidates(state, state["games"], state["fair_lines"], picks), []
