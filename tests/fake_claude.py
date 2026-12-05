"""Scripted stand-in for the model call, built from the SDK's own response types."""

from __future__ import annotations

import copy
import uuid

from anthropic.types import Message, TextBlock, ToolUseBlock, Usage


def tool_use(name: str, input: dict, id: str | None = None) -> ToolUseBlock:
    return ToolUseBlock(id=id or f"toolu_{uuid.uuid4().hex[:8]}", input=input, name=name, type="tool_use")


def text(s: str) -> TextBlock:
    return TextBlock(text=s, type="text")


def message(
    *blocks,
    stop_reason: str = "tool_use",
    input_tokens: int = 3000,
    output_tokens: int = 400,
) -> Message:
    return Message(
        id=f"msg_{uuid.uuid4().hex[:8]}",
        content=list(blocks),
        model="scripted",
        role="assistant",
        type="message",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason=stop_reason,
    )


class ScriptedModel:
    """Replays one turn per call and keeps a copy of each request it was sent."""

    def __init__(self, *turns: Message):
        self._turns = iter(turns)
        self.requests: list[dict] = []

    def __call__(self, request: dict) -> Message:
        self.requests.append(copy.deepcopy(request))
        try:
            return next(self._turns)
        except StopIteration:
            raise IndexError("the script has no turn left for this call") from None
