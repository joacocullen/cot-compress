"""Utilities for checking whether preserved reasoning reached the prompt."""

from __future__ import annotations

import copy
from typing import Callable, Iterable


def reasoning_snippets(messages: Iterable[dict], *, preserve: bool) -> list[str]:
    if not preserve:
        return []
    out = []
    for msg in messages or []:
        if msg.get("role") != "assistant":
            continue
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            out.append(reasoning.strip())
    return out


def inject_preserved_reasoning(messages: list[dict], *, preserve: bool) -> list[dict]:
    """Move assistant reasoning_content into content for tokenizers that ignore it."""

    cloned = copy.deepcopy(messages or [])
    if not preserve:
        return cloned
    for msg in cloned:
        if msg.get("role") != "assistant":
            continue
        reasoning = msg.pop("reasoning_content", None)
        if not isinstance(reasoning, str) or not reasoning.strip():
            continue
        content = msg.get("content") or ""
        if "<think>" in str(content):
            continue
        msg["content"] = f"<think>\n{reasoning.strip()}\n</think>\n\n{content}"
    return cloned


def preserved_reasoning_diagnostics(
    prompt: str,
    messages: list[dict],
    *,
    preserve: bool,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, int | bool]:
    snippets = reasoning_snippets(messages, preserve=preserve)
    contained = [snippet for snippet in snippets if snippet in (prompt or "")]
    token_count = 0
    if token_counter is not None:
        token_count = sum(int(token_counter(snippet)) for snippet in contained)
    return {
        "prompt_reasoning_expected_messages": len(snippets),
        "prompt_reasoning_messages": len(contained),
        "prompt_missing_reasoning_messages": len(snippets) - len(contained),
        "prompt_reasoning_tokens": token_count,
        "prompt_contains_preserved_reasoning": bool(snippets) and len(contained) == len(snippets),
    }
