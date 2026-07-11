"""Central memory-policy hooks for agentic PT experiments.

The agent loop should stay fixed across conditions. These helpers make the
single intended intervention explicit: what happens to prior assistant
``reasoning_content`` before the next model call.
"""

from __future__ import annotations

import copy
from typing import Any

from ..serving.prompt_diagnostics import inject_preserved_reasoning
from .schema import PRESERVE_THINKING, VISIBLE_HISTORY


MEMORY_POLICIES = (VISIBLE_HISTORY, PRESERVE_THINKING)


def chat_template_kwargs_for_policy(base_kwargs: dict | None, memory_policy: str) -> dict:
    """Return Qwen/MLX chat-template kwargs for a memory policy."""

    if memory_policy not in MEMORY_POLICIES:
        raise ValueError(f"Politica de memoria desconocida: {memory_policy!r}")
    out = dict(base_kwargs or {})
    out.setdefault("enable_thinking", True)
    out["preserve_thinking"] = memory_policy == PRESERVE_THINKING
    return out


def apply_memory_policy(
    messages: list[dict[str, Any]],
    *,
    memory_policy: str,
    inject_into_content: bool = False,
) -> list[dict[str, Any]]:
    """Apply the experimental memory policy to chat messages.

    ``visible_history`` keeps assistant visible content but strips hidden
    reasoning. ``preserve_thinking`` keeps ``reasoning_content``. Some backends
    ignore non-standard message fields, so callers can ask for conservative
    ``<think>...</think>`` content injection after choosing the policy.
    """

    if memory_policy not in MEMORY_POLICIES:
        raise ValueError(f"Politica de memoria desconocida: {memory_policy!r}")
    cloned = copy.deepcopy(messages or [])
    if memory_policy == VISIBLE_HISTORY:
        for msg in cloned:
            if msg.get("role") == "assistant":
                msg.pop("reasoning_content", None)
                msg.pop("reasoning", None)
        return cloned
    if inject_into_content:
        return inject_preserved_reasoning(cloned, preserve=True)
    return cloned
