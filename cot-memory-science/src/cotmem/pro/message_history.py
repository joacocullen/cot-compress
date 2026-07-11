"""The explicit ``message_history_v3`` intervention and native-template gate."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from .schema import CANONICAL_STRATEGIES, MESSAGE_HISTORY_PROTOCOL


CompressionFunction = Callable[[str, str, Mapping[str, Any]], str]


@dataclass(frozen=True)
class TemplateGateResult:
    passed: bool
    strategy: str
    canary_sha256: str
    reasoning_expected: bool
    reasoning_observed: bool
    blocker: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": MESSAGE_HISTORY_PROTOCOL,
            "passed": self.passed,
            "strategy": self.strategy,
            "canary_sha256": self.canary_sha256,
            "reasoning_expected": self.reasoning_expected,
            "reasoning_observed": self.reasoning_observed,
            "blocker": self.blocker,
        }


def normalize_strategy(strategy: str) -> str:
    aliases = {
        "preserve_thinking": "full_cot",
        "visible_history": "answer_only",
    }
    return aliases.get(strategy, strategy)


def apply_message_history_v3(
    messages: list[dict[str, Any]],
    *,
    strategy: str,
    compressor: Optional[CompressionFunction] = None,
    compression_context: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Apply exactly one memory intervention without touching user/tool history.

    Compressed arms replace only prior assistant reasoning.  They never receive
    or replace the visible answer.  ``discard`` drops natural assistant turns
    while retaining assistant tool-call scaffolding required by chat templates.
    No ``<think>`` content fallback exists in this protocol.
    """

    strategy = normalize_strategy(strategy)
    valid = strategy in CANONICAL_STRATEGIES or strategy.startswith("custom:")
    if not valid:
        raise ValueError(f"Unknown message-history strategy: {strategy}")
    if (strategy in {"structured", "summary", "caveman"} or strategy.startswith("custom:")) and compressor is None:
        raise ValueError(f"Strategy {strategy} requires an explicit compressor")

    context = dict(compression_context or {})
    out: list[dict[str, Any]] = []
    for original in messages or []:
        message = copy.deepcopy(original)
        if message.get("role") != "assistant":
            out.append(message)
            continue

        reasoning = _reasoning(message)
        message.pop("reasoning", None)
        message.pop("reasoning_content", None)

        if strategy == "discard":
            if _is_tool_scaffolding(message):
                message["content"] = ""
                out.append(message)
            continue
        if strategy == "answer_only":
            out.append(message)
            continue
        if strategy == "full_cot":
            if reasoning:
                message["reasoning_content"] = reasoning
            out.append(message)
            continue

        compressed = compressor(reasoning, strategy, context) if reasoning else ""
        if not isinstance(compressed, str):
            raise TypeError("Compressor must return text")
        if reasoning and not compressed.strip():
            raise ValueError("Compressor returned empty text for non-empty reasoning")
        if compressed:
            message["reasoning_content"] = compressed
        out.append(message)
    return out


def verify_native_template(
    apply_template: Callable[[list[dict[str, Any]]], str],
    *,
    strategy: str,
) -> TemplateGateResult:
    """Prove that the backend template honors native ``reasoning_content``.

    The canary is supplied only as a non-standard message field.  Seeing it in
    the rendered prompt proves the backend did not silently discard reasoning;
    absence is required for answer-only/discard.  Template errors are returned
    as blockers rather than downgraded to tag injection.
    """

    strategy = normalize_strategy(strategy)
    canary = "COTMEM_NATIVE_REASONING_CANARY_7f86c09a6d"
    messages = [
        {"role": "system", "content": "Template conformance test."},
        {"role": "user", "content": "Remember the hidden state."},
        {
            "role": "assistant",
            "content": "Acknowledged.",
            "reasoning_content": canary,
        },
        {"role": "user", "content": "Continue."},
    ]
    expected = strategy not in {"answer_only", "discard"}
    try:
        transformed = apply_message_history_v3(
            messages,
            strategy=strategy,
            compressor=lambda reasoning, _strategy, _context: reasoning,
        )
        prompt = apply_template(transformed)
        if not isinstance(prompt, str):
            raise TypeError("apply_template must return text")
        observed = canary in prompt
        passed = observed == expected
        blocker = "" if passed else (
            "Native reasoning payload was discarded by the template"
            if expected
            else "Reasoning leaked into an arm that must exclude it"
        )
    except Exception as exc:
        observed = False
        passed = False
        blocker = f"{type(exc).__name__}: {exc}"
    return TemplateGateResult(
        passed=passed,
        strategy=strategy,
        canary_sha256=hashlib.sha256(canary.encode("utf-8")).hexdigest(),
        reasoning_expected=expected,
        reasoning_observed=observed,
        blocker=blocker,
    )


def _reasoning(message: Mapping[str, Any]) -> str:
    value = message.get("reasoning_content")
    if value is None:
        value = message.get("reasoning")
    return str(value or "")


def _is_tool_scaffolding(message: Mapping[str, Any]) -> bool:
    return bool(message.get("tool_calls") or message.get("function_call"))
