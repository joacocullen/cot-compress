"""Official Terminal-Bench import-hook agent for ``message_history_v3``.

The pinned Terminal-Bench harness imports this class through
``--agent-import-path``.  Keeping the intervention in the agent (instead of
post-processing the harness output) is what makes prior native reasoning enter
the next model prompt before a shell action is chosen.

This module deliberately imports Terminal-Bench lazily/optionally so the main
``cotmem`` environment can still probe readiness and run unit tests without the
benchmark's isolated dependencies installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ..message_history import apply_message_history_v3
from ..schema import MESSAGE_HISTORY_PROTOCOL
from .common import (
    CompressionEngine,
    GenerationSettings,
    ResearchModelClient,
    memory_messages,
)


HOOK_CONTRACT_VERSION = 1
AGENT_IMPORT_PATH = "cotmem.pro.brokers.terminal_agent:CoTCompressTerminalAgent"
TERMINAL_RESPONSE_FORMAT = {"type": "json_object"}
SYSTEM_PROMPT = """You are an agent solving an official Terminal-Bench task in a fresh shell.
Think privately when useful. Return one JSON object and no markdown:
{
  "state_analysis": "short visible summary",
  "commands": [
    {"keystrokes": "shell command", "is_blocking": true, "timeout_sec": 30}
  ],
  "is_task_complete": false
}
Use an empty commands list only when the task is already verified complete. Run a concrete
verification command before setting is_task_complete=true. Never invent terminal output."""


try:  # Imported only inside the pinned Terminal-Bench worker environment.
    from terminal_bench.agents.base_agent import AgentResult as _OfficialAgentResult
    from terminal_bench.agents.base_agent import BaseAgent as _OfficialBaseAgent
    from terminal_bench.agents.failure_mode import FailureMode as _OfficialFailureMode

    _TERMINAL_BENCH_IMPORTABLE = True
except ImportError:  # pragma: no cover - the independent core is tested without TB.
    _TERMINAL_BENCH_IMPORTABLE = False

    class _OfficialBaseAgent:  # type: ignore[no-redef]
        def __init__(self, **_kwargs: Any):
            pass

    _OfficialAgentResult = None  # type: ignore[assignment,misc]
    _OfficialFailureMode = None  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class ShellAction:
    keystrokes: str
    is_blocking: bool = True
    timeout_sec: float = 30.0


def initial_messages(instruction: str) -> list[dict[str, Any]]:
    """Return a stable first-turn prompt, independent of container identifiers."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Official task instruction:\n"
                f"{instruction.strip()}\n\n"
                "The environment is a fresh Terminal-Bench shell rooted at /app. "
                "Choose the first concrete action."
            ),
        },
    ]


def expected_first_request_hash(
    instruction: str,
    *,
    seed: int,
    settings: GenerationSettings,
) -> str:
    """Mirror the control-plane hash for the frozen agent turn zero."""

    payload = {
        "messages": initial_messages(instruction),
        "tools": None,
        "tool_choice": None,
        "response_format": TERMINAL_RESPONSE_FORMAT,
        "seed": int(seed),
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "think": True,
    }
    # This intentionally mirrors cotcompress.research.artifacts.stable_digest
    # byte-for-byte.  The science schema's digest normalizes integral floats,
    # which would make temperature=0.0 differ from the control-plane request.
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def verify_memory_contract() -> dict[str, Any]:
    """Mechanically prove the hook's six canonical history transformations."""

    canary = "TERMINAL_PT_CANARY_91d96f"
    source = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "instruction"},
        {
            "role": "assistant",
            "content": '{"commands": [], "is_task_complete": false}',
            "reasoning_content": canary,
        },
        {"role": "user", "content": "terminal output"},
    ]
    evidence: dict[str, Any] = {}
    for strategy in (
        "full_cot",
        "structured",
        "summary",
        "caveman",
        "answer_only",
        "discard",
    ):
        transformed = apply_message_history_v3(
            source,
            strategy=strategy,
            compressor=(
                lambda reasoning, _strategy, _context: "COMPRESSED:" + reasoning
            ),
        )
        encoded = json.dumps(transformed, sort_keys=True)
        user_preserved = [
            row.get("content") for row in transformed if row.get("role") == "user"
        ] == [
            "instruction",
            "terminal output",
        ]
        expected = strategy not in {"answer_only", "discard"}
        if strategy == "full_cot":
            reasoning_ok = canary in encoded
        elif expected:
            reasoning_ok = "COMPRESSED:" + canary in encoded and canary in encoded
        else:
            reasoning_ok = canary not in encoded
        assistant_count = sum(row.get("role") == "assistant" for row in transformed)
        if strategy == "discard":
            reasoning_ok = reasoning_ok and assistant_count == 0
        evidence[strategy] = {
            "user_preserved": user_preserved,
            "reasoning_expected": expected,
            "reasoning_ok": reasoning_ok,
        }
    passed = all(
        row["user_preserved"] and row["reasoning_ok"] for row in evidence.values()
    )
    digest = hashlib.sha256(
        json.dumps(evidence, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "passed": passed,
        "protocol": MESSAGE_HISTORY_PROTOCOL,
        "contract_version": HOOK_CONTRACT_VERSION,
        "evidence_sha256": digest,
        "strategies": evidence,
    }


class TerminalAgentCore:
    """Benchmark-independent loop used by the official import-hook wrapper."""

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        client: Optional[ResearchModelClient] = None,
        engine: Optional[CompressionEngine] = None,
    ):
        self.spec = dict(spec)
        self.settings = GenerationSettings(
            **dict(self.spec.get("generation_settings") or {})
        )
        self.strategy_spec = dict(self.spec.get("strategy") or {})
        self.strategy_id = str(self.strategy_spec.get("id") or "")
        self.expected_hash = str(self.spec.get("expected_first_turn_hash") or "")
        self.seed = int(self.spec.get("seed") or 0)
        self.client = client or ResearchModelClient(
            run_id=str(self.spec.get("run_id") or ""),
            cell_id=str(self.spec.get("cell_id") or ""),
            group_id=str(self.spec.get("group_id") or ""),
            strategy_id=self.strategy_id,
            settings=self.settings,
            base_url=str(self.spec.get("model_broker_url") or ""),
        )
        self.engine = engine or CompressionEngine(
            client=self.client,
            strategy_spec=self.strategy_spec,
            settings=self.settings,
        )
        self.turns: list[dict[str, Any]] = []
        self.repeated_action_count = 0
        self.invalid_action_count = 0
        self.reasoning_checks: list[bool] = []
        self.reasoning_leak = False
        self.first_turn_trace_hash = ""
        self.first_turn_replayed = False
        self.completed = False
        self.timed_out = False
        self.error = ""

    @property
    def expects_reasoning(self) -> bool:
        return self.strategy_id not in {"answer_only", "discard"}

    def run(self, instruction: str, session: Any) -> dict[str, Any]:
        raw_history = initial_messages(instruction)
        seen_actions: set[str] = set()
        for turn_index in range(self.settings.max_turns):
            if turn_index == 0:
                prompt_messages = [dict(row) for row in raw_history]
            else:
                prompt_messages = memory_messages(raw_history, engine=self.engine)
                has_reasoning = any(
                    row.get("role") == "assistant" and row.get("reasoning_content")
                    for row in prompt_messages
                )
                raw_has_reasoning = any(
                    row.get("role") == "assistant" and row.get("reasoning_content")
                    for row in raw_history
                )
                check = bool(has_reasoning) == self.expects_reasoning
                if self.expects_reasoning and not raw_has_reasoning:
                    check = False
                self.reasoning_checks.append(check)
                self.reasoning_leak = self.reasoning_leak or (
                    not self.expects_reasoning and bool(has_reasoning)
                )

            response = self.client.chat(
                prompt_messages,
                actor="agent",
                turn_index=turn_index,
                seed=self.seed + turn_index,
                think=True,
                freeze_first_turn=turn_index == 0,
                response_format=TERMINAL_RESPONSE_FORMAT,
            )
            if hasattr(self.client, "next_turn_index"):
                self.client.next_turn_index = turn_index + 1
            content = str(response.get("content") or "")
            reasoning = str(response.get("reasoning") or "")
            if turn_index == 0:
                self.first_turn_trace_hash = str(response.get("request_hash") or "")
                self.first_turn_replayed = bool(response.get("replayed"))
                if not self.first_turn_trace_hash:
                    raise RuntimeError(
                        "model broker did not return a first-turn request_hash"
                    )
                if (
                    self.expected_hash
                    and self.first_turn_trace_hash != self.expected_hash
                ):
                    raise RuntimeError(
                        "fidelity gate: Terminal-Bench first-turn hash differs from the prepared group"
                    )

            actions, requested_complete = parse_shell_response(content)
            raw_history.append(
                {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning,
                }
            )
            terminal_feedback: list[str] = []
            for action in actions:
                repeated = action.keystrokes in seen_actions
                seen_actions.add(action.keystrokes)
                self.repeated_action_count += int(repeated)
                try:
                    block = action.is_blocking and not (
                        action.keystrokes.strip().endswith("EOF")
                        or action.keystrokes.strip().endswith("&")
                    )
                    session.send_keys(
                        [action.keystrokes, "Enter"],
                        block=block,
                        min_timeout_sec=0.15 if not block else 0.0,
                        max_timeout_sec=action.timeout_sec,
                    )
                    feedback = str(session.get_incremental_output())
                except TimeoutError:
                    feedback = (
                        f"Command timed out after {action.timeout_sec:g}s.\n"
                        + str(session.capture_pane())
                    )
                terminal_feedback.append(_bounded_terminal_output(feedback))

            if not actions:
                terminal_feedback.append(
                    _bounded_terminal_output(str(session.capture_pane()))
                )
            observation = "\n\n".join(terminal_feedback).strip()
            if requested_complete and turn_index == 0:
                observation += (
                    "\n\nFidelity requirement: inspect or verify the result in one more model turn "
                    "before declaring completion."
                )
            raw_history.append({"role": "user", "content": observation})
            self.turns.append(
                {
                    "turn_idx": turn_index,
                    "action_type": "terminal_command"
                    if actions
                    else "terminal_observation",
                    "actions": [asdict(action) for action in actions],
                    "reasoning": reasoning,
                    "visible_content": content,
                    "terminal_output": observation,
                    "reasoning_expected": self.expects_reasoning
                    if turn_index > 0
                    else None,
                    "reasoning_reinjected": (
                        self.reasoning_checks[-1]
                        if turn_index > 0 and self.expects_reasoning
                        else False
                    ),
                    "first_turn_replayed": bool(response.get("replayed"))
                    if turn_index == 0
                    else False,
                }
            )
            if requested_complete and turn_index > 0:
                self.completed = True
                break
        else:
            self.timed_out = True

        if not self.reasoning_checks:
            raise RuntimeError(
                "fidelity gate: task ended without a second model turn, so memory reinjection was not tested"
            )
        if not all(self.reasoning_checks):
            raise RuntimeError(
                "fidelity gate: message_history_v3 reasoning presence did not match the selected arm"
            )
        if self.reasoning_leak:
            raise RuntimeError(
                "fidelity gate: reasoning leaked into answer_only/discard"
            )
        return self.trace()

    def trace(self) -> dict[str, Any]:
        calls = [asdict(call) for call in getattr(self.client, "calls", ())]
        return {
            "schema_version": 1,
            "protocol": MESSAGE_HISTORY_PROTOCOL,
            "strategy_id": self.strategy_id,
            "first_turn_trace_hash": self.first_turn_trace_hash,
            "first_turn_replayed": self.first_turn_replayed,
            "first_turn_match": bool(
                self.first_turn_trace_hash
                and (
                    not self.expected_hash
                    or self.first_turn_trace_hash == self.expected_hash
                )
            ),
            "reasoning_expected": self.expects_reasoning,
            "reasoning_observed": (
                self.expects_reasoning
                and bool(self.reasoning_checks)
                and all(self.reasoning_checks)
            ),
            "reasoning_leak": self.reasoning_leak,
            "pt_supported": bool(self.reasoning_checks)
            and all(self.reasoning_checks)
            and not self.reasoning_leak,
            "turns": self.turns,
            "calls": calls,
            "completed": self.completed,
            "timeout": self.timed_out,
            "invalid_action_count": self.invalid_action_count,
            "repeated_action_count": self.repeated_action_count,
            "compression_calls": int(getattr(self.engine, "call_count", 0)),
            "compression_input_tokens": int(getattr(self.engine, "input_tokens", 0)),
            "compression_output_tokens": int(getattr(self.engine, "output_tokens", 0)),
            "compression_latency_ms": float(getattr(self.engine, "latency_ms", 0.0)),
            "compression_fallback_count": int(
                getattr(self.engine, "fallback_count", 0)
            ),
            "error": self.error,
        }


class CoTCompressTerminalAgent(_OfficialBaseAgent):
    """Custom class loaded by Terminal-Bench's official ``AgentFactory`` hook."""

    PROTOCOL = MESSAGE_HISTORY_PROTOCOL
    HOOK_CONTRACT_VERSION = HOOK_CONTRACT_VERSION

    @staticmethod
    def name() -> str:
        return "cotcompress-pro"

    @staticmethod
    def verify_hook_contract() -> dict[str, Any]:
        return verify_memory_contract()

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        spec_path = str(
            kwargs.get("spec_path")
            or os.environ.get("COTMEM_TERMINAL_AGENT_SPEC")
            or ""
        )
        if not spec_path:
            raise RuntimeError("COTMEM_TERMINAL_AGENT_SPEC is required")
        self.spec_path = Path(spec_path)
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.trace_path = Path(str(self.spec["trace_path"]))
        self._timestamped_markers: list[tuple[float, str]] = []

    def perform_task(
        self, instruction: str, session: Any, logging_dir: Path | None = None
    ):
        del logging_dir
        if not _TERMINAL_BENCH_IMPORTABLE:
            raise RuntimeError(
                "Terminal-Bench is not installed in this worker environment"
            )
        core = TerminalAgentCore(self.spec)
        try:
            trace = core.run(instruction, session)
        except Exception as exc:
            core.error = f"{type(exc).__name__}: {exc}"
            trace = core.trace()
            self._write_trace(trace)
            raise
        self._write_trace(trace)
        agent_calls = [call for call in core.client.calls if call.actor == "agent"]
        assert _OfficialAgentResult is not None
        assert _OfficialFailureMode is not None
        return _OfficialAgentResult(
            total_input_tokens=sum(call.prompt_tokens for call in agent_calls),
            total_output_tokens=sum(call.completion_tokens for call in agent_calls),
            failure_mode=_OfficialFailureMode.NONE,
            timestamped_markers=self._timestamped_markers,
        )

    def _write_trace(self, trace: Mapping[str, Any]) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.trace_path.with_suffix(self.trace_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(dict(trace), indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.trace_path)


def parse_shell_response(content: str) -> tuple[list[ShellAction], bool]:
    raw = str(content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Terminal agent response is not a JSON object")
    try:
        payload = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Terminal agent returned invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Terminal agent JSON must be an object")
    raw_commands = payload.get("commands") or []
    if not isinstance(raw_commands, Sequence) or isinstance(raw_commands, (str, bytes)):
        raise ValueError("Terminal agent commands must be a list")
    actions: list[ShellAction] = []
    for row in raw_commands:
        if isinstance(row, str):
            row = {"keystrokes": row}
        if not isinstance(row, Mapping):
            raise ValueError("Each Terminal command must be an object")
        keystrokes = str(row.get("keystrokes") or row.get("command") or "").strip()
        if not keystrokes:
            raise ValueError("Terminal command cannot be empty")
        timeout = float(row.get("timeout_sec") or 30.0)
        timeout = min(180.0, max(1.0, timeout))
        actions.append(
            ShellAction(
                keystrokes=keystrokes,
                is_blocking=bool(row.get("is_blocking", True)),
                timeout_sec=timeout,
            )
        )
    return actions, bool(payload.get("is_task_complete", False))


def _bounded_terminal_output(value: str, *, max_chars: int = 20_000) -> str:
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    return "[earlier terminal output truncated]\n" + text[-max_chars:]
