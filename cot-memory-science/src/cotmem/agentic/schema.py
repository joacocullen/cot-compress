"""Serializable records for the agentic PT harness.

The Preserve Thinking experiment needs a common row shape across benchmarks
whose official harnesses look very different. These dataclasses intentionally
store only comparable fields plus benchmark-specific metadata/artifacts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


AGENTIC_PROTOCOL_VERSION = 1
VISIBLE_HISTORY = "visible_history"
PRESERVE_THINKING = "preserve_thinking"
AGENTIC_CONDITIONS = (VISIBLE_HISTORY, PRESERVE_THINKING)


@dataclass
class AgenticTurnLog:
    turn_idx: int
    action_type: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_reasoning_tokens: int = 0
    raw_cot_tokens: int = 0
    invalid_action: bool = False
    repeated_action: bool = False
    terminal_reason: str = "not_terminal"
    prompt_contains_preserved_reasoning: bool = False
    prompt_reasoning_expected_messages: int = 0
    prompt_reasoning_leak_messages: int = 0
    content: str = ""
    tool_name: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgenticRunRecord:
    benchmark: str
    task_id: str
    condition: str
    seed: int
    model_id: str
    backend: str
    success: Optional[bool]
    score: float
    official_score: Optional[float] = None
    steps: int = 0
    turn_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_reasoning_tokens: int = 0
    pt_effective_rate: Optional[float] = None
    invalid_action_count: int = 0
    repeated_action_count: int = 0
    timeout: bool = False
    loop_detected: bool = False
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    trace_hash: Optional[str] = None
    first_turn_trace_hash: Optional[str] = None
    domain: Optional[str] = None
    scenario: Optional[str] = None
    user_sim_model: str = ""
    artifacts: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    logs: list[AgenticTurnLog] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens or 0) + int(self.completion_tokens or 0)

    def paired_key(self) -> tuple[str, str, int]:
        return (self.benchmark, self.task_id, int(self.seed))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["protocol_version"] = AGENTIC_PROTOCOL_VERSION
        data["experiment_kind"] = "agentic_preserve_thinking"
        data["total_tokens"] = self.total_tokens
        data["logs"] = [log.to_dict() for log in self.logs]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgenticRunRecord":
        logs = [
            AgenticTurnLog(**log)
            for log in data.get("logs", [])
            if isinstance(log, dict)
        ]
        known = {
            field.name
            for field in cls.__dataclass_fields__.values()  # type: ignore[attr-defined]
        }
        kwargs = {k: v for k, v in data.items() if k in known and k != "logs"}
        kwargs["logs"] = logs
        return cls(**kwargs)


def blocked_record(
    *,
    benchmark: str,
    task_id: str,
    condition: str,
    seed: int,
    model_id: str,
    backend: str,
    error_type: str,
    error_message: str,
    domain: Optional[str] = None,
    scenario: Optional[str] = None,
    meta: Optional[dict[str, Any]] = None,
) -> AgenticRunRecord:
    return AgenticRunRecord(
        benchmark=benchmark,
        task_id=task_id,
        condition=condition,
        seed=int(seed),
        model_id=model_id,
        backend=backend,
        success=None,
        score=0.0,
        official_score=None,
        steps=0,
        turn_count=0,
        timeout=False,
        error_type=error_type,
        error_message=error_message,
        domain=domain,
        scenario=scenario,
        meta=meta or {},
    )


def stable_json_hash_payload(record: AgenticRunRecord) -> str:
    """Small helper used by tests/debug reports."""
    return json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=True)
