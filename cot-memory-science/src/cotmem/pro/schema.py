"""Versioned, JSON-serializable scientific records for CoT-Compress Pro."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional


PROTOCOL_VERSION = 2
MESSAGE_HISTORY_PROTOCOL = "message_history_v3"
BASELINE_STRATEGY = "answer_only"
CANONICAL_STRATEGIES = (
    "full_cot",
    "structured",
    "summary",
    "caveman",
    "answer_only",
    "discard",
)
CELL_STATUSES = ("ok", "error", "truncated", "blocked", "cancelled")
WORKER_EVENT_TYPES = (
    "worker_ready",
    "run_state",
    "cell_started",
    "turn_completed",
    "model_call_completed",
    "cell_completed",
    "metric_snapshot",
    "warning",
    "log",
    "artifact_ready",
    "heartbeat",
    "cell_result",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def stable_json(value: Any) -> str:
    return json.dumps(
        _canonical_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def stable_digest(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _canonical_json_value(value: Any) -> Any:
    """Normalize JSON-equivalent numeric spellings for stable digests."""

    if isinstance(value, dict):
        return {str(key): _canonical_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


@dataclass(frozen=True)
class CustomStrategySnapshot:
    """Immutable custom strategy captured when an experiment is launched."""

    strategy_id: str
    name: str
    code: str
    code_sha256: str
    source: str = "custom"
    preset_id: str = ""
    timeout_seconds: int = 180
    parameters: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_code(
        cls,
        *,
        strategy_id: str,
        name: str,
        code: str,
        source: str = "custom",
        preset_id: str = "",
        timeout_seconds: int = 180,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> "CustomStrategySnapshot":
        if not strategy_id or strategy_id in CANONICAL_STRATEGIES:
            raise ValueError("Custom strategy id must be non-empty and non-canonical")
        if not code.strip():
            raise ValueError("Custom strategy code cannot be empty")
        timeout = int(timeout_seconds)
        if timeout < 1 or timeout > 600:
            raise ValueError("Custom timeout must be between 1 and 600 seconds")
        return cls(
            strategy_id=strategy_id,
            name=name.strip() or strategy_id,
            code=code,
            code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
            source=source,
            preset_id=preset_id,
            timeout_seconds=timeout,
            parameters=dict(parameters or {}),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CustomStrategySnapshot":
        return cls(
            strategy_id=str(data["strategy_id"]),
            name=str(data.get("name") or data["strategy_id"]),
            code=str(data.get("code") or ""),
            code_sha256=str(data.get("code_sha256") or ""),
            source=str(data.get("source") or "custom"),
            preset_id=str(data.get("preset_id") or ""),
            timeout_seconds=int(data.get("timeout_seconds") or 180),
            parameters=dict(data.get("parameters") or {}),
        )


@dataclass(frozen=True)
class ExperimentManifest:
    """Frozen provenance and matrix definition for one scientific run."""

    run_id: str
    experiment_name: str
    created_at: str
    model: Mapping[str, Any]
    runtime: Mapping[str, Any]
    benchmarks: tuple[str, ...]
    task_ids: Mapping[str, tuple[str, ...]]
    strategies: tuple[str, ...]
    seeds: tuple[int, ...]
    git_commit: str = ""
    upstream_commits: Mapping[str, str] = field(default_factory=dict)
    custom_strategies: tuple[CustomStrategySnapshot, ...] = ()
    budgets: Mapping[str, Any] = field(default_factory=dict)
    baseline_strategy: str = BASELINE_STRATEGY
    hypothesis: str = ""
    protocol_version: int = PROTOCOL_VERSION
    message_history_protocol: str = MESSAGE_HISTORY_PROTOCOL
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ValueError(f"Expected protocol_version={PROTOCOL_VERSION}")
        if self.message_history_protocol != MESSAGE_HISTORY_PROTOCOL:
            raise ValueError(f"Expected {MESSAGE_HISTORY_PROTOCOL}")
        if not self.run_id or not self.experiment_name:
            raise ValueError("run_id and experiment_name are required")
        if not self.benchmarks or not self.strategies or not self.seeds:
            raise ValueError("At least one benchmark, strategy and seed are required")
        if len(set(self.benchmarks)) != len(self.benchmarks):
            raise ValueError("Duplicate benchmarks are not allowed")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("Duplicate strategies are not allowed")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Duplicate seeds are not allowed")
        custom_ids = {item.strategy_id for item in self.custom_strategies}
        for strategy in self.strategies:
            if strategy not in CANONICAL_STRATEGIES and strategy not in custom_ids:
                raise ValueError(f"Unknown or unsnapshotted strategy: {strategy}")
        if self.baseline_strategy not in self.strategies:
            raise ValueError("The baseline strategy must be selected")
        for benchmark in self.benchmarks:
            if not tuple(self.task_ids.get(benchmark, ())):
                raise ValueError(f"No task ids selected for {benchmark}")
        for custom in self.custom_strategies:
            actual = hashlib.sha256(custom.code.encode("utf-8")).hexdigest()
            if actual != custom.code_sha256:
                raise ValueError(f"Custom code digest mismatch for {custom.strategy_id}")

    @property
    def digest(self) -> str:
        return stable_digest(self.to_dict(include_digest=False))

    def to_dict(self, *, include_digest: bool = True) -> dict[str, Any]:
        data = asdict(self)
        data["benchmarks"] = list(self.benchmarks)
        data["strategies"] = list(self.strategies)
        data["seeds"] = list(self.seeds)
        data["task_ids"] = {key: list(value) for key, value in self.task_ids.items()}
        data["custom_strategies"] = [asdict(item) for item in self.custom_strategies]
        if include_digest:
            data["manifest_sha256"] = stable_digest(data)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentManifest":
        manifest = cls(
            run_id=str(data["run_id"]),
            experiment_name=str(data["experiment_name"]),
            created_at=str(data.get("created_at") or utc_now()),
            model=dict(data.get("model") or {}),
            runtime=dict(data.get("runtime") or {}),
            benchmarks=tuple(str(x) for x in data.get("benchmarks") or ()),
            task_ids={
                str(key): tuple(str(x) for x in value)
                for key, value in dict(data.get("task_ids") or {}).items()
            },
            strategies=tuple(str(x) for x in data.get("strategies") or ()),
            seeds=tuple(int(x) for x in data.get("seeds") or ()),
            git_commit=str(data.get("git_commit") or ""),
            upstream_commits=dict(data.get("upstream_commits") or {}),
            custom_strategies=tuple(
                CustomStrategySnapshot.from_dict(x)
                for x in data.get("custom_strategies") or ()
            ),
            budgets=dict(data.get("budgets") or {}),
            baseline_strategy=str(data.get("baseline_strategy") or BASELINE_STRATEGY),
            hypothesis=str(data.get("hypothesis") or ""),
            protocol_version=int(data.get("protocol_version") or PROTOCOL_VERSION),
            message_history_protocol=str(
                data.get("message_history_protocol") or MESSAGE_HISTORY_PROTOCOL
            ),
            metadata=dict(data.get("metadata") or {}),
        )
        manifest.validate()
        expected = data.get("manifest_sha256")
        if expected and expected != manifest.digest:
            raise ValueError("Manifest digest does not match its contents")
        return manifest


@dataclass(frozen=True)
class ExperimentCell:
    run_id: str
    cell_id: str
    group_id: str
    benchmark: str
    task_id: str
    strategy: str
    seed: int
    ordinal: int
    arm_order: int
    protocol_version: int = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentCell":
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})


@dataclass(frozen=True)
class ModelCallStat:
    actor: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_n: int = 0
    prompt_n: int = 0
    ttft_ms: Optional[float] = None
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    total_ms: Optional[float] = None
    decode_tokens_per_second: Optional[float] = None
    context_tokens: Optional[int] = None
    call_id: str = ""
    timestamp: str = ""

    @property
    def cache_denominator(self) -> int:
        return max(0, int(self.cache_n)) + max(0, int(self.prompt_n))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelCallStat":
        known = cls.__dataclass_fields__
        values = {key: data[key] for key in known if key in data}
        for key in (
            "ttft_ms",
            "prefill_ms",
            "decode_ms",
            "total_ms",
            "decode_tokens_per_second",
        ):
            if key in values:
                values[key] = _finite_or_none(values[key])
        return cls(**values)


@dataclass(frozen=True)
class FidelityCheck:
    template_verified: bool
    first_turn_match: Optional[bool]
    reasoning_leak: bool
    expected_reasoning: bool
    observed_reasoning: bool
    first_turn_trace_hash: str = ""
    blocker: str = ""

    @property
    def passed(self) -> bool:
        return bool(
            self.template_verified
            and self.first_turn_match is not False
            and not self.reasoning_leak
            and self.expected_reasoning == self.observed_reasoning
            and bool(self.first_turn_trace_hash)
            and not self.blocker
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FidelityCheck":
        return cls(
            template_verified=bool(data.get("template_verified", False)),
            first_turn_match=data.get("first_turn_match"),
            reasoning_leak=bool(data.get("reasoning_leak", False)),
            expected_reasoning=bool(data.get("expected_reasoning", False)),
            observed_reasoning=bool(data.get("observed_reasoning", False)),
            first_turn_trace_hash=str(data.get("first_turn_trace_hash") or ""),
            blocker=str(data.get("blocker") or ""),
        )


@dataclass(frozen=True)
class CellResult:
    run_id: str
    cell_id: str
    group_id: str
    benchmark: str
    task_id: str
    strategy: str
    seed: int
    status: str
    fidelity: FidelityCheck
    success: Optional[bool] = None
    score: Optional[float] = None
    official_score: Optional[float] = None
    calls: tuple[ModelCallStat, ...] = ()
    turns: tuple[Mapping[str, Any], ...] = ()
    turn_count: int = 0
    step_count: int = 0
    invalid_action_count: int = 0
    repeated_action_count: int = 0
    loop_detected: bool = False
    timeout: bool = False
    compression_calls: int = 0
    compression_input_tokens: int = 0
    compression_output_tokens: int = 0
    compression_latency_ms: float = 0.0
    compression_fallback_count: int = 0
    peak_context_tokens: int = 0
    wall_time_ms: float = 0.0
    error_type: str = ""
    error_message: str = ""
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    protocol_version: int = PROTOCOL_VERSION

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ValueError(f"Expected protocol_version={PROTOCOL_VERSION}")
        if self.status not in CELL_STATUSES:
            raise ValueError(f"Unknown cell status: {self.status}")
        if self.status == "ok" and self.error_type:
            raise ValueError("An ok cell cannot have error_type")
        if self.status != "ok" and self.score is not None:
            raise ValueError("Non-ok cells must not encode errors as a numeric score")

    @property
    def analysis_valid(self) -> bool:
        return self.status == "ok" and self.fidelity.passed

    @property
    def prompt_tokens(self) -> int:
        return sum(max(0, int(call.prompt_tokens)) for call in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(max(0, int(call.completion_tokens)) for call in self.calls)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_n(self) -> int:
        return sum(max(0, int(call.cache_n)) for call in self.calls)

    @property
    def prompt_n(self) -> int:
        return sum(max(0, int(call.prompt_n)) for call in self.calls)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = self.protocol_version
        data["turns"] = [
            {
                **dict(turn),
                "turn_index": dict(turn).get("turn_index", dict(turn).get("turn_idx")),
            }
            for turn in self.turns
        ]
        data["analysis_valid"] = self.analysis_valid
        data["strategy_id"] = self.strategy
        data["fidelity_pass"] = self.fidelity.passed
        data["scientific_evidence"] = self.metadata.get("scientific_evidence", True)
        data["fixture_mode"] = bool(self.metadata.get("fixture_mode", False))
        data["compression_fallback"] = self.compression_fallback_count > 0
        data["meta"] = dict(self.metadata)
        data["first_turn_trace_hash"] = self.fidelity.first_turn_trace_hash or None
        data["prompt_tokens"] = self.prompt_tokens
        data["completion_tokens"] = self.completion_tokens
        data["total_tokens"] = self.total_tokens
        data["cache_n"] = self.cache_n
        data["prompt_n"] = self.prompt_n
        data["latency_ms"] = self.wall_time_ms
        data["cell_sha256"] = stable_digest(data)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CellResult":
        known = cls.__dataclass_fields__
        values = {key: data[key] for key in known if key in data}
        values["fidelity"] = FidelityCheck.from_dict(data.get("fidelity") or {})
        values["calls"] = tuple(
            ModelCallStat.from_dict(item) for item in data.get("calls") or ()
        )
        values["turns"] = tuple(dict(item) for item in data.get("turns") or ())
        result = cls(**values)
        result.validate()
        expected = data.get("cell_sha256")
        if expected and expected != result.to_dict()["cell_sha256"]:
            raise ValueError(f"Cell digest mismatch for {result.cell_id}")
        return result


@dataclass(frozen=True)
class WorkerEvent:
    sequence: int
    event_type: str
    run_id: str
    timestamp: str
    cell_id: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)
    protocol_version: int = PROTOCOL_VERSION

    def validate(self) -> None:
        if self.event_type not in WORKER_EVENT_TYPES:
            raise ValueError(f"Unknown worker event type: {self.event_type}")
        if self.sequence < 1:
            raise ValueError("Worker event sequence must be positive")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def to_wire_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "type": self.event_type,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "cell_id": self.cell_id or None,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkerEvent":
        event = cls(
            sequence=int(data["sequence"]),
            event_type=str(data["event_type"]),
            run_id=str(data["run_id"]),
            timestamp=str(data.get("timestamp") or utc_now()),
            cell_id=str(data.get("cell_id") or ""),
            payload=dict(data.get("payload") or {}),
            protocol_version=int(data.get("protocol_version") or PROTOCOL_VERSION),
        )
        event.validate()
        return event
