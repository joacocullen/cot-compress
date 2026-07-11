"""Benchmark adapter contract, honest capability probes and deterministic fakes."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from .catalog import BENCHMARKS, TERMINAL_BENCHMARK
from .schema import CellResult, ExperimentCell, FidelityCheck, ModelCallStat


class AdapterBlocked(RuntimeError):
    """The benchmark exists but cannot satisfy the scientific contract."""


@dataclass(frozen=True)
class AdapterCapabilities:
    benchmark: str
    installed: bool
    synthetic: bool
    supports_message_history_v3: bool
    supports_native_reasoning: bool
    supports_frozen_first_turn: bool
    official_grader: bool
    pt_supported: bool
    hook: str = ""
    blocker: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def pro_ready(self) -> bool:
        return bool(
            self.installed
            and self.supports_message_history_v3
            and self.supports_native_reasoning
            and self.supports_frozen_first_turn
            and self.official_grader
            and self.pt_supported
            and not self.blocker
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pro_ready"] = self.pro_ready
        return data


@dataclass(frozen=True)
class PreparedGroup:
    group_id: str
    benchmark: str
    task_id: str
    seed: int
    first_turn_trace_hash: str
    payload: Mapping[str, Any] = field(default_factory=dict)


class BenchmarkAdapter(Protocol):
    capabilities: AdapterCapabilities

    def list_tasks(self) -> Sequence[str]: ...

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup: ...

    def run_cell(
        self,
        cell: ExperimentCell,
        prepared: PreparedGroup,
        *,
        emit: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    ) -> CellResult: ...


LEGACY_HOOKS = {
    "mtr_bench": "cotmem.preserve_thinking:run_preserve_mtr",
    "tool_sandbox_official": "cotmem.agentic.adapters.tool_sandbox_official:run_tool_sandbox_official_agentic",
    "tau2_bench": "cotmem.agentic.adapters.tau2_bench:run_tau2_agentic",
    "terminal_bench": "cotmem.agentic.adapters.terminal_bench:run_terminal_bench_agentic",
}


def probe_adapters() -> dict[str, Any]:
    """Expose existing hooks without pretending that legacy means Pro-ready."""

    probes: dict[str, Any] = {}
    for benchmark, hook in LEGACY_HOOKS.items():
        if benchmark in {"mtr_bench", "tool_sandbox_official"}:
            builtin = {
                "mtr_bench": "cotmem.pro.brokers.mtr:make_adapter",
                "tool_sandbox_official": "cotmem.pro.brokers.toolsandbox:make_adapter",
            }[benchmark]
            probes[benchmark] = AdapterCapabilities(
                benchmark=benchmark,
                installed=True,
                synthetic=False,
                supports_message_history_v3=True,
                supports_native_reasoning=True,
                supports_frozen_first_turn=True,
                official_grader=True,
                pt_supported=True,
                hook=builtin,
                details={
                    "builtin": True,
                    "official_dataset_required_for_scientific_evidence": True,
                    "fixture_fallback_is_diagnostic": True,
                },
            ).to_dict()
            continue
        if benchmark == "tau2_bench":
            from .brokers.tau2 import runtime_capability

            probes[benchmark] = runtime_capability().to_dict()
            continue
        if benchmark == TERMINAL_BENCHMARK:
            from .brokers.terminal import runtime_capability

            probes[benchmark] = runtime_capability().to_dict()
            continue
        module_name, symbol = hook.split(":", 1)
        found = importlib.util.find_spec(module_name) is not None
        blocker = (
            "Legacy hook exists but only implements the binary preserve-thinking contract; "
            "wrap it with a verified Pro adapter before scientific use."
            if found
            else f"Module {module_name} is not importable."
        )
        if benchmark == TERMINAL_BENCHMARK and found:
            blocker = (
                "Legacy Terminal-Bench CLI adapter writes pt_supported=false. A custom official-agent "
                "hook must control native message_history_v3 before real cells can run."
            )
        probes[benchmark] = AdapterCapabilities(
            benchmark=benchmark,
            installed=found,
            synthetic=False,
            supports_message_history_v3=False,
            supports_native_reasoning=False,
            supports_frozen_first_turn=benchmark != TERMINAL_BENCHMARK,
            official_grader=found,
            pt_supported=False,
            hook=hook,
            blocker=blocker,
            details={"legacy_symbol": symbol},
        ).to_dict()
    return probes


def load_adapter(
    benchmark: str,
    *,
    mode: str,
    hook: str = "",
    task_ids: Sequence[str] = (),
    context: Optional[Mapping[str, Any]] = None,
) -> BenchmarkAdapter:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if mode == "fake":
        return SyntheticAdapter(benchmark, task_ids=task_ids)
    if mode != "real":
        raise ValueError("Adapter mode must be 'fake' or 'real'")
    if not hook and benchmark in {
        "mtr_bench",
        "tool_sandbox_official",
        "tau2_bench",
        TERMINAL_BENCHMARK,
    }:
        hook = {
            "mtr_bench": "cotmem.pro.brokers.mtr:make_adapter",
            "tool_sandbox_official": "cotmem.pro.brokers.toolsandbox:make_adapter",
            "tau2_bench": "cotmem.pro.real_adapters:make_tau2_adapter",
            TERMINAL_BENCHMARK: "cotmem.pro.brokers.terminal:make_adapter",
        }[benchmark]
    if not hook:
        probe = probe_adapters()[benchmark]
        raise AdapterBlocked(str(probe["blocker"]))
    factory = _load_symbol(hook)
    try:
        adapter = factory(
            benchmark=benchmark,
            task_ids=tuple(task_ids),
            context=dict(context or {}),
        )
    except TypeError as exc:
        if "context" not in str(exc):
            raise
        adapter = factory(benchmark=benchmark, task_ids=tuple(task_ids))
    _validate_real_adapter(adapter, benchmark=benchmark, hook=hook)
    return adapter


def _validate_real_adapter(adapter: Any, *, benchmark: str, hook: str) -> None:
    capabilities = getattr(adapter, "capabilities", None)
    if not isinstance(capabilities, AdapterCapabilities):
        raise AdapterBlocked(f"{hook} did not expose AdapterCapabilities")
    if capabilities.benchmark != benchmark:
        raise AdapterBlocked(f"{hook} returned an adapter for {capabilities.benchmark}")
    if capabilities.synthetic:
        raise AdapterBlocked("Synthetic adapters cannot be used in real mode")
    if not capabilities.pro_ready:
        raise AdapterBlocked(capabilities.blocker or "Adapter does not satisfy the Pro contract")
    if benchmark == TERMINAL_BENCHMARK and not capabilities.pt_supported:
        raise AdapterBlocked("Terminal-Bench custom agent did not verify pt_supported=true")
    if benchmark == TERMINAL_BENCHMARK and capabilities.details.get("custom_agent_hook_verified") is not True:
        raise AdapterBlocked("Terminal-Bench custom agent hook was not explicitly verified")
    for name in ("list_tasks", "prepare_group", "run_cell"):
        if not callable(getattr(adapter, name, None)):
            raise AdapterBlocked(f"{hook} is missing {name}()")


def _load_symbol(path: str) -> Any:
    if ":" not in path:
        raise ValueError("Adapter hook must use module:factory syntax")
    module_name, symbol = path.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, symbol, None)
    if not callable(factory):
        raise ValueError(f"Adapter factory {path} is not callable")
    return factory


class SyntheticAdapter:
    """Deterministic, realistic-enough fake for UI/E2E and failure-path tests."""

    def __init__(self, benchmark: str, *, task_ids: Sequence[str]):
        self.benchmark = benchmark
        self._task_ids = tuple(task_ids)
        self.capabilities = AdapterCapabilities(
            benchmark=benchmark,
            installed=True,
            synthetic=True,
            supports_message_history_v3=True,
            supports_native_reasoning=True,
            supports_frozen_first_turn=True,
            official_grader=True,
            pt_supported=True,
            hook="cotmem.pro.adapters:SyntheticAdapter",
            details={"warning": "Synthetic outputs are never scientific evidence."},
        )

    def list_tasks(self) -> Sequence[str]:
        return self._task_ids

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup:
        digest = hashlib.sha256(
            f"{cell.benchmark}|{cell.task_id}|{cell.seed}|frozen-first-turn".encode("utf-8")
        ).hexdigest()
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=digest,
            payload={"synthetic": True, "initial_state_digest": digest},
        )

    def run_cell(
        self,
        cell: ExperimentCell,
        prepared: PreparedGroup,
        *,
        emit: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    ) -> CellResult:
        if prepared.group_id != cell.group_id:
            raise ValueError("Prepared group does not match cell")
        base = _unit_float(f"{cell.benchmark}|{cell.task_id}|{cell.seed}|score")
        strategy_effect = {
            "full_cot": 0.07,
            "structured": 0.055,
            "summary": 0.035,
            "caveman": -0.01,
            "answer_only": 0.0,
            "discard": -0.08,
        }.get(cell.strategy, 0.02)
        score = min(1.0, max(0.0, 0.46 + base * 0.48 + strategy_effect))
        reasoning_expected = cell.strategy not in {"answer_only", "discard"}
        token_multiplier = {
            "full_cot": 1.45,
            "structured": 1.12,
            "summary": 1.08,
            "caveman": 1.04,
            "answer_only": 1.0,
            "discard": 0.82,
        }.get(cell.strategy, 1.1)
        base_prompt = 520 + int(480 * _unit_float(f"{cell.task_id}|prompt"))
        prompt_tokens = int(base_prompt * token_multiplier)
        completion_tokens = 80 + int(180 * _unit_float(f"{cell.task_id}|completion"))
        prompt_n = max(1, int(prompt_tokens * (0.55 if cell.strategy == "discard" else 0.32)))
        cache_n = max(0, prompt_tokens - prompt_n)
        wall_time = 800.0 + prompt_n * 1.8 + completion_tokens * 5.5
        calls = [
            ModelCallStat(
                actor="agent",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_n=cache_n,
                prompt_n=prompt_n,
                ttft_ms=55.0 + prompt_n * 1.8,
                prefill_ms=prompt_n * 1.8,
                decode_ms=completion_tokens * 5.5,
                total_ms=wall_time,
                decode_tokens_per_second=1000.0 / 5.5,
                context_tokens=prompt_tokens + completion_tokens,
                call_id=f"{cell.cell_id}:agent:0",
            )
        ]
        if cell.benchmark == "tau2_bench":
            calls.append(
                ModelCallStat(
                    actor="user_sim",
                    prompt_tokens=260,
                    completion_tokens=48,
                    cache_n=120,
                    prompt_n=140,
                    total_ms=430.0,
                    call_id=f"{cell.cell_id}:user-sim:0",
                )
            )
            wall_time += 430.0
        is_compressed = cell.strategy in {"structured", "summary", "caveman"} or cell.strategy.startswith("custom:")
        compression_input = 180 if is_compressed else 0
        compression_output = int(compression_input * 0.38) if is_compressed else 0
        compression_latency = 240.0 if is_compressed else 0.0
        if is_compressed:
            calls.append(
                ModelCallStat(
                    actor="compressor",
                    prompt_tokens=compression_input,
                    completion_tokens=compression_output,
                    cache_n=0,
                    prompt_n=compression_input,
                    total_ms=compression_latency,
                    call_id=f"{cell.cell_id}:compressor:0",
                )
            )
            wall_time += compression_latency
        if emit:
            emit(
                "turn_completed",
                {
                    "turn_idx": 0,
                    "score_provisional": score,
                    "synthetic": True,
                },
            )
        success_threshold = 0.8
        result = CellResult(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            strategy=cell.strategy,
            seed=cell.seed,
            status="ok",
            fidelity=FidelityCheck(
                template_verified=True,
                first_turn_match=True,
                reasoning_leak=False,
                expected_reasoning=reasoning_expected,
                observed_reasoning=reasoning_expected,
                first_turn_trace_hash=prepared.first_turn_trace_hash,
            ),
            success=score >= success_threshold,
            score=score,
            official_score=score,
            calls=tuple(calls),
            turns=(
                {
                    "turn_idx": 0,
                    "action_type": "synthetic_tool" if cell.benchmark != "mtr_bench" else "synthetic_query",
                    "terminal_reason": "not_terminal",
                    "synthetic": True,
                },
                {
                    "turn_idx": 1,
                    "action_type": "synthetic_final",
                    "terminal_reason": "success" if score >= success_threshold else "unresolved",
                    "synthetic": True,
                },
            ),
            turn_count=2 + int(_unit_float(f"{cell.cell_id}|turns") * 5),
            step_count=2,
            compression_calls=1 if is_compressed else 0,
            compression_input_tokens=compression_input,
            compression_output_tokens=compression_output,
            compression_latency_ms=compression_latency,
            peak_context_tokens=prompt_tokens + completion_tokens,
            wall_time_ms=wall_time,
            artifacts={},
            metadata={
                "synthetic": True,
                "not_scientific_evidence": True,
                "fake_adapter_version": 1,
            },
        )
        result.validate()
        return result


def blocked_result(cell: ExperimentCell, *, error_type: str, message: str) -> CellResult:
    return CellResult(
        run_id=cell.run_id,
        cell_id=cell.cell_id,
        group_id=cell.group_id,
        benchmark=cell.benchmark,
        task_id=cell.task_id,
        strategy=cell.strategy,
        seed=cell.seed,
        status="blocked",
        fidelity=FidelityCheck(
            template_verified=False,
            first_turn_match=None,
            reasoning_leak=False,
            expected_reasoning=cell.strategy not in {"answer_only", "discard"},
            observed_reasoning=False,
            blocker=message,
        ),
        score=None,
        official_score=None,
        error_type=error_type,
        error_message=message,
    )


def _unit_float(material: str) -> float:
    value = int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:13], 16)
    return value / float(0xFFFFFFFFFFFFF)
