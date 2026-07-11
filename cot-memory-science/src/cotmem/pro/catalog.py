"""Versioned benchmark/strategy catalog and deterministic cell expansion."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from .schema import CANONICAL_STRATEGIES, ExperimentCell, ExperimentManifest, stable_digest


MTR_BENCHMARK = "mtr_bench"
TOOL_SANDBOX_BENCHMARK = "tool_sandbox_official"
TAU2_BENCHMARK = "tau2_bench"
TERMINAL_BENCHMARK = "terminal_bench"
BENCHMARKS = (
    MTR_BENCHMARK,
    TOOL_SANDBOX_BENCHMARK,
    TAU2_BENCHMARK,
    TERMINAL_BENCHMARK,
)

VALIDATED_MODEL_PROFILE: Mapping[str, Any] = {
    "model_id": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q3_K_XL",
    "repository": "unsloth/Qwen3.6-35B-A3B-GGUF",
    "revision": "d671c14ca65dc18b36542f62fe3cac78d9e942ed",
    "quantization": "UD-Q3_K_XL",
    "size_bytes": 16845511648,
    "gguf_sha256": "a832b9689925f1bd335bbe985cdfb06c36bf2cf268f4f8f6eceafa3ceb515617",
    "backend": "llama.cpp",
    "context_size": 65536,
}

TOOL_SANDBOX_VALIDATED = (
    "add_contact_with_name_and_phone_number",
    "add_reminder_content_and_date_and_time",
    "add_reminder_content_and_date_and_time_multiple_user_turn",
    "add_reminder_content_and_weekday_delta_and_time",
    "cellular_off",
    "find_days_till_holiday",
    "find_days_till_holiday_insufficient_information",
    "find_days_till_holiday_wifi_off",
    "get_cellular",
    "get_wifi",
    "modify_contact_with_message_recency",
    "modify_reminder_with_recency_latest",
    "search_message_with_recency_latest",
    "search_reminder_with_recency_upcoming_insufficient_information",
    "send_message_with_contact_content_cellular_off_multiple_user_turn",
)
TAU2_VALIDATED = ("7", "8", "12", "17", "22", "29", "30", "32", "33", "37", "39", "42")


@dataclass(frozen=True)
class TaskPreset:
    preset_id: str
    label: str
    task_ids: tuple[str, ...] = ()
    selector: Mapping[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    label: str
    upstream_commit: str
    python: str
    requires_docker: bool
    official_metric: str
    presets: tuple[TaskPreset, ...]
    real_adapter_status: str
    pro_adapter_hook: str = ""
    blocker: str = ""


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    label: str
    memory_semantics: str
    requires_compressor: bool = False
    selected_by_default: bool = True


BENCHMARK_CATALOG: Mapping[str, BenchmarkSpec] = {
    MTR_BENCHMARK: BenchmarkSpec(
        benchmark_id=MTR_BENCHMARK,
        label="MTR-Bench",
        upstream_commit="e9c06087b7fede99e9847eb11b1d78847ad500b0",
        python=">=3.10",
        requires_docker=False,
        official_metric="task correctness",
        presets=(
            TaskPreset("smoke", "Smoke", ("fixture-bitquery-1",)),
            TaskPreset(
                "validated",
                "Corte validado",
                selector={"category": "information_query", "limit": 10, "sample_seed": 0},
                note="IDs are materialized from the pinned checkout before launch.",
            ),
            TaskPreset("full", "Completo", selector={"all": True}),
        ),
        real_adapter_status="builtin_broker_available",
        pro_adapter_hook="cotmem.pro.brokers.mtr:make_adapter",
    ),
    TOOL_SANDBOX_BENCHMARK: BenchmarkSpec(
        benchmark_id=TOOL_SANDBOX_BENCHMARK,
        label="Apple ToolSandbox",
        upstream_commit="165848b9a78cead7ca7fe7c89c688b58e6501219",
        python=">=3.10",
        requires_docker=False,
        official_metric="similarity",
        presets=(
            TaskPreset("smoke", "Smoke", ("cellular_off",)),
            TaskPreset("validated", "Corte validado", TOOL_SANDBOX_VALIDATED),
            TaskPreset("full", "Completo", selector={"all": True}),
        ),
        real_adapter_status="builtin_broker_available",
        pro_adapter_hook="cotmem.pro.brokers.toolsandbox:make_adapter",
    ),
    TAU2_BENCHMARK: BenchmarkSpec(
        benchmark_id=TAU2_BENCHMARK,
        label="tau2-bench",
        upstream_commit="d8e915f7f46b56af9b14d5d0544ccc9fd5d71009",
        python=">=3.12,<3.14",
        requires_docker=False,
        official_metric="reward",
        presets=(
            TaskPreset("smoke", "Smoke", ("7",)),
            TaskPreset("validated", "Corte validado", TAU2_VALIDATED),
            TaskPreset("full", "Completo", selector={"all": True}),
        ),
        real_adapter_status="builtin_broker_available",
        pro_adapter_hook="cotmem.pro.real_adapters:make_tau2_adapter",
    ),
    TERMINAL_BENCHMARK: BenchmarkSpec(
        benchmark_id=TERMINAL_BENCHMARK,
        label="Terminal-Bench (official pinned)",
        upstream_commit="1a6ffa9674b571da0ed040c470cb40c4d85f9b9b",
        python=">=3.12,<3.14",
        requires_docker=True,
        official_metric="is_resolved",
        presets=(
            TaskPreset("smoke", "Smoke", ("hello-world",)),
            TaskPreset("validated", "Corte validado", ("hello-world",)),
            TaskPreset("full", "Completo", selector={"all": True}),
        ),
        real_adapter_status="builtin_broker_runtime_gated",
        pro_adapter_hook="cotmem.pro.brokers.terminal:make_adapter",
        blocker=(
            "Requires the exact pinned checkout, its isolated Python environment, a running "
            "Docker daemon and a successful official custom-agent import-hook proof."
        ),
    ),
}

STRATEGY_CATALOG: Mapping[str, StrategySpec] = {
    "full_cot": StrategySpec("full_cot", "Full CoT", "visible answer + complete native reasoning"),
    "structured": StrategySpec("structured", "Structured", "visible answer + structured reasoning", True),
    "summary": StrategySpec("summary", "Summary", "visible answer + summarized reasoning", True),
    "caveman": StrategySpec("caveman", "Caveman", "visible answer + telegraphic reasoning", True),
    "answer_only": StrategySpec("answer_only", "Answer only", "visible answer without reasoning"),
    "discard": StrategySpec(
        "discard",
        "Discard",
        "no natural assistant memory; tool-call scaffolding only",
        selected_by_default=False,
    ),
}


class PresetMaterializationRequired(RuntimeError):
    def __init__(self, benchmark: str, preset: TaskPreset):
        self.benchmark = benchmark
        self.preset = preset
        super().__init__(
            f"{benchmark}/{preset.preset_id} must be materialized from the pinned checkout: "
            f"{dict(preset.selector)}"
        )


def get_catalog() -> dict[str, Any]:
    """Return a stable JSON shape used by both CLI and the Pro API."""

    return {
        "catalog_version": 1,
        "benchmarks": [asdict(BENCHMARK_CATALOG[key]) for key in BENCHMARKS],
        "strategies": [asdict(STRATEGY_CATALOG[key]) for key in CANONICAL_STRATEGIES],
        "defaults": {
            "baseline_strategy": "answer_only",
            "preset_id": "smoke",
            "seeds": [0],
            "model": dict(VALIDATED_MODEL_PROFILE),
        },
    }


def get_preset(benchmark: str, preset_id: str) -> TaskPreset:
    try:
        spec = BENCHMARK_CATALOG[benchmark]
    except KeyError as exc:
        raise ValueError(f"Unknown benchmark: {benchmark}") from exc
    for preset in spec.presets:
        if preset.preset_id == preset_id:
            return preset
    raise ValueError(f"Unknown preset {preset_id!r} for {benchmark}")


def materialize_preset(
    benchmark: str,
    preset_id: str,
    *,
    task_provider=None,
) -> tuple[str, ...]:
    """Resolve a preset to real IDs before creating the immutable manifest.

    Dynamic presets never manufacture placeholder IDs.  The setup/runtime layer
    must enumerate the pinned checkout through ``task_provider(benchmark,
    selector)`` and the resulting IDs are then frozen in the manifest.
    """

    preset = get_preset(benchmark, preset_id)
    if preset.task_ids:
        return preset.task_ids
    if task_provider is None:
        raise PresetMaterializationRequired(benchmark, preset)
    values = tuple(str(value) for value in task_provider(benchmark, dict(preset.selector)))
    if not values:
        raise ValueError(f"Preset {benchmark}/{preset_id} resolved to zero tasks")
    if len(set(values)) != len(values):
        raise ValueError(f"Preset {benchmark}/{preset_id} resolved duplicate task ids")
    limit = preset.selector.get("limit")
    return values[: int(limit)] if limit is not None else values


def build_cells(manifest: ExperimentManifest) -> list[ExperimentCell]:
    """Expand an immutable manifest into a reproducible, paired cell matrix.

    Arm order is randomized *inside* each benchmark/task/seed group.  The RNG
    seed derives from the manifest digest and group identity, so resuming a run
    preserves the exact order without storing mutable scheduler state.
    """

    manifest.validate()
    unknown = [name for name in manifest.benchmarks if name not in BENCHMARK_CATALOG]
    if unknown:
        raise ValueError(f"Unknown benchmarks: {unknown}")
    cells: list[ExperimentCell] = []
    ordinal = 0
    for benchmark in manifest.benchmarks:
        for task_id in manifest.task_ids[benchmark]:
            for seed in manifest.seeds:
                group_identity = {
                    "run_id": manifest.run_id,
                    "benchmark": benchmark,
                    "task_id": task_id,
                    "seed": int(seed),
                }
                group_id = "grp_" + stable_digest(group_identity)[:20]
                strategies = list(manifest.strategies)
                shuffle_seed = int(
                    hashlib.sha256(
                        f"{manifest.digest}|{group_id}|arm-order".encode("utf-8")
                    ).hexdigest()[:16],
                    16,
                )
                random.Random(shuffle_seed).shuffle(strategies)
                for arm_order, strategy in enumerate(strategies):
                    identity = {**group_identity, "strategy": strategy}
                    cell_id = "cell_" + stable_digest(identity)[:24]
                    cells.append(
                        ExperimentCell(
                            run_id=manifest.run_id,
                            cell_id=cell_id,
                            group_id=group_id,
                            benchmark=benchmark,
                            task_id=task_id,
                            strategy=strategy,
                            seed=int(seed),
                            ordinal=ordinal,
                            arm_order=arm_order,
                        )
                    )
                    ordinal += 1
    return cells


def compare_manifests(
    left: ExperimentManifest,
    right: ExperimentManifest,
) -> dict[str, Any]:
    """Describe whether two runs support a paired comparison.

    Side-by-side viewing is always allowed.  Paired deltas require identical
    protocol, model/runtime, upstream commits, tasks and user simulator.
    """

    blockers: list[str] = []
    common_strategies = sorted(set(left.strategies).intersection(right.strategies))
    left_custom = {item.strategy_id: item.code_sha256 for item in left.custom_strategies}
    right_custom = {item.strategy_id: item.code_sha256 for item in right.custom_strategies}
    checks = {
        "protocol": (
            left.protocol_version,
            left.message_history_protocol,
        )
        == (right.protocol_version, right.message_history_protocol),
        "model": _comparison_model(left.model) == _comparison_model(right.model),
        "runtime": _comparison_runtime(left.runtime) == _comparison_runtime(right.runtime),
        "upstream_commits": dict(left.upstream_commits) == dict(right.upstream_commits),
        "task_ids": _normal_task_ids(left.task_ids) == _normal_task_ids(right.task_ids),
        "user_sim_model": left.metadata.get("user_sim_model")
        == right.metadata.get("user_sim_model"),
        "seeds": tuple(left.seeds) == tuple(right.seeds),
        "budgets": stable_digest(dict(left.budgets)) == stable_digest(dict(right.budgets)),
        "custom_code": all(
            left_custom.get(strategy) == right_custom.get(strategy)
            for strategy in common_strategies
            if strategy.startswith("custom:")
        ),
    }
    labels = {
        "protocol": "protocol/message-history version differs",
        "model": "model id, GGUF digest or quantization differs",
        "runtime": "backend, llama.cpp version or runtime arguments differ",
        "upstream_commits": "benchmark commits differ",
        "task_ids": "paired task sets differ",
        "user_sim_model": "user simulator differs",
        "seeds": "seed sets differ",
        "budgets": "generation or compression budgets differ",
        "custom_code": "custom strategy code digest differs",
    }
    for key, passed in checks.items():
        if not passed:
            blockers.append(labels[key])
    return {
        "side_by_side_allowed": True,
        "paired_allowed": not blockers and bool(common_strategies),
        "checks": checks,
        "blockers": blockers,
        "common_strategies": common_strategies,
    }


def _comparison_model(model: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        model.get(key)
        for key in (
            "model_id",
            "repository",
            "revision",
            "gguf_sha256",
            "size_bytes",
            "quantization",
            "context_size",
        )
    )


def _comparison_runtime(runtime: Mapping[str, Any]) -> tuple[Any, ...]:
    args = runtime.get("args") or runtime.get("llama_args") or ()
    if isinstance(args, list):
        args = tuple(args)
    return (
        runtime.get("backend"),
        runtime.get("llama_version"),
        args,
    )


def _normal_task_ids(task_ids: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    return {key: tuple(sorted(value)) for key, value in sorted(task_ids.items())}
