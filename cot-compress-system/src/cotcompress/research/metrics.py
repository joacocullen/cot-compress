"""Agregación científica conservadora para resultados Pro normalizados."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from statistics import mean
from typing import Any, Iterable, Optional


def aggregate_run(run: dict[str, Any], cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Build per-benchmark headlines from complete, fidelity-green paired groups."""

    manifest = run.get("manifest_json") or {}
    experiment = manifest.get("experiment") or {}
    pricing = experiment.get("pricing") if isinstance(experiment.get("pricing"), dict) else None
    baseline = str(experiment.get("baseline") or "answer_only")
    primary_seed = _primary_seed(experiment, cells)
    records = [
        _record_with_identity(cell) for cell in cells if cell.get("summary_json")
    ]
    status_counts = Counter(str(cell.get("state") or "unknown") for cell in cells)
    individually_valid = [record for record in records if _record_valid(record)]
    selected_strategies = _selected_strategies(experiment, records)

    reasons: list[str] = []
    if manifest.get("imported"):
        reasons.append(
            "La corrida fue importada y se conserva como evidencia diagnóstica."
        )
    if experiment.get("execution_mode") == "fake":
        reasons.append("La corrida usa el runner fake y solo valida el producto.")
    if not individually_valid:
        reasons.append("No hay celdas ok que pasen el gate de fidelidad.")
    if any(record.get("fidelity_pass") is False for record in records):
        reasons.append(
            "Hay grupos con una transición inicial no idéntica entre brazos."
        )
    if any(record.get("scientific_evidence") is False for record in records):
        reasons.append(
            "Hay resultados de fixture/sintéticos excluidos de la evidencia científica."
        )
    if not any(record.get("strategy_id") == baseline for record in individually_valid):
        reasons.append(f"El baseline {baseline} no tiene resultados válidos.")

    benchmark_ids = sorted(
        {str(cell.get("benchmark")) for cell in cells if cell.get("benchmark")}
        | {
            str(record.get("benchmark"))
            for record in records
            if record.get("benchmark")
        }
    )
    by_benchmark: dict[str, Any] = {}
    headline_count = 0
    expected_pair_count = 0
    complete_pair_count = 0
    headline_keys_by_benchmark: dict[str, set[tuple[str, int]]] = {}
    for benchmark in benchmark_ids:
        benchmark_cells = [
            cell for cell in cells if str(cell.get("benchmark")) == benchmark
        ]
        benchmark_records = [
            record for record in records if str(record.get("benchmark")) == benchmark
        ]
        expected_keys = {
            (str(cell.get("task_id")), int(cell.get("seed") or 0))
            for cell in benchmark_cells
        }
        expected_keys.update(
            (str(record.get("task_id")), int(record.get("seed") or 0))
            for record in benchmark_records
        )
        complete_keys = _complete_group_keys(
            benchmark_records,
            expected_keys=expected_keys,
            strategies=selected_strategies,
        )
        headline_keys_by_benchmark[benchmark] = complete_keys
        by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in benchmark_records:
            by_strategy[str(record.get("strategy_id"))].append(record)

        strategy_rows: dict[str, Any] = {}
        for strategy in selected_strategies:
            strategy_records = by_strategy.get(strategy, [])
            headline = [
                record
                for record in strategy_records
                if _pair_key(record) in complete_keys
            ]
            headline_count += len(headline)
            strategy_rows[strategy] = _strategy_row(
                strategy_records,
                headline,
                pricing=pricing,
            )

        paired: dict[str, Any] = {}
        baseline_records = by_strategy.get(baseline, [])
        for strategy in selected_strategies:
            if strategy == baseline:
                continue
            comparison = _paired_delta(
                by_strategy.get(strategy, []),
                baseline_records,
                expected_keys=expected_keys,
                complete_keys=complete_keys,
                primary_seed=primary_seed,
            )
            paired[strategy] = comparison
            expected_pair_count += comparison["n_expected_pairs"]
            complete_pair_count += comparison["n_pairs"]

        by_benchmark[benchmark] = {
            "by_strategy": strategy_rows,
            "paired_vs_baseline": paired,
            "n_expected_groups": len(expected_keys),
            "n_complete_groups": len(complete_keys),
            "paired_coverage": _ratio(len(complete_keys), len(expected_keys)),
        }

    if expected_pair_count == 0:
        reasons.append("No hay un brazo no-baseline disponible para análisis pareado.")
    elif complete_pair_count != expected_pair_count:
        reasons.append(
            f"La cobertura pareada es incompleta ({complete_pair_count}/{expected_pair_count}); "
            "el headline excluye esos grupos."
        )
    if any(record.get("status") != "ok" for record in records):
        reasons.append(
            "Hay celdas con error, truncadas o inválidas; no se imputan como score cero."
        )

    state = run.get("state")
    gate_status = (
        "interpretable"
        if not reasons and state in {"completed", "completed_with_errors"}
        else "diagnostic"
    )
    paired_coverage = _ratio(complete_pair_count, expected_pair_count)
    return {
        "schema_version": 2,
        "run_id": run["id"],
        "baseline": baseline,
        "primary_seed": primary_seed,
        "gate": {
            "status": gate_status,
            "reasons": reasons,
            "paired_coverage": paired_coverage,
        },
        "n_total": len(cells),
        "n_ok": headline_count,
        "n_fidelity_valid": len(individually_valid),
        "status_counts": dict(status_counts),
        "by_benchmark": by_benchmark,
        "task_matrix": [
            {
                "benchmark": record.get("benchmark"),
                "task_id": record.get("task_id"),
                "strategy_id": record.get("strategy_id"),
                "status": record.get("status"),
                "score": record.get("score"),
                "success": record.get("success"),
                "headline_eligible": _pair_key(record)
                in headline_keys_by_benchmark.get(str(record.get("benchmark")), set()),
            }
            for record in records
        ],
        "definitions": {
            "cache_hit_rate": "sum(cache_n) / sum(cache_n + prompt_n)",
            "headline_filter": (
                "status=ok, fidelity_pass=true, scientific_evidence!=false, and complete "
                "benchmark-task-seed group across every selected arm"
            ),
            "score_ci95": (
                "task-cluster bootstrap over task means; seeds are repetitions, fixed analysis seed"
            ),
            "paired_delta_ci95": (
                "paired task-cluster bootstrap over task-level mean deltas"
            ),
            "mcnemar": (
                "exact two-sided test on the preregistered primary seed; additional seeds "
                "are reported separately as sensitivity analyses"
            ),
            "score_scope": "official scores remain separated by benchmark and are never pooled",
            "monetary_cost": (
                {
                    "formula": "prompt_tokens * input_rate + completion_tokens * output_rate",
                    "profile": pricing,
                }
                if pricing
                else None
            ),
        },
        "provisional": state
        not in {"completed", "completed_with_errors", "cancelled", "failed"},
    }


def _record_with_identity(cell: dict[str, Any]) -> dict[str, Any]:
    record = dict(cell.get("summary_json") or {})
    for key in ("benchmark", "task_id", "strategy_id", "seed", "group_id"):
        if record.get(key) is None:
            record[key] = cell.get(key)
    return record


def _selected_strategies(
    experiment: dict[str, Any], records: list[dict[str, Any]]
) -> tuple[str, ...]:
    configured = []
    for item in experiment.get("strategies") or ():
        strategy = item.get("id") if isinstance(item, dict) else item
        if strategy is not None:
            configured.append(str(strategy))
    values = configured or sorted(
        {
            str(record.get("strategy_id"))
            for record in records
            if record.get("strategy_id")
        }
    )
    return tuple(dict.fromkeys(values))


def _primary_seed(experiment: dict[str, Any], cells: list[dict[str, Any]]) -> int:
    preregistered = experiment.get("seeds") or ()
    if preregistered:
        return int(preregistered[0])
    return int(cells[0].get("seed") or 0) if cells else 0


def _record_valid(record: dict[str, Any]) -> bool:
    return bool(
        record.get("status") == "ok"
        and record.get("fidelity_pass") is True
        and record.get("scientific_evidence") is not False
    )


def _complete_group_keys(
    records: list[dict[str, Any]],
    *,
    expected_keys: set[tuple[str, int]],
    strategies: tuple[str, ...],
) -> set[tuple[str, int]]:
    if len(strategies) < 2:
        return set()
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[_pair_key(record)].append(record)
    complete: set[tuple[str, int]] = set()
    for key in expected_keys:
        rows = grouped.get(key, [])
        counts = Counter(str(row.get("strategy_id")) for row in rows)
        if set(counts) != set(strategies) or any(
            counts[name] != 1 for name in strategies
        ):
            continue
        group_ids = {str(row.get("group_id") or "") for row in rows}
        first_turn_hashes = {
            str(row.get("first_turn_trace_hash") or "") for row in rows
        }
        if len(group_ids) != 1 or "" in group_ids:
            continue
        if len(first_turn_hashes) != 1 or "" in first_turn_hashes:
            continue
        if all(_record_valid(row) for row in rows):
            complete.add(key)
    return complete


def _strategy_row(
    records: list[dict[str, Any]],
    headline: list[dict[str, Any]],
    *,
    pricing: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    prompt_n = sum(_number(record.get("prompt_n"), default=0.0) for record in headline)
    cache_n = sum(_number(record.get("cache_n"), default=0.0) for record in headline)
    denominator = prompt_n + cache_n
    successes = [
        1.0 if record.get("success") is True else 0.0
        for record in headline
        if record.get("success") is not None
    ]
    compression_calls = [
        record for record in headline if record.get("compression_fallback") is not None
    ]
    return {
        "n": len(headline),
        "n_expected": len(records),
        "n_ok": len(headline),
        "n_fidelity_valid": sum(1 for record in records if _record_valid(record)),
        "success_rate": _mean(successes),
        "mean_score": _mean(record.get("score") for record in headline),
        "score_ci95": _bootstrap_task_values(headline, "score"),
        "mean_total_tokens": _mean(record.get("total_tokens") for record in headline),
        "mean_prompt_tokens": _mean(record.get("prompt_tokens") for record in headline),
        "mean_completion_tokens": _mean(
            record.get("completion_tokens") for record in headline
        ),
        "mean_compression_tokens": _mean(
            _sum_if_finite(
                record.get("compression_input_tokens"),
                record.get("compression_output_tokens"),
            )
            for record in headline
        ),
        "mean_latency_ms": _mean(record.get("latency_ms") for record in headline),
        "mean_monetary_cost": _mean(
            _monetary_cost(record, pricing) for record in headline
        ) if pricing else None,
        "monetary_currency": str(pricing.get("currency") or "USD") if pricing else None,
        "cache_hit_rate": cache_n / denominator if denominator else None,
        "compression_fallback_rate": _mean(
            1.0 if record.get("compression_fallback") else 0.0
            for record in compression_calls
        ),
    }


def _monetary_cost(
    record: dict[str, Any], pricing: Optional[dict[str, Any]]
) -> Optional[float]:
    if not pricing:
        return None
    prompt = record.get("prompt_tokens")
    completion = record.get("completion_tokens")
    if not _finite(prompt) or not _finite(completion):
        return None
    input_rate = _number(pricing.get("input_per_million"), default=0.0)
    output_rate = _number(pricing.get("output_per_million"), default=0.0)
    return (float(prompt) * input_rate + float(completion) * output_rate) / 1_000_000


def _paired_delta(
    treatment: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    expected_keys: set[tuple[str, int]],
    complete_keys: set[tuple[str, int]],
    primary_seed: int,
) -> dict[str, Any]:
    treatment_by_key = {_pair_key(record): record for record in treatment}
    baseline_by_key = {_pair_key(record): record for record in baseline}
    pairs = [
        (treatment_by_key[key], baseline_by_key[key])
        for key in sorted(complete_keys)
        if key in treatment_by_key and key in baseline_by_key
    ]
    score = _paired_task_delta(pairs, "score")
    success = _paired_success_delta(pairs)
    tokens = _paired_task_delta(pairs, "total_tokens")
    latency = _paired_task_delta(pairs, "latency_ms")
    primary_pairs = [pair for pair in pairs if _pair_key(pair[0])[1] == primary_seed]
    extra_seeds = sorted({_pair_key(pair[0])[1] for pair in pairs} - {primary_seed})
    return {
        "n_expected_pairs": len(expected_keys),
        "n_pairs": len(pairs),
        "paired_coverage": _ratio(len(pairs), len(expected_keys)),
        "n_tasks": len({_pair_key(left)[0] for left, _ in pairs}),
        "mean_score_delta": score["estimate"],
        "score_delta_ci95": score["ci95"],
        "n_score_pairs": score["n_pairs"],
        "mean_success_delta": success["estimate"],
        "mean_total_token_delta": tokens["estimate"],
        "mean_latency_delta_ms": latency["estimate"],
        "mcnemar": {**_mcnemar_pairs(primary_pairs), "primary_seed": primary_seed},
        "mcnemar_additional_seed_sensitivity": {
            str(seed): {
                **_mcnemar_pairs(
                    [pair for pair in pairs if _pair_key(pair[0])[1] == seed]
                ),
                "seed": seed,
            }
            for seed in extra_seeds
        },
    }


def _paired_task_delta(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]], field: str
) -> dict[str, Any]:
    by_task: dict[str, list[float]] = defaultdict(list)
    for left, right in pairs:
        left_value = left.get(field)
        right_value = right.get(field)
        if _finite(left_value) and _finite(right_value):
            by_task[_pair_key(left)[0]].append(float(left_value) - float(right_value))
    task_means = [mean(values) for _, values in sorted(by_task.items()) if values]
    return {
        "estimate": _mean(task_means),
        "ci95": _bootstrap_values(task_means),
        "n_tasks": len(task_means),
        "n_pairs": sum(len(values) for values in by_task.values()),
    }


def _paired_success_delta(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    by_task: dict[str, list[float]] = defaultdict(list)
    n_pairs = 0
    for left, right in pairs:
        if left.get("success") is None or right.get("success") is None:
            continue
        n_pairs += 1
        by_task[_pair_key(left)[0]].append(
            float(bool(left.get("success"))) - float(bool(right.get("success")))
        )
    task_means = [mean(values) for _, values in sorted(by_task.items()) if values]
    return {
        "estimate": _mean(task_means),
        "n_tasks": len(task_means),
        "n_pairs": n_pairs,
    }


def _mcnemar_pairs(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    binary_pairs = [
        pair
        for pair in pairs
        if pair[0].get("success") is not None and pair[1].get("success") is not None
    ]
    treatment_wins = sum(
        left.get("success") is True and right.get("success") is False
        for left, right in binary_pairs
    )
    baseline_wins = sum(
        left.get("success") is False and right.get("success") is True
        for left, right in binary_pairs
    )
    return {
        "n_pairs": len(binary_pairs),
        "treatment_wins": treatment_wins,
        "baseline_wins": baseline_wins,
        "p_value": _mcnemar(treatment_wins, baseline_wins),
    }


def _pair_key(record: dict[str, Any]) -> tuple[str, int]:
    return (str(record.get("task_id")), int(record.get("seed") or 0))


def _mcnemar(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, index) for index in range(k + 1)) / (2**n))


def _bootstrap_task_values(
    records: list[dict[str, Any]], field: str
) -> Optional[list[float]]:
    by_task: dict[str, list[float]] = defaultdict(list)
    for record in records:
        value = record.get(field)
        if _finite(value):
            by_task[str(record.get("task_id"))].append(float(value))
    task_values = [mean(values) for _, values in sorted(by_task.items()) if values]
    return _bootstrap_values(task_values)


def _bootstrap_values(values: Iterable[float]) -> Optional[list[float]]:
    clean = [float(value) for value in values if _finite(value)]
    if not clean:
        return None
    if len(clean) == 1:
        return [clean[0], clean[0]]
    rng = random.Random(20260711)
    samples = sorted(mean(rng.choice(clean) for _ in clean) for _ in range(2000))
    return [samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples)) - 1]]


def _sum_if_finite(*values: Any) -> Optional[float]:
    return (
        sum(float(value) for value in values)
        if all(_finite(value) for value in values)
        else None
    )


def _number(value: Any, *, default: float) -> float:
    return float(value) if _finite(value) else default


def _finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _mean(values: Iterable[Any]) -> Optional[float]:
    clean = [float(value) for value in values if _finite(value)]
    return mean(clean) if clean else None


def _ratio(numerator: Any, denominator: Any) -> Optional[float]:
    if not _finite(numerator) or not _finite(denominator) or float(denominator) == 0:
        return None
    return float(numerator) / float(denominator)
