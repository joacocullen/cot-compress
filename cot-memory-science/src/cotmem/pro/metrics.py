"""Auditable Pro metrics: validity gates, cost, cache, latency and paired inference."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .schema import BASELINE_STRATEGY, PROTOCOL_VERSION, CellResult


def aggregate_pro_metrics(
    records: Sequence[CellResult],
    *,
    baseline_strategy: str = BASELINE_STRATEGY,
    bootstrap_iterations: int = 2000,
    confidence: float = 0.95,
    primary_seed: Optional[int] = None,
    expected_strategies: Optional[Sequence[str]] = None,
    expected_group_keys: Optional[Mapping[str, Iterable[tuple[str, int]]]] = None,
) -> dict[str, Any]:
    """Aggregate without mixing official scores across benchmarks.

    Headline rows use only ``status=ok`` records that pass fidelity.  Errors,
    truncations and fidelity failures remain visible in coverage/status counts;
    they are never rewritten to zero.  Bootstrap resamples task IDs (clusters),
    not seed rows, so repeated seeds do not become fake independent tasks.
    """

    if bootstrap_iterations < 100:
        raise ValueError("bootstrap_iterations must be at least 100")
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    for record in records:
        record.validate()
    if primary_seed is None:
        # Callers with a manifest must pass its first (preregistered) seed.  The
        # first observed seed is a safer fallback than sorting: numeric order is
        # not a preregistration rule.
        primary_seed = int(records[0].seed) if records else 0
    invalid_group_ids, _group_failures = _fidelity_group_failures(records)

    by_benchmark: dict[str, list[CellResult]] = defaultdict(list)
    for record in records:
        by_benchmark[record.benchmark].append(record)
    normalized_expected_keys = {
        str(benchmark): {(str(task_id), int(seed)) for task_id, seed in keys}
        for benchmark, keys in dict(expected_group_keys or {}).items()
    }
    for benchmark in normalized_expected_keys:
        by_benchmark.setdefault(benchmark, [])

    output: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "metric_schema_version": 1,
        "baseline_strategy": baseline_strategy,
        "primary_seed": int(primary_seed),
        "n_records": len(records),
        "n_synthetic": sum(1 for r in records if bool(r.metadata.get("synthetic"))),
        "n_diagnostic_fixture": sum(
            1 for r in records if r.metadata.get("scientific_evidence") is False
        ),
        "status_counts": dict(sorted(Counter(r.status for r in records).items())),
        "n_analysis_valid": sum(
            1
            for r in records
            if r.analysis_valid
            and r.group_id not in invalid_group_ids
            and r.metadata.get("scientific_evidence") is not False
        ),
        "n_fidelity_failed": sum(
            1 for r in records if r.status == "ok" and not r.fidelity.passed
        ),
        "by_benchmark": {},
        "definitions": metric_definitions(),
    }
    benchmark_gates: list[bool] = []
    for benchmark, rows in sorted(by_benchmark.items()):
        benchmark_metrics = _benchmark_metrics(
            benchmark,
            rows,
            baseline_strategy=baseline_strategy,
            bootstrap_iterations=bootstrap_iterations,
            confidence=confidence,
            primary_seed=int(primary_seed),
            expected_strategies=expected_strategies,
            expected_group_keys=normalized_expected_keys.get(benchmark),
        )
        output["by_benchmark"][benchmark] = benchmark_metrics
        benchmark_gates.append(bool(benchmark_metrics["interpretation_gate"]["passed"]))

    output["interpretation_gate"] = {
        "passed": bool(benchmark_gates) and all(benchmark_gates),
        "label": (
            "fit_for_interpretation"
            if benchmark_gates and all(benchmark_gates)
            else "diagnostic_only"
        ),
        "note": (
            "Official scores are reported per benchmark and are never averaged across benchmarks."
        ),
    }
    return _jsonable(output)


def metric_definitions() -> dict[str, Any]:
    return {
        "analysis_valid": "status=ok and every fidelity check passed",
        "success_rate": "mean official binary success among analysis-valid cells with success set",
        "mean_score": "mean task score within one benchmark; never pooled across benchmarks",
        "score_per_1k_tokens": "score / total model-call tokens * 1000, averaged by cell",
        "weighted_cache_hit_rate": "sum(cache_n) / sum(cache_n + prompt_n) across model calls",
        "uncached_prompt_tokens": "sum(prompt_n); llama.cpp tokens evaluated rather than reused",
        "paired_coverage": "valid baseline/arm task-seed pairs / union of expected task-seed keys",
        "headline_filter": "status=ok, fidelity green, scientific evidence, and a complete paired group across selected arms",
        "bootstrap_ci": "percentile paired bootstrap over task-level mean deltas; seeds are repetitions inside each task",
        "mcnemar": "two-sided exact binomial test on the preregistered primary seed; each additional seed is a separate sensitivity analysis",
        "latency": "wall time and model timings in milliseconds; compression is also reported separately",
    }


def mcnemar_exact_binary(
    pairs: Sequence[tuple[CellResult, CellResult]],
) -> dict[str, Any]:
    """Exact two-sided McNemar test for ``(arm, baseline)`` pairs."""

    arm_only = 0
    baseline_only = 0
    n_binary_pairs = 0
    for arm, baseline in pairs:
        if arm.success is None or baseline.success is None:
            continue
        n_binary_pairs += 1
        if arm.success and not baseline.success:
            arm_only += 1
        elif baseline.success and not arm.success:
            baseline_only += 1
    discordant = arm_only + baseline_only
    if discordant == 0:
        p_value = 1.0
    else:
        low = min(arm_only, baseline_only)
        tail = sum(math.comb(discordant, index) for index in range(low + 1))
        p_value = min(1.0, 2.0 * tail / (2.0**discordant))
    return {
        "n_pairs": n_binary_pairs,
        "arm_only_success": arm_only,
        "baseline_only_success": baseline_only,
        "n_discordant": discordant,
        "p_value": p_value,
    }


def paired_cluster_bootstrap(
    pairs: Sequence[tuple[CellResult, CellResult]],
    value: Callable[[CellResult], Optional[float]],
    *,
    iterations: int = 2000,
    confidence: float = 0.95,
    seed_material: str = "cotmem-pro-bootstrap",
) -> dict[str, Any]:
    """Paired percentile CI, clustering repeated seeds under ``task_id``."""

    by_task: dict[str, list[float]] = defaultdict(list)
    for arm, baseline in pairs:
        arm_value = value(arm)
        base_value = value(baseline)
        if _finite(arm_value) and _finite(base_value):
            by_task[arm.task_id].append(float(arm_value) - float(base_value))
    task_ids = sorted(by_task)
    task_deltas = [_mean(by_task[task_id]) for task_id in task_ids]
    task_deltas = [float(delta) for delta in task_deltas if _finite(delta)]
    n_pairs = sum(len(by_task[task_id]) for task_id in task_ids)
    if not task_deltas:
        return {
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "confidence": confidence,
            "n_tasks": 0,
            "n_pairs": 0,
            "iterations": iterations,
        }
    # The estimand is the mean task effect.  Seeds are repeated measurements of
    # a task, so each task contributes exactly one task-level mean regardless
    # of how many valid seeds it happens to have.
    estimate = _mean(task_deltas)
    if len(task_ids) == 1:
        samples = [estimate]
    else:
        seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        samples = []
        for _ in range(iterations):
            selected = [rng.choice(task_ids) for _ in task_ids]
            samples.append(_mean(_mean(by_task[task_id]) for task_id in selected))
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": estimate,
        "ci_low": _percentile(samples, alpha),
        "ci_high": _percentile(samples, 1.0 - alpha),
        "confidence": confidence,
        "n_tasks": len(task_ids),
        "n_pairs": n_pairs,
        "iterations": iterations,
    }


def _benchmark_metrics(
    benchmark: str,
    records: Sequence[CellResult],
    *,
    baseline_strategy: str,
    bootstrap_iterations: int,
    confidence: float,
    primary_seed: int,
    expected_strategies: Optional[Sequence[str]],
    expected_group_keys: Optional[set[tuple[str, int]]],
) -> dict[str, Any]:
    by_strategy: dict[str, list[CellResult]] = defaultdict(list)
    for record in records:
        by_strategy[record.strategy].append(record)
    invalid_group_ids, group_failures = _fidelity_group_failures(records)
    strategies = tuple(
        dict.fromkeys(
            str(strategy) for strategy in (expected_strategies or tuple(by_strategy))
        )
    )
    complete_group_keys = _complete_group_keys(
        records,
        strategies=set(strategies),
        invalid_group_ids=invalid_group_ids,
    )
    rows = {
        strategy: _strategy_metrics(
            strategy_records,
            invalid_group_ids=invalid_group_ids,
            complete_group_keys=complete_group_keys,
        )
        for strategy in sorted(strategies)
        for strategy_records in (by_strategy.get(strategy, ()),)
    }
    comparisons: dict[str, Any] = {}
    for strategy in sorted(strategies):
        if strategy == baseline_strategy:
            continue
        comparisons[strategy] = _paired_comparison(
            benchmark,
            strategy,
            by_strategy[strategy],
            baseline_strategy,
            by_strategy.get(baseline_strategy, ()),
            iterations=bootstrap_iterations,
            confidence=confidence,
            primary_seed=primary_seed,
            invalid_group_ids=invalid_group_ids,
            complete_group_keys=complete_group_keys,
            expected_keys=expected_group_keys,
        )

    status_counts = Counter(record.status for record in records)
    fidelity_failures = [
        record
        for record in records
        if record.status == "ok"
        and (not record.fidelity.passed or record.group_id in invalid_group_ids)
    ]
    synthetic = [record for record in records if bool(record.metadata.get("synthetic"))]
    diagnostic = [
        record
        for record in records
        if record.metadata.get("scientific_evidence") is False
    ]
    baseline_present = baseline_strategy in by_strategy
    all_pairs_complete = bool(comparisons) and all(
        comparison["paired_coverage"] == 1.0 for comparison in comparisons.values()
    )
    passed = (
        baseline_present
        and not synthetic
        and not diagnostic
        and not fidelity_failures
        and status_counts.get("ok", 0) == len(records)
        and all_pairs_complete
    )
    blockers: list[str] = []
    if not baseline_present:
        blockers.append(f"missing baseline {baseline_strategy}")
    if synthetic:
        blockers.append(
            f"{len(synthetic)} cells are synthetic and cannot be scientific evidence"
        )
    if diagnostic:
        blockers.append(
            f"{len(diagnostic)} cells use diagnostic fixtures rather than official benchmark graders"
        )
    if fidelity_failures:
        blockers.append(f"{len(fidelity_failures)} ok cells failed fidelity")
    if group_failures:
        blockers.append(
            f"{len(group_failures)} paired groups have inconsistent first-turn identity"
        )
    non_ok = len(records) - status_counts.get("ok", 0)
    if non_ok:
        blockers.append(f"{non_ok} cells are error/truncated/blocked/cancelled")
    if comparisons and not all_pairs_complete:
        blockers.append("paired coverage is below 100%")
    if not comparisons:
        blockers.append("no non-baseline arm available")
    return {
        "n_records": len(records),
        "status_counts": dict(sorted(status_counts.items())),
        "strategies": rows,
        "comparisons_vs_baseline": comparisons,
        "interpretation_gate": {
            "passed": passed,
            "label": "fit_for_interpretation" if passed else "diagnostic_only",
            "blockers": blockers,
            "group_failures": group_failures,
        },
    }


def _strategy_metrics(
    records: Sequence[CellResult],
    *,
    invalid_group_ids: set[str],
    complete_group_keys: set[tuple[str, int]],
) -> dict[str, Any]:
    fidelity_valid = [
        record
        for record in records
        if record.analysis_valid
        and record.group_id not in invalid_group_ids
        and record.metadata.get("scientific_evidence") is not False
    ]
    valid = [
        record
        for record in fidelity_valid
        if (record.task_id, int(record.seed)) in complete_group_keys
    ]
    successes = [
        1.0 if record.success else 0.0 for record in valid if record.success is not None
    ]
    scores = [record.score for record in valid if _finite(record.score)]
    official = [
        record.official_score for record in valid if _finite(record.official_score)
    ]
    score_per_1k = [
        float(record.score) * 1000.0 / max(1, record.total_tokens)
        for record in valid
        if _finite(record.score)
    ]
    calls = [call for record in valid for call in record.calls]
    cache_n = sum(max(0, call.cache_n) for call in calls)
    prompt_n = sum(max(0, call.prompt_n) for call in calls)
    cache_denominator = cache_n + prompt_n
    decode_ms = sum(
        float(call.decode_ms)
        for call in calls
        if _finite(call.decode_ms) and call.decode_ms > 0
    )
    decoded_tokens = sum(
        max(0, call.completion_tokens)
        for call in calls
        if _finite(call.decode_ms) and call.decode_ms > 0
    )
    actor_metrics: dict[str, Any] = {}
    by_actor: dict[str, list[Any]] = defaultdict(list)
    for call in calls:
        by_actor[call.actor].append(call)
    for actor, actor_calls in sorted(by_actor.items()):
        actor_cache = sum(max(0, call.cache_n) for call in actor_calls)
        actor_prompt_n = sum(max(0, call.prompt_n) for call in actor_calls)
        actor_metrics[actor] = {
            "n_calls": len(actor_calls),
            "prompt_tokens": sum(max(0, call.prompt_tokens) for call in actor_calls),
            "completion_tokens": sum(
                max(0, call.completion_tokens) for call in actor_calls
            ),
            "cache_n": actor_cache,
            "prompt_n": actor_prompt_n,
            "weighted_cache_hit_rate": _ratio(
                actor_cache, actor_cache + actor_prompt_n
            ),
            "total_ms": sum(
                float(call.total_ms) for call in actor_calls if _finite(call.total_ms)
            ),
        }
    return {
        "n_expected": len(records),
        "n_ok": sum(1 for record in records if record.status == "ok"),
        "n_fidelity_valid": len(fidelity_valid),
        "n_analysis_valid": len(valid),
        "status_counts": dict(
            sorted(Counter(record.status for record in records).items())
        ),
        "success_rate": _mean(successes),
        "mean_score": _mean(scores),
        "mean_official_score": _mean(official),
        "mean_score_per_1k_tokens": _mean(score_per_1k),
        "mean_total_tokens": _mean(record.total_tokens for record in valid),
        "total_prompt_tokens": sum(record.prompt_tokens for record in valid),
        "total_completion_tokens": sum(record.completion_tokens for record in valid),
        "total_tokens": sum(record.total_tokens for record in valid),
        "weighted_cache_hit_rate": _ratio(cache_n, cache_denominator),
        "cache_n": cache_n,
        "uncached_prompt_tokens": prompt_n,
        "mean_wall_time_ms": _mean(record.wall_time_ms for record in valid),
        "median_wall_time_ms": _median(record.wall_time_ms for record in valid),
        "mean_ttft_ms": _mean(call.ttft_ms for call in calls),
        "mean_prefill_ms": _mean(call.prefill_ms for call in calls),
        "decode_tokens_per_second": _ratio(decoded_tokens * 1000.0, decode_ms),
        "peak_context_tokens": max(
            (record.peak_context_tokens for record in valid), default=None
        ),
        "mean_turn_count": _mean(record.turn_count for record in valid),
        "invalid_action_rate": _ratio(
            sum(r.invalid_action_count for r in valid), sum(r.step_count for r in valid)
        ),
        "repeated_action_rate": _ratio(
            sum(r.repeated_action_count for r in valid),
            sum(r.step_count for r in valid),
        ),
        "loop_rate": _mean(1.0 if record.loop_detected else 0.0 for record in valid),
        "timeout_rate": _mean(1.0 if record.timeout else 0.0 for record in valid),
        "compression": {
            "n_calls": sum(record.compression_calls for record in valid),
            "input_tokens": sum(record.compression_input_tokens for record in valid),
            "output_tokens": sum(record.compression_output_tokens for record in valid),
            "output_to_input_ratio": _ratio(
                sum(record.compression_output_tokens for record in valid),
                sum(record.compression_input_tokens for record in valid),
            ),
            "latency_ms": sum(record.compression_latency_ms for record in valid),
            "fallback_rate": _ratio(
                sum(record.compression_fallback_count for record in valid),
                sum(record.compression_calls for record in valid),
            ),
        },
        "by_actor": actor_metrics,
        "fidelity": {
            "pass_rate": _ratio(
                sum(1 for r in records if r.fidelity.passed), len(records)
            ),
            "template_verified_rate": _mean(
                1.0 if r.fidelity.template_verified else 0.0 for r in records
            ),
            "first_turn_match_rate": _mean(
                1.0 if r.fidelity.first_turn_match else 0.0
                for r in records
                if r.fidelity.first_turn_match is not None
            ),
            "reasoning_leak_rate": _mean(
                1.0 if r.fidelity.reasoning_leak else 0.0 for r in records
            ),
        },
    }


def _paired_comparison(
    benchmark: str,
    strategy: str,
    arm_records: Sequence[CellResult],
    baseline_strategy: str,
    baseline_records: Sequence[CellResult],
    *,
    iterations: int,
    confidence: float,
    primary_seed: int,
    invalid_group_ids: set[str],
    complete_group_keys: set[tuple[str, int]],
    expected_keys: Optional[set[tuple[str, int]]],
) -> dict[str, Any]:
    arm_by_key = {(record.task_id, record.seed): record for record in arm_records}
    baseline_by_key = {
        (record.task_id, record.seed): record for record in baseline_records
    }
    expected_keys = set(expected_keys or set(arm_by_key).union(baseline_by_key))
    pairs = [
        (arm_by_key[key], baseline_by_key[key])
        for key in sorted(set(arm_by_key).intersection(baseline_by_key))
        if arm_by_key[key].analysis_valid
        and baseline_by_key[key].analysis_valid
        and arm_by_key[key].group_id not in invalid_group_ids
        and baseline_by_key[key].group_id not in invalid_group_ids
        and arm_by_key[key].metadata.get("scientific_evidence") is not False
        and baseline_by_key[key].metadata.get("scientific_evidence") is not False
        and key in complete_group_keys
    ]
    excluded = Counter()
    for key in expected_keys:
        arm = arm_by_key.get(key)
        baseline = baseline_by_key.get(key)
        if arm is None or baseline is None:
            excluded["missing_arm"] += 1
        elif arm.status != "ok" or baseline.status != "ok":
            excluded["non_ok"] += 1
        elif (
            not arm.fidelity.passed
            or not baseline.fidelity.passed
            or arm.group_id in invalid_group_ids
            or baseline.group_id in invalid_group_ids
            or arm.metadata.get("scientific_evidence") is False
            or baseline.metadata.get("scientific_evidence") is False
        ):
            excluded["fidelity_failed"] += 1
        elif key not in complete_group_keys:
            excluded["incomplete_group"] += 1
    common = {
        "iterations": iterations,
        "confidence": confidence,
    }
    values: dict[str, Callable[[CellResult], Optional[float]]] = {
        "score": lambda record: record.score,
        "official_score": lambda record: record.official_score,
        "success": lambda record: None
        if record.success is None
        else (1.0 if record.success else 0.0),
        "total_tokens": lambda record: float(record.total_tokens),
        "wall_time_ms": lambda record: float(record.wall_time_ms),
        "cache_hit_rate": _cell_cache_rate,
    }
    deltas = {
        name: paired_cluster_bootstrap(
            pairs,
            accessor,
            iterations=iterations,
            confidence=confidence,
            seed_material=f"{benchmark}|{strategy}|{baseline_strategy}|{name}",
        )
        for name, accessor in values.items()
    }
    additional_seed_sensitivity = {
        str(seed): {
            **mcnemar_exact_binary(
                [pair for pair in pairs if int(pair[0].seed) == seed]
            ),
            "seed": seed,
        }
        for seed in sorted({int(pair[0].seed) for pair in pairs} - {primary_seed})
    }
    return {
        "baseline_strategy": baseline_strategy,
        "n_expected_pairs": len(expected_keys),
        "n_valid_pairs": len(pairs),
        "paired_coverage": _ratio(len(pairs), len(expected_keys)),
        "n_tasks": len({arm.task_id for arm, _ in pairs}),
        "excluded_reason_counts": dict(sorted(excluded.items())),
        "deltas": deltas,
        "mcnemar": {
            **mcnemar_exact_binary(
                [pair for pair in pairs if int(pair[0].seed) == primary_seed]
            ),
            "primary_seed": primary_seed,
        },
        "mcnemar_additional_seed_sensitivity": additional_seed_sensitivity,
        "bootstrap": common,
    }


def _complete_group_keys(
    records: Sequence[CellResult],
    *,
    strategies: set[str],
    invalid_group_ids: set[str],
) -> set[tuple[str, int]]:
    """Return task/seed groups eligible for headline estimates.

    A group is complete only when every selected arm has exactly one valid,
    non-diagnostic cell and all rows share the frozen group id and first-turn
    hash.  Requiring at least two strategies prevents a lone baseline result
    from becoming a provisional headline before its paired arm finishes.
    """

    if len(strategies) < 2:
        return set()
    grouped: dict[tuple[str, int], list[CellResult]] = defaultdict(list)
    for record in records:
        grouped[(record.task_id, int(record.seed))].append(record)
    complete: set[tuple[str, int]] = set()
    for key, rows in grouped.items():
        counts = Counter(row.strategy for row in rows)
        if set(counts) != strategies or any(
            counts[strategy] != 1 for strategy in strategies
        ):
            continue
        group_ids = {row.group_id for row in rows}
        hashes = {row.fidelity.first_turn_trace_hash for row in rows}
        if (
            len(group_ids) != 1
            or group_ids & invalid_group_ids
            or len(hashes) != 1
            or "" in hashes
        ):
            continue
        if all(
            row.analysis_valid and row.metadata.get("scientific_evidence") is not False
            for row in rows
        ):
            complete.add(key)
    return complete


def _cell_cache_rate(record: CellResult) -> Optional[float]:
    return _ratio(record.cache_n, record.cache_n + record.prompt_n)


def _fidelity_group_failures(
    records: Sequence[CellResult],
) -> tuple[set[str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, int], list[CellResult]] = defaultdict(list)
    for record in records:
        grouped[(record.benchmark, record.task_id, int(record.seed))].append(record)
    invalid: set[str] = set()
    failures: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        ok_rows = [row for row in rows if row.status == "ok"]
        if not ok_rows:
            continue
        group_ids = {row.group_id for row in ok_rows}
        hashes = {
            row.fidelity.first_turn_trace_hash
            for row in ok_rows
            if row.fidelity.first_turn_trace_hash
        }
        reasons = []
        if len(group_ids) != 1:
            reasons.append("group_id_mismatch")
        if len(hashes) != 1:
            reasons.append("first_turn_trace_hash_mismatch_or_missing")
        if reasons:
            invalid.update(group_ids)
            failures.append(
                {
                    "benchmark": key[0],
                    "task_id": key[1],
                    "seed": key[2],
                    "reasons": reasons,
                }
            )
    return invalid, failures


def _mean(values: Iterable[Any]) -> Optional[float]:
    valid = [float(value) for value in values if _finite(value)]
    return sum(valid) / len(valid) if valid else None


def _median(values: Iterable[Any]) -> Optional[float]:
    valid = [float(value) for value in values if _finite(value)]
    return statistics.median(valid) if valid else None


def _ratio(numerator: Any, denominator: Any) -> Optional[float]:
    if not _finite(numerator) or not _finite(denominator) or float(denominator) == 0.0:
        return None
    return float(numerator) / float(denominator)


def _finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _percentile(values: Sequence[float], probability: float) -> Optional[float]:
    clean = sorted(float(value) for value in values if _finite(value))
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    position = min(1.0, max(0.0, probability)) * (len(clean) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return clean[lower]
    weight = position - lower
    return clean[lower] * (1.0 - weight) + clean[upper] * weight


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
