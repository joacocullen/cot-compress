"""Aggregation and persistence for agentic PT runs."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Iterable, Mapping, Optional, Sequence

from .schema import (
    AGENTIC_PROTOCOL_VERSION,
    PRESERVE_THINKING,
    VISIBLE_HISTORY,
    AgenticRunRecord,
)


def _is_success(record: AgenticRunRecord) -> Optional[bool]:
    """"Acierta" para McNemar: success==True, o score>=1.0 si success no esta."""
    if record.success is not None:
        return bool(record.success)
    if record.score is None or not _is_finite(record.score):
        return None
    return float(record.score) >= 1.0


def mcnemar_exact(pairs: Sequence[tuple[AgenticRunRecord, AgenticRunRecord]]) -> dict:
    """McNemar exacto (test binomial) sobre pares (preserve, visible).

    Cada elemento de `pairs` es (record_preserve, record_visible) para el mismo
    (task_id, seed). "Acierta" = success==True (o score>=1.0 si success falta).

    n01: visible acierta y preserve falla.
    n10: preserve acierta y visible falla.
    p_value: two-sided exacto sobre Binom(n01+n10, 0.5), sumando ambas colas
    con math.comb (sin scipy). n=0 -> p_value=1.0 (no hay evidencia de asimetria).
    """
    n01 = 0  # visible acierta, preserve falla
    n10 = 0  # preserve acierta, visible falla
    n_pairs = 0
    for preserve, visible in pairs:
        p_ok = _is_success(preserve)
        v_ok = _is_success(visible)
        if p_ok is None or v_ok is None:
            continue
        n_pairs += 1
        if v_ok and not p_ok:
            n01 += 1
        elif p_ok and not v_ok:
            n10 += 1
    n = n01 + n10
    if n == 0:
        p_value = 1.0
    else:
        k = min(n01, n10)
        total = 2.0 ** n
        tail = sum(math.comb(n, i) for i in range(0, k + 1))
        p_value = min(1.0, 2.0 * tail / total)
    return {
        "n01": n01,
        "n10": n10,
        "n_pairs": n_pairs,
        "p_value": p_value,
    }


def load_agentic_results(path: str) -> list[AgenticRunRecord]:
    if not os.path.exists(path):
        return []
    out: list[AgenticRunRecord] = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("protocol_version") != AGENTIC_PROTOCOL_VERSION:
                continue
            out.append(AgenticRunRecord.from_dict(row))
    return out


def write_agentic_outputs(
    records: Sequence[AgenticRunRecord],
    *,
    out_dir: str,
    jsonl_name: str = "runs.jsonl",
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, jsonl_name)
    with open(jsonl_path, "w") as f:
        for record in records:
            f.write(json.dumps(_jsonable(record.to_dict()), ensure_ascii=True) + "\n")

    metrics = aggregate_agentic_results(records)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(_jsonable(metrics), f, indent=2, ensure_ascii=True)
    return metrics


def aggregate_agentic_results(records: Sequence[AgenticRunRecord]) -> dict:
    by_condition: dict[str, list[AgenticRunRecord]] = defaultdict(list)
    by_benchmark: dict[str, dict[str, list[AgenticRunRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        by_condition[record.condition].append(record)
        by_benchmark[record.benchmark][record.condition].append(record)

    metrics: dict = {
        "protocol_version": AGENTIC_PROTOCOL_VERSION,
        "n_records": len(records),
    }
    for condition in sorted(by_condition):
        metrics[condition] = _metrics_row(by_condition[condition])
    metrics["paired_delta_preserve_vs_visible"] = _paired_delta(
        by_condition.get(PRESERVE_THINKING, []),
        by_condition.get(VISIBLE_HISTORY, []),
    )

    metrics["by_benchmark"] = {}
    for benchmark, grouped in sorted(by_benchmark.items()):
        bench = {}
        for condition in sorted(grouped):
            bench[condition] = _metrics_row(grouped[condition])
        bench["paired_delta_preserve_vs_visible"] = _paired_delta(
            grouped.get(PRESERVE_THINKING, []),
            grouped.get(VISIBLE_HISTORY, []),
        )
        metrics["by_benchmark"][benchmark] = bench
    return metrics


def print_agentic_summary(metrics: Mapping) -> None:
    print("\n=== Agentic Preserve Thinking metrics ===")
    for condition in (VISIBLE_HISTORY, PRESERVE_THINKING):
        row = metrics.get(condition)
        if not isinstance(row, Mapping):
            continue
        print(
            f"{condition:18s} "
            f"score={_fmt(row.get('mean_score'))} "
            f"success={_fmt(row.get('success_rate'))} "
            f"tokens={_fmt(row.get('mean_total_tokens'))} "
            f"turns={_fmt(row.get('mean_turn_count'))} "
            f"invalid={_fmt(row.get('mean_invalid_actions'))} "
            f"loops={_fmt(row.get('loop_rate'))} "
            f"pt_eff={_fmt(row.get('pt_effective_rate'))}"
        )
    if isinstance(metrics.get("by_benchmark"), Mapping):
        print("\n=== By benchmark ===")
        for benchmark, rows in metrics["by_benchmark"].items():
            parts = []
            for condition in (VISIBLE_HISTORY, PRESERVE_THINKING):
                row = rows.get(condition, {}) if isinstance(rows, Mapping) else {}
                if row:
                    parts.append(f"{condition}={_fmt(row.get('mean_score'))}")
            print(f"{benchmark:24s} " + " ".join(parts))


def _metrics_row(records: Sequence[AgenticRunRecord]) -> dict:
    successes = [1.0 if r.success is True else 0.0 for r in records if r.success is not None]
    scores = [r.score for r in records]
    official_scores = [
        float(r.official_score)
        for r in records
        if r.official_score is not None and _is_finite(r.official_score)
    ]
    totals = [r.total_tokens for r in records]
    prompt = [r.prompt_tokens for r in records]
    completion = [r.completion_tokens for r in records]
    reasoning = [r.prompt_reasoning_tokens for r in records]
    score_per_1k = [
        (float(r.score) / max(1, r.total_tokens)) * 1000.0
        for r in records
        if _is_finite(r.score)
    ]
    pt_eff = [
        float(r.pt_effective_rate)
        for r in records
        if r.pt_effective_rate is not None and _is_finite(r.pt_effective_rate)
    ]
    return {
        "n_runs": len(records),
        "n_completed_runs": len([r for r in records if not r.error_type]),
        "success_rate": _mean(successes),
        "mean_score": _mean(scores),
        "mean_official_score": _mean(official_scores),
        "mean_total_tokens": _mean(totals),
        "mean_prompt_tokens": _mean(prompt),
        "mean_completion_tokens": _mean(completion),
        "mean_prompt_reasoning_tokens": _mean(reasoning),
        "mean_score_per_1k_tokens": _mean(score_per_1k),
        "mean_steps": _mean([r.steps for r in records]),
        "mean_turn_count": _mean([r.turn_count for r in records]),
        "mean_invalid_actions": _mean([r.invalid_action_count for r in records]),
        "mean_repeated_actions": _mean([r.repeated_action_count for r in records]),
        "timeout_rate": _mean([1.0 if r.timeout else 0.0 for r in records]),
        "loop_rate": _mean([1.0 if r.loop_detected else 0.0 for r in records]),
        "error_rate": _mean([1.0 if r.error_type else 0.0 for r in records]),
        "pt_effective_rate": _mean(pt_eff),
        "reasoning_leak_rate": _mean([
            1.0 if any(int(getattr(log, "prompt_reasoning_leak_messages", 0) or 0) > 0 for log in r.logs) else 0.0
            for r in records
        ]),
        "error_type_counts": _counts(r.error_type for r in records if r.error_type),
    }


def _paired_delta(
    preserve: Sequence[AgenticRunRecord],
    visible: Sequence[AgenticRunRecord],
) -> dict:
    visible_by_key = {r.paired_key(): r for r in visible}
    pairs = [(p, visible_by_key[p.paired_key()]) for p in preserve if p.paired_key() in visible_by_key]
    return {
        "n_pairs": len(pairs),
        "mean_score_delta": _mean([p.score - v.score for p, v in pairs]),
        "mean_success_delta": _mean([
            (1.0 if p.success is True else 0.0) - (1.0 if v.success is True else 0.0)
            for p, v in pairs
            if p.success is not None and v.success is not None
        ]),
        "mean_total_token_delta": _mean([p.total_tokens - v.total_tokens for p, v in pairs]),
        "mean_prompt_token_delta": _mean([p.prompt_tokens - v.prompt_tokens for p, v in pairs]),
        "mean_completion_token_delta": _mean([
            p.completion_tokens - v.completion_tokens for p, v in pairs
        ]),
        "mean_turn_delta": _mean([p.turn_count - v.turn_count for p, v in pairs]),
        "same_first_turn_trace_rate": _mean([
            1.0 if (p.first_turn_trace_hash and p.first_turn_trace_hash == v.first_turn_trace_hash) else 0.0
            for p, v in pairs
        ]),
        "mcnemar": mcnemar_exact(pairs),
    }


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if _is_finite(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def _is_finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _fmt(value) -> str:
    if value is None:
        return "NA"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not math.isfinite(v):
        return "NA"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.2f}"
