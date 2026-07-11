"""Regression tests for the preregistered Pro statistical policy."""

from __future__ import annotations

import pytest

from cotmem.pro.catalog import VALIDATED_MODEL_PROFILE, build_cells, get_catalog
from cotmem.pro.metrics import aggregate_pro_metrics, paired_cluster_bootstrap
from cotmem.pro.schema import CellResult, ExperimentManifest, FidelityCheck


def _manifest(*, tasks=("task-a",), seeds=(0,), benchmarks=("mtr_bench",)):
    return ExperimentManifest(
        run_id="run_stats_policy",
        experiment_name="Statistical policy",
        created_at="2026-07-11T00:00:00Z",
        model=dict(VALIDATED_MODEL_PROFILE),
        runtime={"backend": "llama.cpp"},
        benchmarks=tuple(benchmarks),
        task_ids={benchmark: tuple(tasks) for benchmark in benchmarks},
        strategies=("answer_only", "full_cot"),
        seeds=tuple(seeds),
        upstream_commits={
            benchmark: next(
                row["upstream_commit"]
                for row in get_catalog()["benchmarks"]
                if row["benchmark_id"] == benchmark
            )
            for benchmark in benchmarks
        },
    )


def _result(cell, *, score, success, status="ok", trace="frozen-turn"):
    expected_reasoning = cell.strategy == "full_cot"
    return CellResult(
        run_id=cell.run_id,
        cell_id=cell.cell_id,
        group_id=cell.group_id,
        benchmark=cell.benchmark,
        task_id=cell.task_id,
        strategy=cell.strategy,
        seed=cell.seed,
        status=status,
        fidelity=FidelityCheck(
            template_verified=True,
            first_turn_match=True,
            reasoning_leak=False,
            expected_reasoning=expected_reasoning,
            observed_reasoning=expected_reasoning,
            first_turn_trace_hash=trace,
        ),
        score=score if status == "ok" else None,
        official_score=score if status == "ok" else None,
        success=success if status == "ok" else None,
        wall_time_ms=10,
    )


def _by_key(manifest):
    return {
        (cell.benchmark, cell.task_id, cell.seed, cell.strategy): cell
        for cell in build_cells(manifest)
    }


def test_headline_excludes_entire_incomplete_pair_and_never_uses_error_as_zero():
    manifest = _manifest(tasks=("task-a", "task-b"))
    cells = _by_key(manifest)
    rows = [
        _result(
            cells[("mtr_bench", "task-a", 0, "answer_only")], score=0.2, success=False
        ),
        _result(cells[("mtr_bench", "task-a", 0, "full_cot")], score=0.8, success=True),
        _result(
            cells[("mtr_bench", "task-b", 0, "answer_only")], score=0.0, success=False
        ),
        _result(
            cells[("mtr_bench", "task-b", 0, "full_cot")],
            score=None,
            success=None,
            status="error",
        ),
    ]

    metrics = aggregate_pro_metrics(rows, bootstrap_iterations=200, primary_seed=0)
    benchmark = metrics["by_benchmark"]["mtr_bench"]
    baseline = benchmark["strategies"]["answer_only"]
    comparison = benchmark["comparisons_vs_baseline"]["full_cot"]

    assert baseline["n_fidelity_valid"] == 2
    assert baseline["n_analysis_valid"] == 1
    assert baseline["mean_score"] == 0.2
    assert comparison["n_expected_pairs"] == 2
    assert comparison["n_valid_pairs"] == 1
    assert comparison["deltas"]["score"]["estimate"] == pytest.approx(0.6)
    assert comparison["excluded_reason_counts"] == {"non_ok": 1}
    assert metrics["interpretation_gate"]["label"] == "diagnostic_only"


def test_expected_manifest_groups_keep_partial_snapshot_provisional():
    manifest = _manifest(tasks=("task-a", "task-b"))
    cells = _by_key(manifest)
    rows = [
        _result(
            cells[("mtr_bench", "task-a", 0, "answer_only")],
            score=0.2,
            success=False,
        ),
        _result(
            cells[("mtr_bench", "task-a", 0, "full_cot")],
            score=0.8,
            success=True,
        ),
    ]

    metrics = aggregate_pro_metrics(
        rows,
        bootstrap_iterations=200,
        primary_seed=0,
        expected_strategies=manifest.strategies,
        expected_group_keys={"mtr_bench": (("task-a", 0), ("task-b", 0))},
    )
    comparison = metrics["by_benchmark"]["mtr_bench"]["comparisons_vs_baseline"][
        "full_cot"
    ]

    assert comparison["n_expected_pairs"] == 2
    assert comparison["n_valid_pairs"] == 1
    assert comparison["paired_coverage"] == 0.5
    assert comparison["excluded_reason_counts"] == {"missing_arm": 1}
    assert metrics["interpretation_gate"]["label"] == "diagnostic_only"


def test_cluster_bootstrap_weights_tasks_not_seed_rows_and_is_deterministic():
    manifest = _manifest(tasks=("task-a", "task-b"), seeds=(0, 1, 2))
    cells = _by_key(manifest)
    pairs = []
    for seed in (0, 1, 2):
        pairs.append(
            (
                _result(
                    cells[("mtr_bench", "task-a", seed, "full_cot")],
                    score=1.0,
                    success=True,
                ),
                _result(
                    cells[("mtr_bench", "task-a", seed, "answer_only")],
                    score=0.0,
                    success=False,
                ),
            )
        )
    pairs.append(
        (
            _result(
                cells[("mtr_bench", "task-b", 0, "full_cot")], score=0.0, success=False
            ),
            _result(
                cells[("mtr_bench", "task-b", 0, "answer_only")],
                score=1.0,
                success=True,
            ),
        )
    )

    first = paired_cluster_bootstrap(pairs, lambda row: row.score, iterations=400)
    second = paired_cluster_bootstrap(pairs, lambda row: row.score, iterations=400)

    assert first == second
    assert first["estimate"] == 0.0  # row-weighting would incorrectly produce +0.5
    assert first["n_tasks"] == 2
    assert first["n_pairs"] == 4


def test_mcnemar_uses_preregistered_seed_and_reports_each_extra_seed_separately():
    manifest = _manifest(tasks=("task-a", "task-b"), seeds=(9, 2))
    cells = _by_key(manifest)
    rows = []
    for task in ("task-a", "task-b"):
        rows.extend(
            [
                _result(
                    cells[("mtr_bench", task, 9, "answer_only")], score=0, success=False
                ),
                _result(
                    cells[("mtr_bench", task, 9, "full_cot")], score=1, success=True
                ),
                _result(
                    cells[("mtr_bench", task, 2, "answer_only")], score=1, success=True
                ),
                _result(
                    cells[("mtr_bench", task, 2, "full_cot")], score=0, success=False
                ),
            ]
        )

    comparison = aggregate_pro_metrics(
        rows,
        bootstrap_iterations=200,
        primary_seed=manifest.seeds[0],
    )["by_benchmark"]["mtr_bench"]["comparisons_vs_baseline"]["full_cot"]

    assert comparison["mcnemar"]["primary_seed"] == 9
    assert comparison["mcnemar"]["arm_only_success"] == 2
    assert comparison["mcnemar"]["baseline_only_success"] == 0
    assert comparison["mcnemar_additional_seed_sensitivity"] == {
        "2": {
            "n_pairs": 2,
            "arm_only_success": 0,
            "baseline_only_success": 2,
            "n_discordant": 2,
            "p_value": 0.5,
            "seed": 2,
        }
    }
    assert "mcnemar_all_seed_sensitivity" not in comparison


def test_scores_remain_separate_by_benchmark():
    manifest = _manifest(
        tasks=("task-a",),
        benchmarks=("mtr_bench", "tau2_bench"),
    )
    cells = _by_key(manifest)
    rows = []
    for strategy in ("answer_only", "full_cot"):
        rows.append(
            _result(
                cells[("mtr_bench", "task-a", 0, strategy)],
                score=1.0,
                success=True,
            )
        )
        rows.append(
            _result(
                cells[("tau2_bench", "task-a", 0, strategy)],
                score=100.0,
                success=True,
            )
        )

    metrics = aggregate_pro_metrics(rows, bootstrap_iterations=200, primary_seed=0)

    assert "mean_score" not in metrics
    assert (
        metrics["by_benchmark"]["mtr_bench"]["strategies"]["answer_only"]["mean_score"]
        == 1.0
    )
    assert (
        metrics["by_benchmark"]["tau2_bench"]["strategies"]["answer_only"]["mean_score"]
        == 100.0
    )
