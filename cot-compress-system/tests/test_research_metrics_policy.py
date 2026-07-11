"""Contract tests for the live control-plane statistical aggregation."""

from __future__ import annotations

import pytest

from cotcompress.research.metrics import aggregate_run


STRATEGIES = ("answer_only", "full_cot")


def _run(*, seeds=(0,), state="completed", pricing=None):
    return {
        "id": "run-policy",
        "state": state,
        "manifest_json": {
            "experiment": {
                "baseline": "answer_only",
                "execution_mode": "real",
                "seeds": list(seeds),
                "strategies": [{"id": strategy} for strategy in STRATEGIES],
                "pricing": pricing,
            }
        },
    }


def _cell(
    *,
    benchmark="mtr_bench",
    task="task-a",
    seed=0,
    strategy="answer_only",
    score=1.0,
    success=True,
    status="ok",
):
    group_id = f"{benchmark}:{task}:{seed}"
    return {
        "id": f"{group_id}:{strategy}",
        "group_id": group_id,
        "benchmark": benchmark,
        "task_id": task,
        "strategy_id": strategy,
        "seed": seed,
        "state": status,
        "summary_json": {
            "status": status,
            "benchmark": benchmark,
            "task_id": task,
            "strategy_id": strategy,
            "seed": seed,
            "score": score if status == "ok" else None,
            "official_score": score if status == "ok" else None,
            "success": success if status == "ok" else None,
            "fidelity_pass": True,
            "scientific_evidence": True,
            "first_turn_trace_hash": f"trace:{group_id}",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "cache_n": 4,
            "prompt_n": 6,
            "latency_ms": 100,
        },
    }


def test_live_headline_excludes_incomplete_groups_instead_of_imputing_error_zero():
    cells = [
        _cell(task="task-a", strategy="answer_only", score=0.2, success=False),
        _cell(task="task-a", strategy="full_cot", score=0.8, success=True),
        _cell(task="task-b", strategy="answer_only", score=0.0, success=False),
        _cell(
            task="task-b", strategy="full_cot", status="error", score=None, success=None
        ),
    ]

    metrics = aggregate_run(_run(), cells)
    benchmark = metrics["by_benchmark"]["mtr_bench"]
    baseline = benchmark["by_strategy"]["answer_only"]
    comparison = benchmark["paired_vs_baseline"]["full_cot"]

    assert baseline["n_fidelity_valid"] == 2
    assert baseline["n"] == 1
    assert baseline["mean_score"] == 0.2
    assert comparison["n_expected_pairs"] == 2
    assert comparison["n_pairs"] == 1
    assert comparison["mean_score_delta"] == pytest.approx(0.6)
    assert comparison["paired_coverage"] == 0.5
    assert metrics["n_ok"] == 2
    assert metrics["gate"]["status"] == "diagnostic"
    assert any("no se imputan" in reason for reason in metrics["gate"]["reasons"])


def test_live_null_score_stays_null_in_complete_pair():
    cells = [
        _cell(strategy="answer_only", score=None, success=True),
        _cell(strategy="full_cot", score=1.0, success=True),
    ]

    metrics = aggregate_run(_run(), cells)
    benchmark = metrics["by_benchmark"]["mtr_bench"]
    comparison = benchmark["paired_vs_baseline"]["full_cot"]

    assert benchmark["by_strategy"]["answer_only"]["mean_score"] is None
    assert comparison["mean_score_delta"] is None
    assert comparison["score_delta_ci95"] is None
    assert comparison["n_score_pairs"] == 0


def test_live_bootstrap_clusters_seeds_and_mcnemar_uses_first_preregistered_seed():
    cells = []
    for seed in (9, 2, 3):
        cells.extend(
            [
                _cell(
                    task="task-a",
                    seed=seed,
                    strategy="answer_only",
                    score=0,
                    success=False,
                ),
                _cell(
                    task="task-a", seed=seed, strategy="full_cot", score=1, success=True
                ),
            ]
        )
    cells.extend(
        [
            _cell(task="task-b", seed=9, strategy="answer_only", score=1, success=True),
            _cell(task="task-b", seed=9, strategy="full_cot", score=0, success=False),
        ]
    )
    for seed in (2, 3):
        cells.extend(
            [
                _cell(
                    task="task-b",
                    seed=seed,
                    strategy="answer_only",
                    score=1,
                    success=True,
                ),
                _cell(task="task-b", seed=seed, strategy="full_cot", status="error"),
            ]
        )

    comparison = aggregate_run(_run(seeds=(9, 2, 3)), cells)["by_benchmark"][
        "mtr_bench"
    ]["paired_vs_baseline"]["full_cot"]

    assert comparison["mean_score_delta"] == 0.0  # row weighting would be +0.5
    assert comparison["n_pairs"] == 4
    assert comparison["n_tasks"] == 2
    assert comparison["mcnemar"] == {
        "n_pairs": 2,
        "treatment_wins": 1,
        "baseline_wins": 1,
        "p_value": 1.0,
        "primary_seed": 9,
    }
    assert set(comparison["mcnemar_additional_seed_sensitivity"]) == {"2", "3"}
    assert comparison["mcnemar_additional_seed_sensitivity"]["2"]["treatment_wins"] == 1


def test_live_scores_are_never_averaged_across_benchmarks():
    cells = []
    for benchmark, score in (("mtr_bench", 1.0), ("tau2_bench", 100.0)):
        for strategy in STRATEGIES:
            cells.append(_cell(benchmark=benchmark, strategy=strategy, score=score))

    metrics = aggregate_run(_run(), cells)

    assert "mean_score" not in metrics
    assert (
        metrics["by_benchmark"]["mtr_bench"]["by_strategy"]["answer_only"]["mean_score"]
        == 1.0
    )
    assert (
        metrics["by_benchmark"]["tau2_bench"]["by_strategy"]["answer_only"][
            "mean_score"
        ]
        == 100.0
    )


def test_monetary_cost_exists_only_with_explicit_price_profile():
    cells = [_cell(strategy=strategy) for strategy in STRATEGIES]
    without_profile = aggregate_run(_run(), cells)
    assert without_profile["by_benchmark"]["mtr_bench"]["by_strategy"][
        "answer_only"
    ]["mean_monetary_cost"] is None

    profile = {
        "label": "Hipotético",
        "currency": "USD",
        "input_per_million": 2.0,
        "output_per_million": 4.0,
    }
    priced = aggregate_run(_run(pricing=profile), cells)
    row = priced["by_benchmark"]["mtr_bench"]["by_strategy"]["answer_only"]
    assert row["mean_monetary_cost"] == pytest.approx((10 * 2 + 2 * 4) / 1_000_000)
    assert priced["definitions"]["monetary_cost"]["profile"] == profile
