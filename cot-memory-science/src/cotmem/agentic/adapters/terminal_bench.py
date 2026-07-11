"""Terminal-Bench 2.0 adapter.

The first integration keeps Terminal-Bench as an external official harness. We
parse its official ``results.json`` shape and optionally launch the CLI. If the
local machine lacks Docker/Python deps, the common harness records explicit
blocked rows instead of pretending a result exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from ..schema import (
    PRESERVE_THINKING,
    AgenticRunRecord,
    AgenticTurnLog,
    blocked_record,
)


TERMINAL_BENCHMARK = "terminal_bench"
DEFAULT_UPSTREAM_PATH = (
    Path(__file__).resolve().parents[4] / "data" / "terminal_bench" / "upstream_local"
)


def run_terminal_bench_agentic(
    *,
    cfg: dict,
    out_dir: str,
    model_call,
    token_counter,
    dry_run: bool,
    seeds: Sequence[int],
    conditions: Sequence[str],
    limit: int | None = None,
) -> list[AgenticRunRecord]:
    del model_call, token_counter
    data_cfg = _family_data(cfg, TERMINAL_BENCHMARK)
    model_id, backend = _model_id_backend(cfg)
    n_tasks = int(data_cfg.get("n_tasks", 1))
    if limit is not None:
        n_tasks = min(n_tasks, int(limit))
    task_ids = data_cfg.get("task_ids") or [f"dry_run_{i}" for i in range(n_tasks)]

    if dry_run or backend == "fake":
        return _fake_terminal_records(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            task_ids=task_ids[:n_tasks],
        )

    if not bool(data_cfg.get("run_cli", False)):
        return _blocked_terminal(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            task_ids=task_ids[:n_tasks],
            error_type="terminal_bench_cli_disabled",
            error_message=(
                "Set data.terminal_bench.run_cli=true after installing Terminal-Bench "
                "and confirming Docker is available. This adapter already parses "
                "official results.json."
            ),
        )

    upstream = Path(data_cfg.get("path") or data_cfg.get("upstream_path") or DEFAULT_UPSTREAM_PATH).resolve()
    if not (upstream / "terminal_bench").is_dir():
        return _blocked_terminal(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            task_ids=task_ids[:n_tasks],
            error_type="missing_upstream",
            error_message=f"No encontre Terminal-Bench en {upstream}.",
        )

    records: list[AgenticRunRecord] = []
    for seed in seeds:
        for condition in conditions:
            run_id = f"cotmem-{condition}-seed-{seed}"
            run_dir = Path(out_dir) / "terminal_bench" / condition
            cmd = build_terminal_bench_command(
                data_cfg=data_cfg,
                upstream=upstream,
                output_path=run_dir,
                run_id=run_id,
                task_ids=task_ids[:n_tasks],
                condition=condition,
                model_id=model_id,
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{upstream}:{env.get('PYTHONPATH', '')}"
            env["COTMEM_PT_CONDITION"] = condition
            try:
                completed = subprocess.run(
                    cmd,
                    cwd=upstream,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=int(data_cfg.get("timeout_seconds", 1800)),
                    check=False,
                )
                results_path = run_dir / run_id / "results.json"
                if results_path.exists():
                    parsed = parse_terminal_bench_results(
                        results_path,
                        condition=condition,
                        seed=int(seed),
                        model_id=model_id,
                        backend=backend,
                    )
                    records.extend(parsed)
                else:
                    records.extend(
                        _blocked_terminal(
                            seeds=[seed],
                            conditions=[condition],
                            model_id=model_id,
                            backend=backend,
                            task_ids=task_ids[:n_tasks],
                            error_type="terminal_bench_no_results",
                            error_message=(completed.stderr or completed.stdout or "No results.json written.")[-4000:],
                        )
                    )
            except Exception as exc:
                records.extend(
                    _blocked_terminal(
                        seeds=[seed],
                        conditions=[condition],
                        model_id=model_id,
                        backend=backend,
                        task_ids=task_ids[:n_tasks],
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                )
    return records


def build_terminal_bench_command(
    *,
    data_cfg: dict,
    upstream: Path,
    output_path: Path,
    run_id: str,
    task_ids: Sequence[str],
    condition: str,
    model_id: str,
) -> list[str]:
    python = str(data_cfg.get("python") or sys.executable)
    agent = str(data_cfg.get("agent", "terminus"))
    dataset_path = data_cfg.get("dataset_path")
    dataset = data_cfg.get("dataset")
    cmd = [
        python,
        "-m",
        "terminal_bench.cli.tb.main",
        "run",
        "--output-path",
        str(output_path),
        "--run-id",
        run_id,
        "--agent",
        agent,
        "--model",
        str(data_cfg.get("model_name") or model_id),
        "--n-concurrent",
        str(int(data_cfg.get("n_concurrent", 1))),
        "--n-attempts",
        str(int(data_cfg.get("n_attempts", 1))),
        "--global-agent-timeout-sec",
        str(float(data_cfg.get("agent_timeout_seconds", 300))),
        "--global-test-timeout-sec",
        str(float(data_cfg.get("test_timeout_seconds", 120))),
    ]
    if dataset_path:
        cmd.extend(["--dataset-path", str((upstream / dataset_path).resolve() if not Path(str(dataset_path)).is_absolute() else dataset_path)])
    elif dataset:
        cmd.extend(["--dataset", str(dataset)])
    else:
        cmd.extend(["--dataset-path", str(upstream / "tasks")])
    for task_id in task_ids:
        cmd.extend(["--task-id", str(task_id)])
    for item in data_cfg.get("agent_kwargs", []) or []:
        cmd.extend(["--agent-kwarg", str(item)])
    cmd.extend(["--agent-kwarg", f"pt_condition={condition}"])
    return cmd


def parse_terminal_bench_results(
    path: str | Path,
    *,
    condition: str,
    seed: int,
    model_id: str,
    backend: str,
) -> list[AgenticRunRecord]:
    path = Path(path)
    data = json.loads(path.read_text())
    rows = data.get("results", [])
    records: list[AgenticRunRecord] = []
    for row in rows:
        task_id = str(row.get("task_id", "unknown"))
        input_tokens = int(row.get("total_input_tokens") or 0)
        output_tokens = int(row.get("total_output_tokens") or 0)
        resolved = row.get("is_resolved")
        failure_mode = row.get("failure_mode")
        logs = [
            AgenticTurnLog(
                turn_idx=0,
                action_type="terminal_session",
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                terminal_reason="success" if resolved else str(failure_mode or "unresolved"),
            )
        ]
        records.append(
            AgenticRunRecord(
                benchmark=TERMINAL_BENCHMARK,
                task_id=f"terminal-bench/{task_id}",
                condition=condition,
                seed=int(seed),
                model_id=model_id,
                backend=backend,
                success=bool(resolved) if resolved is not None else None,
                score=1.0 if resolved else 0.0,
                official_score=1.0 if resolved else 0.0,
                steps=1,
                turn_count=1,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                prompt_reasoning_tokens=0,
                timeout=str(failure_mode or "").lower() == "timeout",
                error_type=None if resolved is not None else "terminal_bench_unset",
                trace_hash=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
                first_turn_trace_hash=None,
                artifacts={"results_path": str(path)},
                meta={
                    "failure_mode": failure_mode,
                    "parser_results": row.get("parser_results"),
                    "recording_path": row.get("recording_path"),
                    "pt_supported": False,
                    "pt_support_note": (
                        "External CLI mode does not yet guarantee reasoning_content "
                        "preservation inside the official Terminal-Bench agent."
                    ),
                },
                logs=logs,
            )
        )
    return records


def _fake_terminal_records(
    *,
    seeds: Sequence[int],
    conditions: Sequence[str],
    model_id: str,
    backend: str,
    task_ids: Sequence[str],
) -> list[AgenticRunRecord]:
    records: list[AgenticRunRecord] = []
    for seed in seeds:
        for task_id in task_ids:
            trace = hashlib.sha256(f"terminal|{task_id}|{seed}|first".encode()).hexdigest()
            for condition in conditions:
                pt = condition == PRESERVE_THINKING
                logs = [
                    AgenticTurnLog(
                        turn_idx=0,
                        action_type="terminal_session",
                        prompt_tokens=420 + (48 if pt else 0),
                        completion_tokens=110,
                        prompt_reasoning_tokens=48 if pt else 0,
                        prompt_reasoning_expected_messages=1 if pt else 0,
                        prompt_contains_preserved_reasoning=pt,
                        terminal_reason="success",
                    )
                ]
                records.append(
                    AgenticRunRecord(
                        benchmark=TERMINAL_BENCHMARK,
                        task_id=f"terminal-bench/{task_id}",
                        condition=condition,
                        seed=int(seed),
                        model_id=model_id,
                        backend=backend,
                        success=True,
                        score=1.0,
                        official_score=1.0,
                        steps=1,
                        turn_count=1,
                        prompt_tokens=sum(log.prompt_tokens for log in logs),
                        completion_tokens=sum(log.completion_tokens for log in logs),
                        prompt_reasoning_tokens=sum(log.prompt_reasoning_tokens for log in logs),
                        pt_effective_rate=1.0 if pt else None,
                        trace_hash=trace,
                        first_turn_trace_hash=trace,
                        meta={"dry_run": True, "pt_supported": True},
                        logs=logs,
                    )
                )
    return records


def _blocked_terminal(
    *,
    seeds: Sequence[int],
    conditions: Sequence[str],
    model_id: str,
    backend: str,
    task_ids: Sequence[str],
    error_type: str,
    error_message: str,
) -> list[AgenticRunRecord]:
    return [
        blocked_record(
            benchmark=TERMINAL_BENCHMARK,
            task_id=f"terminal-bench/{task_id}",
            condition=condition,
            seed=int(seed),
            model_id=model_id,
            backend=backend,
            error_type=error_type,
            error_message=error_message,
            meta={"pt_supported": False},
        )
        for seed in seeds
        for task_id in task_ids
        for condition in conditions
    ]


def _family_data(cfg: dict, family: str) -> dict:
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    if isinstance(data, dict) and isinstance(data.get(family), dict):
        return data[family]
    return data if isinstance(data, dict) else {}


def _model_id_backend(cfg: dict) -> tuple[str, str]:
    model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    return str(model.get("path") or model.get("name") or "unknown"), str(model.get("backend") or "unknown")
