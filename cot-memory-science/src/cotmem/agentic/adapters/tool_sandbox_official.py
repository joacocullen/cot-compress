"""Agentic-harness wrapper around the official ToolSandbox PT adapter."""

from __future__ import annotations

import traceback
from typing import Any, Iterable, Sequence

from ...preserve_thinking import (
    PreserveRunConfig,
    freeze_preserve_tool_sandbox_official_trace,
    load_tool_sandbox_official,
    run_preserve_tool_sandbox_official,
)
from ...tasks.tool_sandbox_official import (
    OFFICIAL_SUCCESS_THRESHOLD,
    TOOL_SANDBOX_OFFICIAL_BENCHMARK,
)
from ..schema import (
    VISIBLE_HISTORY,
    AgenticRunRecord,
    AgenticTurnLog,
    blocked_record,
)


def run_tool_sandbox_official_agentic(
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
    del dry_run  # ToolSandbox already uses the shared fake model when dry-run is active.
    data_cfg = _family_data(cfg, TOOL_SANDBOX_OFFICIAL_BENCHMARK)
    model_id, backend = _model_id_backend(cfg)
    try:
        tasks = load_tool_sandbox_official(
            n=data_cfg.get("n_tasks", data_cfg.get("n_scenarios", 10)),
            path=data_cfg.get("path") or data_cfg.get("upstream_path"),
            scenario_names=data_cfg.get("scenario_names"),
            test_mode=bool(data_cfg.get("test_mode", False)),
            categories=data_cfg.get("categories"),
            exclude_external_api=bool(data_cfg.get("exclude_external_api", True)),
            preferred_tool_backend=data_cfg.get("preferred_tool_backend", "DEFAULT"),
            sample_seed=data_cfg.get("sample_seed", _get(cfg, "tasks", "sample_seed", default=None)),
        )
    except Exception as exc:
        return _blocked_for_all(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    if limit is not None:
        tasks = tasks[: int(limit)]

    records: list[AgenticRunRecord] = []
    max_turns = int(_get(cfg, "max_turns", default=30))
    chat_template_kwargs = _get(cfg, "model", "chat_template_kwargs", default={}) or {}
    system_prompt = _get(cfg, "model", "system_prompt", default="") or ""
    for seed in seeds:
        for task in tasks:
            base_config = PreserveRunConfig(
                condition=VISIBLE_HISTORY,
                model_call=model_call,
                token_counter=token_counter,
                system_prompt=system_prompt,
                seed=int(seed),
                chat_template_kwargs=chat_template_kwargs,
            )
            try:
                base_trace = freeze_preserve_tool_sandbox_official_trace(task, base_config)
            except Exception as exc:
                tb = traceback.format_exc(limit=6)
                records.extend(
                    blocked_record(
                        benchmark=TOOL_SANDBOX_OFFICIAL_BENCHMARK,
                        task_id=task.task_id,
                        condition=condition,
                        seed=int(seed),
                        model_id=model_id,
                        backend=backend,
                        error_type=type(exc).__name__,
                        error_message=f"{exc}\n{tb}",
                        scenario=task.name,
                        meta={"categories": list(getattr(task, "categories", []))},
                    )
                    for condition in conditions
                )
                continue

            for condition in conditions:
                run_config = PreserveRunConfig(
                    condition=condition,
                    model_call=model_call,
                    token_counter=token_counter,
                    system_prompt=system_prompt,
                    seed=int(seed),
                    chat_template_kwargs=chat_template_kwargs,
                )
                try:
                    result = run_preserve_tool_sandbox_official(
                        task,
                        run_config,
                        base_trace=base_trace,
                        output_dir=out_dir,
                        max_messages=max_turns,
                    )
                    records.append(
                        preserve_result_to_agentic(
                            result,
                            model_id=model_id,
                            backend=backend,
                            scenario=task.name,
                        )
                    )
                except Exception as exc:
                    records.append(
                        blocked_record(
                            benchmark=TOOL_SANDBOX_OFFICIAL_BENCHMARK,
                            task_id=task.task_id,
                            condition=condition,
                            seed=int(seed),
                            model_id=model_id,
                            backend=backend,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            scenario=task.name,
                            meta={"categories": list(getattr(task, "categories", []))},
                        )
                    )
    return records


def preserve_result_to_agentic(result, *, model_id: str, backend: str, scenario: str | None = None) -> AgenticRunRecord:
    metrics = result.meta.get("official_metrics") or {}
    similarity = _float(metrics.get("similarity"), default=None)
    score = similarity if similarity is not None else _final_score(result)
    success = None
    if not result.meta.get("exit_reason") == "exception":
        success = bool(score >= OFFICIAL_SUCCESS_THRESHOLD)
    logs = [_log_to_agentic(log) for log in result.logs]
    expected = [
        log
        for log in logs
        if int(log.prompt_reasoning_expected_messages or 0) > 0
    ]
    pt_effective = (
        sum(1.0 if log.prompt_contains_preserved_reasoning else 0.0 for log in expected)
        / len(expected)
        if expected
        else None
    )
    timeout = result.meta.get("exit_reason") == "timeout"
    invalid_count = sum(1 for log in logs if log.invalid_action)
    repeated_count = sum(1 for log in logs if log.repeated_action)
    return AgenticRunRecord(
        benchmark=TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        task_id=result.task_id,
        condition=result.meta["condition"],
        seed=int(result.meta["seed"]),
        model_id=model_id,
        backend=backend,
        success=success,
        score=float(score or 0.0),
        official_score=similarity,
        steps=len(logs),
        turn_count=int(metrics.get("turn_count", len(logs)) or len(logs)),
        prompt_tokens=sum(log.prompt_tokens for log in logs),
        completion_tokens=sum(log.completion_tokens for log in logs),
        prompt_reasoning_tokens=sum(log.prompt_reasoning_tokens for log in logs),
        pt_effective_rate=pt_effective,
        invalid_action_count=invalid_count,
        repeated_action_count=repeated_count,
        timeout=timeout,
        loop_detected=bool(repeated_count and timeout),
        error_type=metrics.get("exception_type"),
        error_message=metrics.get("traceback"),
        trace_hash=result.meta.get("trace_hash"),
        first_turn_trace_hash=result.meta.get("trace_hash"),
        scenario=scenario or metrics.get("name"),
        artifacts=result.meta.get("artifacts") or {},
        meta={
            "official_metrics": metrics,
            "categories": result.meta.get("categories", []),
            "exit_reason": result.meta.get("exit_reason"),
        },
        logs=logs,
    )


def _log_to_agentic(log) -> AgenticTurnLog:
    return AgenticTurnLog(
        turn_idx=int(getattr(log, "turn_idx", 0)),
        action_type=getattr(log, "action_type", "unknown") or "unknown",
        prompt_tokens=int(getattr(log, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(log, "completion_tokens", 0) or 0),
        prompt_reasoning_tokens=int(getattr(log, "prompt_reasoning_tokens", 0) or 0),
        raw_cot_tokens=int(getattr(log, "raw_cot_tokens", 0) or 0),
        invalid_action=bool(getattr(log, "invalid_action", False)),
        repeated_action=bool(getattr(log, "repeated_tool", False)),
        terminal_reason=getattr(log, "terminal_reason", "not_terminal"),
        prompt_contains_preserved_reasoning=bool(
            getattr(log, "prompt_contains_preserved_reasoning", False)
        ),
        prompt_reasoning_expected_messages=int(
            getattr(log, "prompt_reasoning_expected_messages", 0) or 0
        ),
        prompt_reasoning_leak_messages=int(
            getattr(log, "prompt_reasoning_leak_messages", 0) or 0
        ),
        content=getattr(log, "answer", "") or "",
    )


def _blocked_for_all(
    *,
    seeds: Iterable[int],
    conditions: Sequence[str],
    model_id: str,
    backend: str,
    error_type: str,
    error_message: str,
) -> list[AgenticRunRecord]:
    return [
        blocked_record(
            benchmark=TOOL_SANDBOX_OFFICIAL_BENCHMARK,
            task_id="tool-sandbox-official/load",
            condition=condition,
            seed=int(seed),
            model_id=model_id,
            backend=backend,
            error_type=error_type,
            error_message=error_message,
        )
        for seed in seeds
        for condition in conditions
    ]


def _family_data(cfg: dict, family: str) -> dict:
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    if isinstance(data, dict) and isinstance(data.get(family), dict):
        return data[family]
    return data if isinstance(data, dict) else {}


def _get(cfg: dict, *keys, default=None):
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _model_id_backend(cfg: dict) -> tuple[str, str]:
    model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    return str(model.get("path") or model.get("name") or "unknown"), str(model.get("backend") or "unknown")


def _float(value, *, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _final_score(result) -> float:
    if not result.logs:
        return 0.0
    return 1.0 if getattr(result.logs[-1], "correct", False) is True else 0.0
