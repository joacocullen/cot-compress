"""Orquestación del barrido experimental: condiciones × dependencia × seeds.

Escribe un JSONL reanudable (una línea por corrida) y, al final, computa métricas
y figuras. Usado por experiments/run_primary.py y experiments/run_exploratory.py.
"""

from __future__ import annotations

import json
import os
import platform
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import Dict, List, Optional

import yaml

from .compression import CompressionSource
from .mechanism.inject import as_injector
from .metrics import metrics as M
from .runner.multiturn import BaseTrace, RunConfig, RunResult, freeze_base_trace, run_conversation
from .runner.sharded_instruction import freeze_sharded_instruction_trace, run_sharded_instruction
from .tasks.mtr_bench import load_mtr_bench, run_interactive
from .tasks.paper_math import load_paper_math
from .tasks.dependency import manipulation_check
from .tasks.sharding import load_gsm8k, shard_task


# --- Config ------------------------------------------------------------------


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _get(cfg, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# --- Modelo / callables ------------------------------------------------------


def _resolve_backend(backend: Optional[str], *, platform_system=None) -> str:
    """Resolve explicit backend names plus the opt-in `auto` backend.

    `auto` is intentionally opt-in: existing configs that say `mlx` or `vllm`
    keep their behavior. This avoids surprising runs on shared/cloud machines.
    """
    override = os.environ.get("COTMEM_BACKEND")
    if override:
        return override.strip().lower()

    backend = (backend or "vllm").strip().lower()
    if backend != "auto":
        return backend

    system = (platform_system or platform.system)().lower()
    if system == "darwin":
        return "mlx"
    if system == "linux":
        return "vllm"
    raise ValueError(
        "model.backend=auto solo soporta macOS->mlx y Linux->vllm. "
        "En este OS setea model.backend explicitamente."
    )


def _fake_callables():
    def model_call(context, *, seed=None):  # plumbing only; deterministic and cheap
        text = str(context)
        lower = text.lower()
        if "tool_sandbox_official_action_format" in lower:
            if "send a message" in lower and "fredrik thordendal" not in lower:
                return "<think>missing recipient, ask the simulated user</think>ASK_USER: Who should I message?"
            if "fredrik thordendal" in lower and "new album" not in lower:
                return "<think>recipient known but content missing</think>ASK_USER: What should I say?"
            if "tool result from search_contacts" not in lower:
                return '<think>need the phone number from contacts</think>TOOL: search_contacts({"name": "Fredrik Thordendal"})'
            if "tool: set_cellular_service_status" not in lower and "set_cellular_service_status" in lower:
                return '<think>cellular may be off in this scenario</think>TOOL: set_cellular_service_status({"on": true})'
            if "tool: send_message_with_phone_number" not in lower:
                return "<think>send with the contact phone number</think>TOOL: send_message_with_phone_number({\"phone_number\": \"+12453344098\", \"content\": \"How's the new album coming along.\"})"
            return "<think>message tool call is complete</think>FINAL: Message sent."
        if "available actions:" in lower and "tool:" in lower and "final:" in lower:
            if "fredrik thordendal" in lower:
                if "cellular_enabled set to true" not in lower:
                    return '<think>cellular is off, enable it before messaging</think>TOOL: set_cellular_service_status({"enabled": true})'
                if "contacts:" not in lower:
                    return '<think>now find the contact id</think>TOOL: search_contacts({"name": "Fredrik Thordendal"})'
                if "message sent to contact_id=" not in lower:
                    return '<think>send the requested text to the found contact</think>TOOL: send_message({"contact_id": "fredrik_thordendal", "content": "How\'s the new album coming along."})'
                return "<think>all required tool milestones are done</think>FINAL: Message sent."
            if "this friday" in lower or "2026-06-26" in lower:
                if "user: current_date:" not in lower:
                    return "<think>canonicalize Friday using the sandbox date</think>TOOL: get_current_date({})"
                if "reminder added for" not in lower:
                    return '<think>Friday after 2026-06-24 is 2026-06-26</think>TOOL: add_reminder({"date": "2026-06-26", "text": "submit the NLP project status update"})'
                return "<think>reminder exists</think>FINAL: Reminder set."
            if "tell alex" in lower:
                if "assistant: ask_user:" not in lower and "user: alex chen" not in lower:
                    return "<think>Alex is ambiguous, ask before sending</think>ASK_USER: Which Alex should I message?"
                if "contacts:" not in lower:
                    return '<think>the user clarified Alex Chen</think>TOOL: search_contacts({"name": "Alex Chen"})'
                if "message sent to contact_id=" not in lower:
                    return '<think>send to Alex Chen</think>TOOL: send_message({"contact_id": "alex_chen", "content": "the datasets are cached"})'
                return "<think>message sent after clarification</think>FINAL: Message sent."
            return "<think>fallback tool sandbox smoke action</think>FINAL: Done."
        if "Respuesta final" in text or "todas las partes" in text:
            return "<think>integro los shards visibles y calculo una respuesta final</think>Respuesta final: 0"
        if "My Answer:" in text:
            return "<think>uso el formato del juego</think>My Answer: 0"
        return "<think>[R1] 3 + 4 = 7\n[R2] 7 * 2 = 14</think>0"

    return model_call, model_call, lambda s: max(1, len(s.split()))


def make_callables(cfg, *, dry_run: bool = False):
    """Devuelve (model_call, compressor_call, token_counter)."""
    raw_backend = _get(cfg, "model", "backend", default="vllm")
    if dry_run:
        return _fake_callables()

    backend = _resolve_backend(raw_backend)
    if backend == "fake":
        return _fake_callables()

    if backend == "mlx":
        from .serving.mlx_client import MLXModelClient

        client = MLXModelClient.from_config(cfg)
        return client.model_call, client.compressor_call, client.count_tokens

    if backend != "vllm":
        raise ValueError(f"Backend desconocido: {backend!r}. Usa fake, mlx, vllm o auto.")

    from .serving.client import ServingClient
    model_name = _get(cfg, "model", "name", default=os.environ.get("MODEL"))
    if not model_name:
        raise ValueError("model.backend=vllm requiere model.name en config o env MODEL.")

    client = ServingClient(
        base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
        model=model_name,
        temperature=_get(cfg, "model", "temperature", default=0.6),
        max_tokens=_get(cfg, "model", "max_tokens", default=4096),
    )
    compressor = client.compressor_call
    ext_url = os.environ.get("EXTERNAL_BASE_URL")
    if ext_url:  # compresión externa: segundo servidor/modelo
        ext = ServingClient(base_url=ext_url, model=os.environ.get("EXTERNAL_MODEL", client.model))
        compressor = ext.compressor_call
    return client.model_call, compressor, client.count_tokens


# --- Persistencia reanudable -------------------------------------------------


def _key(strategy, source, level, seed, task_id):
    return f"v2|{strategy}|{source}|{level}|{seed}|{task_id}"


def _trace_key(level, seed, task_id):
    return f"{level}|{seed}|{task_id}"


def dump_result(r: RunResult) -> dict:
    return {
        "protocol_version": 2,
        "strategy": r.meta["strategy"],
        "source": r.meta["source"],
        "dependency_level": r.meta.get("dependency_level"),
        "seed": r.meta["seed"],
        "task_id": r.task_id,
        "trace_hash": r.meta.get("trace_hash"),
        "benchmark": r.meta.get("benchmark"),
        "exit_reason": r.meta.get("exit_reason"),
        "logs": [
            {
                "turn_idx": log.turn_idx,
                "cot": log.cot,
                "answer": log.answer,
                "compressed": log.compressed,
                "correct": log.correct,
                "reference_answer": log.reference_answer,
                "grading_basis": log.grading_basis,
                "trace_hash": log.trace_hash,
                "memory_tokens": log.memory_tokens,
                "raw_cot_tokens": log.raw_cot_tokens,
                "compression_input_tokens": log.compression_input_tokens,
                "compression_output_tokens": log.compression_output_tokens,
                "prompt_tokens": log.prompt_tokens,
                "completion_tokens": log.completion_tokens,
                "depends_on_prev": log.depends_on_prev,
                "compression_ok": log.compression_ok,
                "injected_error_span": log.injected_error_span,
                "error_survived": log.error_survived,
                "invalid_action": log.invalid_action,
                "action_type": log.action_type,
                "terminal_reason": log.terminal_reason,
                "loop_detected": log.loop_detected,
                "loop_retries": log.loop_retries,
                "loop_resolved": log.loop_resolved,
            }
            for log in r.logs
        ],
    }


def load_results(path: str) -> List[SimpleNamespace]:
    """Reconstruye objetos livianos (con .logs/.meta) para métricas y figuras."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            logs = [SimpleNamespace(**lg) for lg in d["logs"]]
            out.append(SimpleNamespace(
                task_id=d["task_id"],
                logs=logs,
                meta={"strategy": d["strategy"], "source": d["source"],
                      "dependency_level": d["dependency_level"], "seed": d["seed"],
                      "trace_hash": d.get("trace_hash"),
                      "protocol_version": d.get("protocol_version", 1),
                      "benchmark": d.get("benchmark"),
                      "exit_reason": d.get("exit_reason")},
            ))
    return out


def _existing_keys(path: str):
    keys = set()
    for r in load_results(path):
        m = r.meta
        if m.get("protocol_version") == 2:
            keys.add(_key(m["strategy"], m["source"], m["dependency_level"], m["seed"], r.task_id))
    return keys


def _dump_base_trace(trace: BaseTrace, *, level: str, seed: int, task_id: str) -> dict:
    return {
        "protocol_version": 2,
        "dependency_level": level,
        "seed": seed,
        "task_id": task_id,
        "raw": trace.raw,
        "context": trace.context,
        "cot": trace.cot,
        "answer": trace.answer,
        "trace_hash": trace.trace_hash,
        "labeled_values": trace.labeled_values,
        "initial_correct": trace.initial_correct,
        "valid": trace.valid,
        "invalid_reasons": trace.invalid_reasons,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
    }


def _load_base_traces(path: str) -> Dict[str, BaseTrace]:
    traces = {}
    if not os.path.exists(path):
        return traces
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("protocol_version") != 2:
                continue
            traces[_trace_key(d["dependency_level"], d["seed"], d["task_id"])] = BaseTrace(
                raw=d["raw"],
                context=d["context"],
                cot=d["cot"],
                answer=d["answer"],
                trace_hash=d["trace_hash"],
                labeled_values=d.get("labeled_values", {}),
                initial_correct=d.get("initial_correct", False),
                valid=d.get("valid", False),
                invalid_reasons=d.get("invalid_reasons", []),
                prompt_tokens=d.get("prompt_tokens", 0),
                completion_tokens=d.get("completion_tokens", 0),
            )
    return traces


# --- Barrido -----------------------------------------------------------------


def build_tasks(cfg, *, dry_run: bool = False) -> Dict[str, list]:
    family = _get(cfg, "tasks", "family", default="reasoning_probe")
    if family in {"paper_math", "lost_in_conversation_math"}:
        n = _get(cfg, "data", "n_problems", default=20)
        path = _get(cfg, "data", "path", default=None)
        return {"paper_shards": load_paper_math(n=n, path=path)}
    if family == "mtr_bench":
        n = _get(cfg, "data", "n_tasks", default=10)
        path = _get(cfg, "data", "path", default=None)
        split = _get(cfg, "data", "split", default="test")
        categories = _get(cfg, "data", "categories", default=None)
        game_types = _get(cfg, "data", "game_types", default=None)
        return {"interactive": load_mtr_bench(
            n=n,
            path=path,
            split=split,
            categories=categories,
            game_types=game_types,
        )}

    n = _get(cfg, "data", "n_problems", default=200)
    split = _get(cfg, "data", "gsm8k_split", default="test")
    cache = _get(cfg, "data", "hf_cache", default=os.environ.get("HF_DATASETS_CACHE"))
    path = _get(cfg, "data", "gsm8k_path", default=None)
    levels = _get(cfg, "tasks", "dependency_levels", default=["high"])
    # dry-run valida plumbing sin datos: ahí el fixture embebido es legítimo.
    problems = load_gsm8k(n=n, split=split, cache_dir=cache, path=path, allow_fixture=dry_run or None)
    return {lvl: [shard_task(p, dependency_level=lvl) for p in problems] for lvl in levels}


def run_sweep(config_path: str, *, out_dir: Optional[str] = None, dry_run: bool = False,
              exploratory: bool = False, limit: Optional[int] = None) -> str:
    cfg = load_config(config_path)
    family = _get(cfg, "tasks", "family", default="reasoning_probe")
    out_dir = out_dir or os.environ.get("RESULTS_DIR", "results")
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "results.jsonl")
    traces_jsonl = os.path.join(out_dir, "base_traces.jsonl")

    conditions = cfg.get("conditions", ["full_cot", "answer_only"])
    seeds = cfg.get("seeds", [0])
    source = CompressionSource(cfg.get("compression_source", "self"))
    inject = exploratory and bool(_get(cfg, "exploratory", "mechanism_test", default=False))

    model_call, compressor_call, token_counter = make_callables(cfg, dry_run=dry_run)
    base = RunConfig(model_call=model_call, compressor_call=compressor_call,
                     token_counter=token_counter, source=source,
                     inject_error=inject, error_injector=as_injector("arithmetic") if inject else None,
                     system_prompt=_get(cfg, "model", "system_prompt", default=None) or RunConfig().system_prompt)

    tasks_by_level = build_tasks(cfg, dry_run=dry_run)
    if limit:
        tasks_by_level = {k: v[:limit] for k, v in tasks_by_level.items()}

    done = _existing_keys(jsonl)
    traces = _load_base_traces(traces_jsonl)
    is_mtr = family == "mtr_bench"
    is_paper_math = family in {"paper_math", "lost_in_conversation_math"}
    freeze_trace = freeze_sharded_instruction_trace if is_paper_math else freeze_base_trace
    run_task = run_sharded_instruction if is_paper_math else run_conversation
    max_turns = _get(cfg, "max_turns", default=12)
    max_context_tokens = _get(cfg, "max_context_tokens", default=None)
    loop_retries = int(_get(cfg, "loop_retries", default=0) or 0)
    retry_temperatures = tuple(_get(cfg, "retry_temperatures", default=[0.6, 0.9]) or [0.6, 0.9])
    n_new = 0
    n_invalid = 0
    with open(jsonl, "a") as fout, open(traces_jsonl, "a") as ftraces:
        for level, tasks in tasks_by_level.items():
            for seed in seeds:
                for task in tasks:
                    trace = None
                    if not is_mtr:
                        tk = _trace_key(level, seed, task.task_id)
                        trace = traces.get(tk)
                        if trace is None:
                            trace = freeze_trace(task, replace(base, seed=seed))
                            traces[tk] = trace
                            ftraces.write(json.dumps(_dump_base_trace(
                                trace, level=level, seed=seed, task_id=task.task_id
                            )) + "\n")
                            ftraces.flush()
                        if not trace.valid and not dry_run:
                            n_invalid += 1
                            continue
                    for cond in conditions:
                        k = _key(cond, source.value, level, seed, task.task_id)
                        if k in done:
                            continue
                        if is_mtr:
                            cfg_run = replace(base, strategy=cond, seed=seed)
                            res = run_interactive(
                                task, cfg_run, max_turns=max_turns,
                                max_context_tokens=max_context_tokens,
                                loop_retries=loop_retries,
                                retry_temperatures=retry_temperatures,
                            )
                        else:
                            cfg_run = replace(
                                base,
                                strategy=cond,
                                seed=seed,
                                base_trace=trace,
                            )
                            res = run_task(task, cfg_run)
                        fout.write(json.dumps(dump_result(res)) + "\n")
                        fout.flush()
                        n_new += 1
    print(
        f"[sweep] corridas nuevas: {n_new}; trazas inválidas omitidas: {n_invalid} "
        f"(resultados en {jsonl})"
    )
    _write_trace_summary(traces, out_dir)

    manipulation_mode = _get(cfg, "tasks", "manipulation_check", default=False)
    if manipulation_mode in (True, "report") and not dry_run and not (is_mtr or is_paper_math):
        manipulation_limit = _get(cfg, "tasks", "manipulation_n_problems", default=None)
        _write_manipulation_report(
            tasks_by_level, base, seeds, out_dir, limit=manipulation_limit
        )
    analyze(out_dir, cfg)
    return jsonl


def _write_trace_summary(traces, out_dir):
    summary = {}
    for key, trace in traces.items():
        level = key.split("|", 1)[0]
        row = summary.setdefault(level, {"total": 0, "valid": 0, "reasons": {}})
        row["total"] += 1
        row["valid"] += int(trace.valid)
        for reason in trace.invalid_reasons:
            row["reasons"][reason] = row["reasons"].get(reason, 0) + 1
    for row in summary.values():
        row["valid_rate"] = row["valid"] / row["total"] if row["total"] else 0.0
    with open(os.path.join(out_dir, "trace_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def _write_manipulation_report(tasks_by_level, base, seeds, out_dir, *, limit=None):
    """Reporta la ablación sin seleccionar tareas usando su propio outcome."""
    path = os.path.join(out_dir, "manipulation_checks.jsonl")
    existing = set()
    seed_key = tuple(seeds)
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    existing.add((
                        d["dependency_level"], d["task_id"], tuple(d.get("seeds", []))
                    ))
    with open(path, "a") as fout:
        for level, tasks in tasks_by_level.items():
            selected = tasks[:limit] if limit else tasks
            for task in selected:
                if (level, task.task_id, seed_key) in existing:
                    continue
                mc = manipulation_check(
                    task,
                    base_config=replace(base, strategy="full_cot"),
                    ablation="delete",
                    seeds=seeds,
                )
                fout.write(json.dumps({
                    "protocol_version": 2,
                    "dependency_level": level,
                    "task_id": task.task_id,
                    "seeds": list(seeds),
                    "intact_score": mc.intact_score,
                    "ablated_score": mc.ablated_score,
                    "drop": mc.drop,
                    "in_regime": mc.in_regime,
                }) + "\n")
                fout.flush()
    print(f"[manip] reporte sin filtrado en {path}")


# --- Análisis ----------------------------------------------------------------


def analyze(out_dir: str, cfg: dict):
    from .analysis import figures as F

    results = load_results(os.path.join(out_dir, "results.jsonl"))
    results = [r for r in results if r.meta.get("protocol_version") == 2]
    if not results:
        print("[analyze] sin resultados.")
        return
    _assert_paired_traces(results)

    in_regime_levels = set(_get(cfg, "analysis", "in_regime_levels", default=["high", "medium"]))
    primary = [r for r in results if r.meta["dependency_level"] in in_regime_levels]
    if not primary:
        print(f"[analyze] sin resultados para los niveles primarios: {sorted(in_regime_levels)}")
        return
    by_cond = _group_by_strategy(primary)

    ks = _get(cfg, "metrics", "future_utility_k", default=[1, 2])
    rows = []
    for cond, runs in by_cond.items():
        rows.append((
            cond,
            M.performance(runs),
            M.clustered_performance_ci(runs),
            M.graded_turn_accuracy(runs, dependent_only=True),
            {k: M.future_utility(runs, k=k) for k in ks},
            M.compression_ratio(runs),
            M.pareto_point(runs),
        ))
    print("\n=== Métricas (corte en régimen:", sorted(in_regime_levels), ") ===")
    print(f"{'condición':12s} {'perf':>6s} {'IC95':>15s} {'dep':>6s} {'ratio':>7s} {'futN+k':>16s} {'(tok, perf)':>16s}")
    for cond, perf, ci, dep, fu, ratio, par in rows:
        fu_s = " ".join(f"{k}:{v:.2f}" for k, v in fu.items())
        ci_s = f"[{ci[0]:.2f},{ci[1]:.2f}]"
        print(f"{cond:12s} {perf:6.2f} {ci_s:>15s} {dep:6.2f} {ratio:7.2f} {fu_s:>15s}  ({par[0]:.0f}, {par[1]:.2f})")

    baseline = by_cond.get("answer_only", [])
    metrics_out = {}
    for cond, perf, ci, dep, fu, ratio, par in rows:
        delta, delta_ci, n_pairs, n_tasks = M.paired_performance_delta(
            by_cond[cond], baseline
        )
        row = {
            "performance": perf,
            "performance_ci95": ci,
            "dependent_turn_accuracy": dep,
            "compression_ratio": ratio,
            "future_utility": fu,
            "pareto": par,
            "paired_vs_answer_only": {
                "delta": delta,
                "ci95": delta_ci,
                "n_pairs": n_pairs,
                "n_tasks": n_tasks,
            },
        }
        if _runs_are_mtr(by_cond[cond]):
            row.update(_mtr_diagnostics(by_cond[cond]))
        metrics_out[cond] = row
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)

    try:
        import matplotlib  # noqa: F401
    except Exception:
        print(f"[analyze] metrics.json en {out_dir}/ (matplotlib no disponible: "
              f"regenerá figuras con experiments/analyze_only.py + specter_env).")
        return

    F.plot_inverted_u(by_cond, out=os.path.join(out_dir, "inverted_u.pdf"))
    F.plot_pareto(by_cond, out=os.path.join(out_dir, "pareto.pdf"))
    if any(any(log.injected_error_span for log in result.logs) for result in results):
        F.plot_error_survival(by_cond, out=os.path.join(out_dir, "error_survival.pdf"))
    print(f"[analyze] figuras y metrics.json en {out_dir}/")


def _group_by_strategy(results) -> Dict[str, list]:
    by = {}
    for r in results:
        by.setdefault(r.meta["strategy"], []).append(r)
    return by


def _runs_are_mtr(runs) -> bool:
    return any(r.meta.get("benchmark") == "mtr_bench" for r in runs)


def _mtr_diagnostics(runs) -> dict:
    all_logs = [log for run in runs for log in run.logs]
    invalid_values = [1.0 if _log_invalid_action(log) else 0.0 for log in all_logs]
    raw_cot_values = [float(getattr(log, "raw_cot_tokens", 0) or 0) for log in all_logs]
    invalid_rate = _mean(invalid_values)
    return {
        "invalid_action_rate": invalid_rate,
        "valid_action_rate": 1.0 - invalid_rate if invalid_rate == invalid_rate else float("nan"),
        "answer_attempt_rate": _mean([1.0 if _run_has_answer_attempt(r) else 0.0 for r in runs]),
        "timeout_rate": _mean([1.0 if _run_timed_out(r) else 0.0 for r in runs]),
        "non_timeout_stop_rate": _mean([0.0 if _run_timed_out(r) else 1.0 for r in runs]),
        "runs_with_exposed_cot_rate": _mean([1.0 if _run_has_exposed_cot(r) else 0.0 for r in runs]),
        "mean_raw_cot_tokens_per_turn": _mean(raw_cot_values),
        "final_action_type_counts": _final_action_type_counts(runs),
    }


def _mean(values):
    vals = [float(v) for v in values if v == v]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _log_action_type(log) -> str:
    stored = getattr(log, "action_type", None)
    if stored:
        return stored
    match = re.search(r"^My\s+(Query|Answer|Choice|Guess|Move|Operation)\s*:", getattr(log, "answer", ""), re.I)
    return match.group(1).lower() if match else "unknown"


def _log_invalid_action(log) -> bool:
    terminal_reason = getattr(log, "terminal_reason", None)
    if terminal_reason == "invalid_action":
        return True
    if terminal_reason == "not_terminal":
        return False
    return bool(getattr(log, "invalid_action", False))


def _run_has_answer_attempt(result) -> bool:
    return any(_log_action_type(log) in {"answer", "guess"} for log in result.logs)


def _run_timed_out(result) -> bool:
    if result.meta.get("exit_reason") == "timeout":
        return True
    if not result.logs:
        return False
    last = result.logs[-1]
    if getattr(last, "terminal_reason", None) == "timeout":
        return True
    return (
        last.correct is False
        and not _log_invalid_action(last)
        and _log_action_type(last) not in {"answer", "guess"}
    )


def _run_has_exposed_cot(result) -> bool:
    return any((getattr(log, "cot", "") or getattr(log, "raw_cot_tokens", 0)) for log in result.logs)


def _final_action_type_counts(runs) -> dict:
    counts: Dict[str, int] = {}
    for run in runs:
        action_type = _log_action_type(run.logs[-1]) if run.logs else "none"
        counts[action_type] = counts.get(action_type, 0) + 1
    return counts


def _assert_paired_traces(results):
    """Falla fuerte si condiciones comparadas no comparten la traza inicial."""
    hashes = {}
    for r in results:
        key = (r.task_id, r.meta.get("dependency_level"), r.meta.get("seed"))
        hashes.setdefault(key, set()).add(r.meta.get("trace_hash"))
    bad = {k: sorted(v) for k, v in hashes.items() if len(v) > 1}
    if bad:
        sample = next(iter(bad.items()))
        raise RuntimeError(f"Trazas no pareadas para {sample[0]}: {sample[1]}")
