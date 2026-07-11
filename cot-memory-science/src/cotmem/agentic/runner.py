"""Top-level runner for the common agentic Preserve Thinking harness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import yaml

from ..sweep import make_callables
from ..tasks.tool_sandbox_official import TOOL_SANDBOX_OFFICIAL_BENCHMARK
from .adapters.tau2_bench import TAU2_BENCHMARK, run_tau2_agentic
from .adapters.terminal_bench import TERMINAL_BENCHMARK, run_terminal_bench_agentic
from .adapters.tool_sandbox_official import run_tool_sandbox_official_agentic
from .figures import plot_agentic_metrics
from .metrics import print_agentic_summary, write_agentic_outputs
from .schema import AGENTIC_CONDITIONS, AgenticRunRecord


SUPPORTED_AGENTIC_BENCHMARKS = (
    TOOL_SANDBOX_OFFICIAL_BENCHMARK,
    TAU2_BENCHMARK,
    TERMINAL_BENCHMARK,
)


def run_agentic_sweep(
    config_path: str,
    *,
    out_dir: Optional[str] = None,
    dry_run: bool = False,
    limit: Optional[int] = None,
    benchmarks: Optional[Sequence[str] | str] = None,
    make_plots: bool = True,
) -> str:
    cfg = load_config(config_path)
    out_dir = out_dir or _get(cfg, "output", "dir", default=None) or os.path.join(
        "results", cfg.get("experiment", "agentic_preserve_thinking")
    )
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    conditions = _conditions(cfg)
    seeds = [int(seed) for seed in cfg.get("seeds", [0])]
    selected = _configured_benchmarks(cfg, benchmarks)

    model_call, _compressor_call, token_counter = make_callables(cfg, dry_run=dry_run)
    _maybe_start_user_sim_server(cfg, model_call)
    records: list[AgenticRunRecord] = []
    for benchmark in selected:
        adapter = _adapter_for(benchmark)
        bench_records = adapter(
            cfg=cfg,
            out_dir=out_dir,
            model_call=model_call,
            token_counter=token_counter,
            dry_run=dry_run,
            seeds=seeds,
            conditions=conditions,
            limit=limit,
        )
        records.extend(bench_records)
        print(f"[agentic] {benchmark}: {len(bench_records)} registros")

    metrics = write_agentic_outputs(records, out_dir=out_dir)
    print_agentic_summary(metrics)
    if make_plots:
        try:
            paths = plot_agentic_metrics(out_dir=out_dir)
            for path in paths:
                print(f"[agentic] figura: {path}")
        except Exception as exc:
            print(f"[agentic] no pude generar figuras: {type(exc).__name__}: {exc}")
    print(f"[agentic] resultados en {os.path.join(out_dir, 'runs.jsonl')}")
    return os.path.join(out_dir, "runs.jsonl")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _maybe_start_user_sim_server(cfg: dict, model_call) -> None:
    """Levanta el shim in-process del user-sim de tau2 si el config lo pide.

    ``model.user_sim_server.port`` -> arranca ``start_user_sim_server`` sobre
    el MISMO ``MLXModelClient`` ya cargado para el agente (no un modelo
    nuevo). ``model_call`` es el callable devuelto por ``make_callables``;
    cuando el backend es ``mlx`` es el metodo ligado
    ``MLXModelClient.model_call``, asi que ``model_call.__self__`` es esa
    misma instancia de cliente. Si el backend no es mlx (p.ej. fake/vllm en
    dry-run o en el cluster) o no hay bloque ``user_sim_server`` en el
    config, no hace nada -- silenciosamente, para no romper corridas que no
    usan tau2/el shim.
    """
    port = _get(cfg, "model", "user_sim_server", "port", default=None)
    if not port:
        return
    client = getattr(model_call, "__self__", None)
    if client is None or not hasattr(client, "chat"):
        print(
            "[agentic] model.user_sim_server.port configurado pero el backend "
            "actual no expone un MLXModelClient; no levanto el shim."
        )
        return
    from ..serving.user_sim_server import start_user_sim_server

    start_user_sim_server(client, port=int(port))
    print(f"[agentic] user-sim shim escuchando en http://127.0.0.1:{port}/v1")


def _adapter_for(name: str):
    if name == TOOL_SANDBOX_OFFICIAL_BENCHMARK:
        return run_tool_sandbox_official_agentic
    if name == TAU2_BENCHMARK:
        return run_tau2_agentic
    if name == TERMINAL_BENCHMARK:
        return run_terminal_bench_agentic
    raise ValueError(
        f"Benchmark agentico desconocido: {name!r}. Soportados: {SUPPORTED_AGENTIC_BENCHMARKS}"
    )


def _configured_benchmarks(cfg: dict, benchmarks: Optional[Sequence[str] | str]) -> list[str]:
    override = _normalize_benchmarks(benchmarks)
    if override:
        return override
    tasks = cfg.get("tasks", {}) if isinstance(cfg, dict) else {}
    if isinstance(tasks, dict):
        configured = tasks.get("benchmarks") or tasks.get("families") or tasks.get("family")
        normalized = _normalize_benchmarks(configured)
        if normalized:
            return normalized
    return [TOOL_SANDBOX_OFFICIAL_BENCHMARK]


def _normalize_benchmarks(value: Optional[Sequence[str] | str]) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        raw = [part.strip() for part in value.split(",")]
    else:
        raw = [str(part).strip() for part in value]
    aliases = {
        "toolsandbox": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        "toolsandbox_official": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        "official_toolsandbox": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        "tool_sandbox": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        "tau": TAU2_BENCHMARK,
        "tau_bench": TAU2_BENCHMARK,
        "tau2": TAU2_BENCHMARK,
        "tau2_bench": TAU2_BENCHMARK,
        "tau3": TAU2_BENCHMARK,
        "terminal": TERMINAL_BENCHMARK,
        "terminal_bench": TERMINAL_BENCHMARK,
        "terminal_bench_2": TERMINAL_BENCHMARK,
        "terminal-bench": TERMINAL_BENCHMARK,
    }
    out = []
    for item in raw:
        if not item:
            continue
        out.append(aliases.get(item, item))
    return out or None


def _conditions(cfg: dict) -> list[str]:
    conditions = list(cfg.get("conditions", AGENTIC_CONDITIONS))
    unknown = [condition for condition in conditions if condition not in AGENTIC_CONDITIONS]
    if unknown:
        raise ValueError(f"Condiciones agenticas desconocidas: {unknown}")
    return conditions


def _get(cfg: dict, *keys, default=None):
    cur = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur
