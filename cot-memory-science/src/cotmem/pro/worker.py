"""Sequential Pro worker CLI with replayable JSONL events and safe resume."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .adapters import AdapterBlocked, PreparedGroup, blocked_result, load_adapter
from .artifacts import AtomicArtifactStore
from .catalog import build_cells
from .metrics import aggregate_pro_metrics
from .schema import (
    CellResult,
    CustomStrategySnapshot,
    ExperimentCell,
    ExperimentManifest,
    WorkerEvent,
    utc_now,
)


class EventEmitter:
    def __init__(self, store: AtomicArtifactStore, run_id: str, *, stream=None):
        self.store = store
        self.run_id = run_id
        self.stream = stream if stream is not None else sys.stdout
        events_path = store.root / "events.jsonl"
        self.sequence = _last_sequence(events_path)
        self._lock = threading.Lock()

    def emit(
        self,
        event_type: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        cell_id: str = "",
    ) -> WorkerEvent:
        with self._lock:
            self.sequence += 1
            event = WorkerEvent(
                sequence=self.sequence,
                event_type=event_type,
                run_id=self.run_id,
                timestamp=utc_now(),
                cell_id=cell_id,
                payload=dict(payload or {}),
            )
            self.store.append_event(event)
            self.stream.write(json.dumps(event.to_wire_dict(), sort_keys=True) + "\n")
            self.stream.flush()
            return event


class _Heartbeat:
    def __init__(self, emitter: EventEmitter, *, cell_id: str, interval_seconds: float = 15.0):
        self.emitter = emitter
        self.cell_id = cell_id
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, _type, _value, _traceback):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.emitter.emit("heartbeat", {"state": "running"}, cell_id=self.cell_id)


def run_worker(
    *,
    manifest: ExperimentManifest,
    out_dir: str | Path,
    mode: str = "fake",
    adapter_hooks: Optional[Mapping[str, str]] = None,
    stream=None,
) -> dict[str, Any]:
    """Run incomplete cells once, then persist a fresh deterministic snapshot."""

    manifest.validate()
    cells = build_cells(manifest)
    store = AtomicArtifactStore(out_dir)
    store.initialize(manifest, cells)
    store.recover_stale_claims()
    emitter = EventEmitter(store, manifest.run_id, stream=stream)
    emitter.emit(
        "worker_ready",
        {
            "pid": os.getpid(),
            "mode": mode,
            "n_cells": len(cells),
            "n_pending": len(store.pending_cells()),
        },
    )
    emitter.emit("run_state", {"state": "running"})
    hooks = dict(adapter_hooks or {})
    adapters: dict[str, Any] = {}
    prepared_groups: dict[str, PreparedGroup] = {}

    for cell in store.pending_cells():
        control = _control_state(store.root)
        if control == "cancelled":
            emitter.emit("run_state", {"state": "cancelled"})
            break
        if control == "paused":
            emitter.emit("run_state", {"state": "paused"})
            break
        if not store.try_claim(cell.cell_id):
            continue
        emitter.emit(
            "cell_started",
            {
                "benchmark": cell.benchmark,
                "task_id": cell.task_id,
                "strategy": cell.strategy,
                "seed": cell.seed,
                "ordinal": cell.ordinal,
            },
            cell_id=cell.cell_id,
        )
        try:
            if cell.benchmark not in adapters:
                adapters[cell.benchmark] = load_adapter(
                    cell.benchmark,
                    mode=mode,
                    hook=hooks.get(cell.benchmark, ""),
                    task_ids=manifest.task_ids[cell.benchmark],
                )
            adapter = adapters[cell.benchmark]
            prepared = prepared_groups.get(cell.group_id)
            if prepared is None:
                prepared = adapter.prepare_group(cell)
                prepared_groups[cell.group_id] = prepared

            def emit_child(event_type: str, payload: Mapping[str, Any]) -> None:
                emitter.emit(event_type, payload, cell_id=cell.cell_id)

            with _Heartbeat(emitter, cell_id=cell.cell_id):
                result = adapter.run_cell(cell, prepared, emit=emit_child)
            if cell.benchmark == "terminal_bench" and mode == "real":
                if result.metadata.get("pt_supported") is not True:
                    raise AdapterBlocked(
                        "Terminal-Bench result did not prove pt_supported=true; refusing scientific row"
                    )
        except AdapterBlocked as exc:
            result = blocked_result(
                cell,
                error_type="adapter_blocked",
                message=str(exc),
            )
        except Exception as exc:  # record and continue; worker remains resumable
            result = blocked_result(
                cell,
                error_type=type(exc).__name__,
                message=f"{exc}\n{traceback.format_exc(limit=8)}",
            )
        _emit_model_calls(emitter, result, cell_id=cell.cell_id)
        store.write_cell_result(result)
        store.rebuild_runs_jsonl()
        emitter.emit(
            "cell_completed",
            {
                "status": result.status,
                "analysis_valid": result.analysis_valid,
                "success": result.success,
                "score": result.score,
                "total_tokens": result.total_tokens,
                "wall_time_ms": result.wall_time_ms,
                "synthetic": bool(result.metadata.get("synthetic")),
            },
            cell_id=cell.cell_id,
        )
        snapshot = aggregate_pro_metrics(
            store.load_results(),
            baseline_strategy=manifest.baseline_strategy,
            bootstrap_iterations=200,
            primary_seed=manifest.seeds[0],
            expected_strategies=manifest.strategies,
            expected_group_keys={
                benchmark: (
                    (task_id, seed)
                    for task_id in manifest.task_ids[benchmark]
                    for seed in manifest.seeds
                )
                for benchmark in manifest.benchmarks
            },
        )
        store.write_metrics(snapshot)
        emitter.emit(
            "metric_snapshot",
            {
                "n_complete": len(store.completed_cell_ids()),
                "n_cells": len(cells),
                "interpretation_gate": snapshot["interpretation_gate"],
            },
        )

    results = store.load_results()
    metrics = aggregate_pro_metrics(
        results,
        baseline_strategy=manifest.baseline_strategy,
        primary_seed=manifest.seeds[0],
        expected_strategies=manifest.strategies,
        expected_group_keys={
            benchmark: (
                (task_id, seed)
                for task_id in manifest.task_ids[benchmark]
                for seed in manifest.seeds
            )
            for benchmark in manifest.benchmarks
        },
    )
    store.rebuild_runs_jsonl()
    store.write_metrics(metrics)
    pending = store.pending_cells()
    state = "completed" if not pending else _control_state(store.root)
    if state not in {"paused", "cancelled"}:
        state = "completed_with_errors" if any(row.status != "ok" for row in results) else "completed"
    emitter.emit(
        "artifact_ready",
        {
            "artifact": "metrics.json",
            "n_complete": len(results),
            "n_pending": len(pending),
        },
    )
    emitter.emit("run_state", {"state": state})
    return {"state": state, "metrics": metrics, "integrity": store.verify_integrity()}


def run_cell_spec(spec: Mapping[str, Any], *, stream=None) -> CellResult:
    """Execute the backend's schema-v1 per-cell envelope.

    The final stdout line is always a ``cell_result`` event containing the full
    protocol-v2 row.  Benchmark dependencies can therefore live in four
    isolated Python environments while the scheduler treats the result as an
    opaque, versioned payload.
    """

    if int(spec.get("schema_version") or 0) != 1:
        raise ValueError("Expected cell spec schema_version=1")
    raw_manifest = dict(spec.get("manifest") or {})
    manifest = _manifest_from_worker_envelope(raw_manifest)
    cell = _cell_from_spec(spec.get("cell") or {}, manifest=manifest)
    cell_data = dict(spec.get("cell") or {})
    artifact_dir = (
        cell_data.get("artifact_dir")
        or spec.get("out_dir")
        or Path("results") / "pro" / manifest.run_id / "worker_cells" / cell.cell_id
    )
    store = AtomicArtifactStore(artifact_dir)
    store.initialize(manifest, [cell])
    store.recover_stale_claims()
    emitter = EventEmitter(store, manifest.run_id, stream=stream)
    mode = str(cell_data.get("execution_mode") or spec.get("mode") or "real")
    emitter.emit(
        "worker_ready",
        {
            "pid": os.getpid(),
            "mode": mode,
            "benchmark": cell.benchmark,
            "protocol_version": manifest.protocol_version,
        },
        cell_id=cell.cell_id,
    )
    emitter.emit(
        "cell_started",
        {
            "benchmark": cell.benchmark,
            "task_id": cell.task_id,
            "strategy_id": cell.strategy,
            "seed": cell.seed,
        },
        cell_id=cell.cell_id,
    )
    if store.is_complete(cell.cell_id):
        result = store.load_results()[0]
    else:
        store.try_claim(cell.cell_id)
        hook = str(spec.get("adapter_hook") or "")
        try:
            adapter = load_adapter(
                cell.benchmark,
                mode=mode,
                hook=hook,
                task_ids=(cell.task_id,),
                context={
                    "manifest": raw_manifest,
                    "cell": cell_data,
                    "out_dir": str(spec.get("out_dir") or ""),
                },
            )
            prepared = adapter.prepare_group(cell)

            def emit_child(event_type: str, payload: Mapping[str, Any]) -> None:
                emitter.emit(event_type, payload, cell_id=cell.cell_id)

            with _Heartbeat(emitter, cell_id=cell.cell_id):
                result = adapter.run_cell(cell, prepared, emit=emit_child)
            if cell.benchmark == "terminal_bench" and mode == "real":
                if result.metadata.get("pt_supported") is not True:
                    raise AdapterBlocked(
                        "Terminal-Bench result did not prove pt_supported=true; refusing scientific row"
                    )
        except AdapterBlocked as exc:
            result = blocked_result(cell, error_type="adapter_blocked", message=str(exc))
        except Exception as exc:
            result = blocked_result(
                cell,
                error_type=type(exc).__name__,
                message=f"{exc}\n{traceback.format_exc(limit=8)}",
            )
        _emit_model_calls(emitter, result, cell_id=cell.cell_id)
        store.write_cell_result(result)
        store.rebuild_runs_jsonl()
    store.write_worker_result(result)
    emitter.emit(
        "cell_result",
        {"result": result.to_dict()},
        cell_id=cell.cell_id,
    )
    return result


def _emit_model_calls(
    emitter: EventEmitter,
    result: CellResult,
    *,
    cell_id: str,
) -> None:
    for call in result.calls:
        emitter.emit(
            "model_call_completed",
            {
                "actor": call.actor,
                "prompt_tokens": call.prompt_tokens,
                "completion_tokens": call.completion_tokens,
                "cache_n": call.cache_n,
                "prompt_n": call.prompt_n,
                "ttft_ms": call.ttft_ms,
                "prefill_ms": call.prefill_ms,
                "decode_ms": call.decode_ms,
                "total_ms": call.total_ms,
                "decode_tokens_per_second": call.decode_tokens_per_second,
                "context_tokens": call.context_tokens,
                "call_id": call.call_id,
            },
            cell_id=cell_id,
        )


def _control_state(root: Path) -> str:
    if (root / "CANCEL_REQUESTED").exists():
        return "cancelled"
    if (root / "PAUSE_REQUESTED").exists():
        return "paused"
    return "running"


def _last_sequence(path: Path) -> int:
    if not path.exists():
        return 0
    last = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                last = max(last, int(json.loads(line).get("sequence") or 0))
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
    return last


def _parse_hooks(values: Sequence[str]) -> dict[str, str]:
    hooks: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--adapter-hook must be BENCHMARK=module:factory")
        benchmark, hook = value.split("=", 1)
        hooks[benchmark.strip()] = hook.strip()
    return hooks


def _cell_from_spec(data: Mapping[str, Any], *, manifest: ExperimentManifest) -> ExperimentCell:
    strategy_value = data.get("strategy")
    if isinstance(strategy_value, Mapping):
        strategy = str(
            strategy_value.get("strategy_id")
            or strategy_value.get("id")
            or strategy_value.get("name")
            or ""
        )
    else:
        strategy = str(data.get("strategy_id") or strategy_value or "")
    cell = ExperimentCell(
        run_id=str(data.get("run_id") or manifest.run_id),
        cell_id=str(data.get("cell_id") or data.get("id") or ""),
        group_id=str(data.get("group_id") or ""),
        benchmark=str(data.get("benchmark") or ""),
        task_id=str(data.get("task_id") or ""),
        strategy=strategy,
        seed=int(data.get("seed") or 0),
        ordinal=int(data.get("ordinal") or 0),
        arm_order=int(data.get("arm_order") or data.get("ordinal") or 0),
    )
    if not all((cell.cell_id, cell.group_id, cell.benchmark, cell.task_id, cell.strategy)):
        raise ValueError("Cell spec is missing id/group/benchmark/task/strategy")
    if cell.run_id != manifest.run_id:
        raise ValueError("Cell run_id differs from manifest")
    if cell.benchmark not in manifest.benchmarks:
        raise ValueError("Cell benchmark is not selected in manifest")
    if cell.task_id not in manifest.task_ids.get(cell.benchmark, ()):
        raise ValueError("Cell task_id is not frozen in manifest")
    if cell.strategy not in manifest.strategies:
        raise ValueError("Cell strategy is not frozen in manifest")
    return cell


def _manifest_from_worker_envelope(data: Mapping[str, Any]) -> ExperimentManifest:
    """Accept both native Pro manifests and the control-plane frozen shape."""

    if "experiment_name" in data:
        return ExperimentManifest.from_dict(data)
    experiment = dict(data.get("experiment") or {})
    raw_strategies = list(experiment.get("strategies") or ())
    custom = []
    for row in raw_strategies:
        if not isinstance(row, Mapping) or row.get("kind") != "custom":
            continue
        custom.append(
            CustomStrategySnapshot.from_code(
                strategy_id=str(row.get("id") or ""),
                name=str(row.get("label") or row.get("id") or "custom"),
                code=str(row.get("code") or ""),
                source=str(row.get("source") or "self"),
                preset_id=str(row.get("preset") or ""),
                timeout_seconds=int(row.get("timeout_seconds") or 180),
                parameters=dict(row.get("params") or {}),
            )
        )
    raw_model = dict(data.get("model") or {})
    model = {
        "model_id": raw_model.get("model_id") or raw_model.get("id"),
        "repository": raw_model.get("repository"),
        "revision": raw_model.get("revision"),
        "gguf_sha256": raw_model.get("gguf_sha256") or raw_model.get("sha256"),
        "size_bytes": raw_model.get("size_bytes") or raw_model.get("expected_size_bytes"),
        "quantization": raw_model.get("quantization"),
        "context_size": raw_model.get("context_size"),
        "path": raw_model.get("path"),
    }
    raw_benchmarks = dict(data.get("benchmarks") or {})
    expanded = {
        str(key): tuple(str(item) for item in value)
        for key, value in dict(data.get("expanded_tasks") or {}).items()
    }
    manifest = ExperimentManifest(
        run_id=str(data.get("run_id") or ""),
        experiment_name=str(experiment.get("name") or data.get("run_id") or "Pro experiment"),
        created_at=str(data.get("created_at") or utc_now()),
        model=model,
        runtime={
            "backend": "llama.cpp",
            "base_url": dict(data.get("llama_cpp") or {}).get("base_url"),
            "llama_version": dict(data.get("llama_cpp") or {}).get("version"),
            "args": dict(data.get("llama_cpp") or {}).get("command") or (),
            "capabilities": dict(data.get("llama_cpp") or {}).get("capabilities"),
        },
        benchmarks=tuple(raw_benchmarks),
        task_ids=expanded,
        strategies=tuple(str(row.get("id")) for row in raw_strategies),
        seeds=tuple(int(seed) for seed in experiment.get("seeds") or ()),
        git_commit=str(data.get("product_git_commit") or ""),
        upstream_commits={
            key: str(value.get("commit") or "")
            for key, value in raw_benchmarks.items()
            if isinstance(value, Mapping)
        },
        custom_strategies=tuple(custom),
        budgets=dict(experiment.get("generation") or {}),
        baseline_strategy=str(experiment.get("baseline") or "answer_only"),
        hypothesis=str(experiment.get("hypothesis") or ""),
        message_history_protocol=str(data.get("protocol") or "message_history_v3"),
        metadata={
            "control_plane_manifest_hash": data.get("manifest_hash"),
            "machine": data.get("machine"),
        },
    )
    manifest.validate()
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--spec")
    parser.add_argument("--out")
    parser.add_argument("--mode", choices=("fake", "real"), default="fake")
    parser.add_argument("--adapter-hook", action="append", default=[])
    args = parser.parse_args(argv)
    if args.spec:
        with open(args.spec, encoding="utf-8") as handle:
            spec = json.load(handle)
        run_cell_spec(spec)
        return 0
    if not args.out:
        parser.error("--out is required with --manifest")
    with open(args.manifest, encoding="utf-8") as handle:
        manifest = ExperimentManifest.from_dict(json.load(handle))
    result = run_worker(
        manifest=manifest,
        out_dir=args.out,
        mode=args.mode,
        adapter_hooks=_parse_hooks(args.adapter_hook),
    )
    return 0 if result["state"] in {"completed", "completed_with_errors"} else 75


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
