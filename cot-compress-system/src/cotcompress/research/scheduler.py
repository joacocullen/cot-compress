"""Scheduler secuencial, reanudable y observable para celdas científicas."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .artifacts import atomic_write_bytes, atomic_write_json
from .metrics import aggregate_run
from .report import build_report
from .runtime import MemoryProbe, RuntimeManager
from .settings import ResearchSettings
from .storage import ResearchStore, utc_now


EventSink = Callable[[str, dict[str, Any], Optional[str], Optional[str]], dict[str, Any]]


class ResearchScheduler:
    def __init__(
        self,
        *,
        settings: ResearchSettings,
        store: ResearchStore,
        runtime: RuntimeManager,
        emit: EventSink,
    ):
        self.settings = settings
        self.store = store
        self.runtime = runtime
        self.emit = emit
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_lock = threading.Lock()
        self._active_process: Optional[subprocess.Popen] = None
        self._active_run_id: Optional[str] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="cotcompress-research", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        self.cancel_active()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)

    def notify(self) -> None:
        self._wake.set()

    def cancel_active(self, run_id: Optional[str] = None) -> None:
        with self._active_lock:
            if run_id and self._active_run_id != run_id:
                return
            process = self._active_process
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
                threading.Thread(
                    target=_kill_after_grace,
                    # El agente custom de Terminal-Bench atrapa SIGTERM y
                    # ejecuta `docker compose down` para SU project name. Un
                    # grace de 5 s podía convertir una cancelación segura en
                    # SIGKILL antes de limpiar el contenedor.
                    args=(process, 30.0),
                    daemon=True,
                ).start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            did_work = False
            try:
                for run in self.store.runnable_runs():
                    if self._stop.is_set():
                        break
                    self._advance_run(run)
                    did_work = True
                    break  # una celda por iteración: flags y otras corridas se reevalúan
            except Exception as exc:
                run_id = locals().get("run", {}).get("id") if isinstance(locals().get("run"), dict) else None
                if run_id:
                    self.store.update_run(
                        run_id,
                        state="failed",
                        error_json={"type": type(exc).__name__, "message": str(exc)},
                        finished_at=utc_now(),
                        current_cell_id=None,
                    )
                    self.emit(
                        "run_state",
                        {"state": "failed", "error": str(exc)},
                        run_id,
                        None,
                    )
            if not did_work:
                self._wake.wait(timeout=0.5)
                self._wake.clear()

    def _advance_run(self, run: dict[str, Any]) -> None:
        run_id = run["id"]
        if run.get("cancel_requested") or run["state"] == "cancelling":
            self._cancel_run(run_id)
            return
        if run.get("pause_requested") or run["state"] == "pause_requested":
            self.store.update_run(run_id, state="paused", current_cell_id=None)
            self.emit("run_state", {"state": "paused"}, run_id, None)
            return
        if run["state"] in {"queued", "preflight"}:
            self._preflight(run)
            run = self.store.get_run(run_id) or run
            if run["state"] == "failed":
                return

        cell = self.store.next_queued_cell(run_id)
        if cell is None:
            self._finalize(run_id)
            return
        self.store.update_run(
            run_id,
            state="running",
            started_at=run.get("started_at") or utc_now(),
            current_cell_id=cell["id"],
        )
        self.store.update_cell(
            cell["id"],
            state="running",
            attempt=int(cell.get("attempt") or 0) + 1,
            started_at=utc_now(),
            finished_at=None,
        )
        self.emit(
            "cell_started",
            {
                "ordinal": cell["ordinal"],
                "benchmark": cell["benchmark"],
                "task_id": cell["task_id"],
                "strategy_id": cell["strategy_id"],
                "seed": cell["seed"],
            },
            run_id,
            cell["id"],
        )
        minimum = (
            self.settings.memory_terminal_min_gb
            if cell["benchmark"] == "terminal_bench"
            else self.settings.memory_cell_min_gb
        )
        try:
            memory = MemoryProbe.require(minimum, operation=f"correr {cell['benchmark']}")
        except RuntimeError as exc:
            self.store.update_cell(cell["id"], state="queued", started_at=None)
            self.store.update_run(
                run_id,
                state="paused",
                pause_requested=1,
                current_cell_id=None,
                error_json={"type": "memory_guard", "message": str(exc)},
            )
            self.emit(
                "warning",
                {"code": "memory_guard", "message": str(exc), "state": "paused"},
                run_id,
                cell["id"],
            )
            self.emit("run_state", {"state": "paused"}, run_id, None)
            return
        self.emit(
            "resource_snapshot",
            {
                "available_memory_gb": memory.get("available_gb"),
                "total_memory_gb": memory.get("total_gb"),
                "memory_pressure_free_percent": memory.get("pressure_free_percent"),
            },
            run_id,
            cell["id"],
        )
        adopted = self._adopt_existing_result(cell)
        try:
            if adopted is not None:
                result = adopted
            elif cell["spec_json"].get("execution_mode") == "real":
                result = self._run_external_cell(run, cell)
            else:
                result = self._run_fake_cell(run, cell)
        except Exception as exc:
            result = {
                "schema_version": 2,
                "status": "error",
                "benchmark": cell["benchmark"],
                "task_id": cell["task_id"],
                "strategy_id": cell["strategy_id"],
                "seed": cell["seed"],
                "success": None,
                "score": None,
                "fidelity_pass": None,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "turns": [],
            }
        self._complete_cell(run_id, cell, result)
        error_key = f"{result.get('error_type') or ''} {result.get('error_message') or ''}".lower()
        if any(marker in error_key for marker in ("outofmemory", "out of memory", "memoryerror", "oom")):
            self.runtime.stop()
            self.store.update_run(
                run_id,
                state="paused",
                pause_requested=1,
                error_json={"type": "memory_guard", "message": "La corrida se pausó tras un OOM."},
            )
            self.emit("warning", {"code": "oom", "message": "La corrida se pausó y el modelo fue descargado."}, run_id, cell["id"])
            self.emit("run_state", {"state": "paused"}, run_id, None)
        elif fatal_reason := _fatal_scientific_error(result):
            self.store.update_run(
                run_id,
                state="failed",
                error_json={"type": "scientific_gate", "message": fatal_reason},
                finished_at=utc_now(),
                current_cell_id=None,
            )
            self.emit(
                "warning",
                {
                    "code": "scientific_gate",
                    "message": fatal_reason,
                    "state": "failed",
                },
                run_id,
                cell["id"],
            )
            self.emit(
                "run_state",
                {"state": "failed", "error": fatal_reason},
                run_id,
                None,
            )

    def _preflight(self, run: dict[str, Any]) -> None:
        run_id = run["id"]
        self.store.update_run(run_id, state="preflight")
        self.emit("run_state", {"state": "preflight"}, run_id, None)
        execution_mode = run["manifest_json"]["experiment"].get("execution_mode", "fake")
        if execution_mode == "real":
            runtime = self.runtime.status()
            if not runtime["healthy"]:
                raise RuntimeError("la corrida real requiere llama-server compatible y saludable")
            expected_profile = run["manifest_json"].get("model") or {}
            loaded_profile = runtime.get("profile") or {}
            if loaded_profile.get("id") != expected_profile.get("id"):
                raise RuntimeError(
                    "model mismatch: la corrida fijó "
                    f"{expected_profile.get('id')}; llama-server cargó "
                    f"{loaded_profile.get('id')}"
                )
            compatibility = self.runtime.inspect_server(
                expected_model_path=(
                    Path(runtime["model_path"]) if runtime.get("model_path") else None
                ),
                expected_profile=expected_profile,
            )
            if not compatibility["compatible"]:
                raise RuntimeError("preflight llama.cpp: " + "; ".join(compatibility["reasons"]))
        self.store.update_run(run_id, state="running", started_at=run.get("started_at") or utc_now())
        self.emit("run_state", {"state": "running"}, run_id, None)

    def _run_fake_cell(self, run: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
        spec = cell["spec_json"]
        strategy = spec["strategy"]["id"]
        digest = hashlib.sha256(
            f"{cell['benchmark']}|{cell['task_id']}|{cell['seed']}|{strategy}".encode()
        ).digest()
        turns = []
        prompt_tokens = completion_tokens = cache_n = prompt_n = 0
        compression_tokens = {
            "full_cot": 240,
            "structured": 92,
            "summary": 68,
            "caveman": 43,
            "answer_only": 0,
            "discard": 0,
        }.get(strategy, 76)
        delay = float(os.environ.get("COTCOMPRESS_FAKE_CELL_DELAY", "0.01"))
        for turn_index in range(3):
            latest = self.store.get_run(run["id"])
            if latest and latest.get("cancel_requested"):
                return self._cancelled_result(cell)
            p = 310 + turn_index * 120 + compression_tokens * turn_index
            c = 72 + digest[turn_index] % 45
            cached = 0 if turn_index == 0 else min(p - 1, 80 + digest[turn_index + 3])
            prompt_tokens += p
            completion_tokens += c
            cache_n += cached
            prompt_n += p - cached
            turn = {
                "turn_index": turn_index,
                "prompt_tokens": p,
                "completion_tokens": c,
                "compression_tokens": compression_tokens if turn_index else 0,
                "cache_n": cached,
                "prompt_n": p - cached,
                "latency_ms": 380 + digest[turn_index + 6] * 4,
                "action_type": "tool" if turn_index < 2 else "final",
            }
            turns.append(turn)
            self.emit("turn_completed", turn, run["id"], cell["id"])
            if delay:
                time.sleep(delay)
        forced = spec.get("strategy", {}).get("params", {})
        status = "error" if forced.get("force_error") else (
            "truncated" if forced.get("force_truncated") else "ok"
        )
        success = bool(digest[10] % 100 < {"full_cot": 72, "summary": 68, "answer_only": 61, "discard": 48}.get(strategy, 64))
        score = 1.0 if success else round((digest[11] % 50) / 100, 2)
        first_trace = hashlib.sha256(cell["group_id"].encode()).hexdigest()
        total_tokens = prompt_tokens + completion_tokens + compression_tokens * 2
        return {
            "schema_version": 2,
            "status": status,
            "benchmark": cell["benchmark"],
            "task_id": cell["task_id"],
            "strategy_id": strategy,
            "seed": cell["seed"],
            "success": success if status == "ok" else None,
            "score": score if status == "ok" else None,
            "official_score": score if status == "ok" else None,
            "fidelity_pass": not forced.get("force_fidelity_failure", False),
            "first_turn_trace_hash": first_trace,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "compression_input_tokens": 480 if compression_tokens else 0,
            "compression_output_tokens": compression_tokens * 2,
            "total_tokens": total_tokens,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "latency_ms": sum(turn["latency_ms"] for turn in turns),
            "compression_fallback": False,
            "error_type": "forced_error" if status == "error" else None,
            "error_message": "Error fake solicitado por test" if status == "error" else None,
            "turns": turns,
            "meta": {"fake": True},
        }

    def _run_external_cell(self, run: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
        env_python = self.settings.env_dir / cell["benchmark"] / "bin" / "python"
        if not env_python.is_file():
            raise RuntimeError(f"falta el entorno aislado de {cell['benchmark']}: {env_python}")
        cell_dir = Path(run["artifact_dir"]) / "cells" / cell["id"]
        cell_dir.mkdir(parents=True, exist_ok=True)
        wrapper = {
            "schema_version": 1,
            "manifest": run["manifest_json"],
            "cell": {
                "id": cell["id"],
                "run_id": run["id"],
                **cell["spec_json"],
            },
            "out_dir": run["artifact_dir"],
            "mode": "real",
        }
        if cell["benchmark"] in {"tau2_bench", "terminal_bench"}:
            wrapper["adapter_hook"] = (
                "cotmem.pro.real_adapters:make_tau2_adapter"
                if cell["benchmark"] == "tau2_bench"
                else "cotmem.pro.real_adapters:make_terminal_adapter"
            )
        spec_path = cell_dir / "worker-spec.json"
        atomic_write_json(spec_path, wrapper)
        stderr_path = cell_dir / "worker.stderr.log"
        command = [str(env_python), "-m", "cotmem.pro.worker", "--spec", str(spec_path)]
        result: Optional[dict[str, Any]] = None
        with stderr_path.open("ab", buffering=0) as stderr:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._active_lock:
                self._active_process = process
                self._active_run_id = run["id"]
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    latest = self.store.get_run(run["id"])
                    if latest and latest.get("cancel_requested"):
                        self.cancel_active(run["id"])
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        raise RuntimeError("worker escribió texto no-JSON en stdout")
                    event_type = str(event.get("type") or "log")
                    payload = event.get("payload") or {}
                    if event_type == "cell_result":
                        result = payload.get("result") or payload
                    else:
                        self.emit(event_type, payload, run["id"], cell["id"])
                        if event_type == "model_call_completed":
                            memory = MemoryProbe.sample()
                            self.emit(
                                "resource_snapshot",
                                {
                                    "available_memory_gb": memory.get("available_gb"),
                                    "total_memory_gb": memory.get("total_gb"),
                                    "memory_pressure_free_percent": memory.get(
                                        "pressure_free_percent"
                                    ),
                                    **payload,
                                },
                                run["id"],
                                cell["id"],
                            )
                returncode = process.wait(timeout=10)
            finally:
                with self._active_lock:
                    self._active_process = None
                    self._active_run_id = None
            if returncode != 0 and result is None:
                latest = self.store.get_run(run["id"])
                if latest and latest.get("cancel_requested"):
                    return self._cancelled_result(cell)
                raise RuntimeError(f"worker terminó con código {returncode}; ver {stderr_path}")
            if result is None:
                raise RuntimeError("worker no emitió cell_result como última salida")
        return result

    def _complete_cell(self, run_id: str, cell: dict[str, Any], result: dict[str, Any]) -> None:
        status = str(result.get("status") or "error")
        if status == "blocked":
            result = {
                **result,
                "native_status": "blocked",
                "status": "error",
                "error_type": result.get("error_type") or "adapter_blocked",
            }
            status = "error"
        if status not in {"ok", "truncated", "error", "invalid", "cancelled"}:
            status = "error"
            result = {**result, "status": status, "error_type": "invalid_worker_status"}
        cell_dir = Path(self.store.get_run(run_id)["artifact_dir"]) / "cells" / cell["id"]
        cell_dir.mkdir(parents=True, exist_ok=True)
        if result.get("turns") is not None:
            payload = "".join(json.dumps(turn, ensure_ascii=False, sort_keys=True) + "\n" for turn in result["turns"])
            atomic_write_bytes(cell_dir / "turns.jsonl", payload.encode())
        result_path = atomic_write_json(cell_dir / "result.json", result)
        self.store.update_cell(
            cell["id"],
            state=status,
            summary_json=result,
            result_path=str(result_path),
            error_json=(
                {"type": result.get("error_type"), "message": result.get("error_message")}
                if status in {"error", "invalid"}
                else None
            ),
            finished_at=utc_now(),
        )
        progress = self.store.recompute_progress(run_id)
        self.store.update_run(run_id, current_cell_id=None)
        self.emit("cell_completed", {"status": status, "result": result, "progress": progress}, run_id, cell["id"])
        run = self.store.get_run(run_id)
        cells = self.store.get_cells(run_id)
        metrics = aggregate_run(run, cells)
        self.emit("metric_snapshot", metrics, run_id, cell["id"])
        if run and run.get("pause_requested"):
            self.store.update_run(run_id, state="paused")
            self.emit("run_state", {"state": "paused"}, run_id, None)

    def _adopt_existing_result(self, cell: dict[str, Any]) -> Optional[dict[str, Any]]:
        path = Path(cell["spec_json"]["artifact_dir"]) / "result.json"
        if not path.is_file():
            return None
        try:
            result = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if (
            result.get("benchmark") == cell["benchmark"]
            and result.get("task_id") == cell["task_id"]
            and result.get("strategy_id") == cell["strategy_id"]
            and int(result.get("seed", -1)) == int(cell["seed"])
        ):
            self.emit("warning", {"code": "adopted_atomic_result", "message": "Se recuperó una celda escrita antes del crash."}, cell["run_id"], cell["id"])
            return result
        return None

    def _finalize(self, run_id: str) -> None:
        run = self.store.update_run(run_id, state="finalizing", current_cell_id=None)
        self.emit("run_state", {"state": "finalizing"}, run_id, None)
        cells = self.store.get_cells(run_id)
        progress = self.store.recompute_progress(run_id)
        final_state = "completed_with_errors" if progress["failed_cells"] else "completed"
        finished_at = utc_now()
        final_run = {**run, "state": final_state, "finished_at": finished_at}
        metrics = aggregate_run(final_run, cells)
        artifact_dir = Path(run["artifact_dir"])
        atomic_write_json(artifact_dir / "metrics.json", metrics)
        records = [cell.get("summary_json") for cell in cells if cell.get("summary_json")]
        jsonl = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
        atomic_write_bytes(artifact_dir / "runs.jsonl", jsonl.encode())
        report = build_report(final_run, metrics, artifact_dir)
        self.store.update_run(run_id, state=final_state, finished_at=finished_at)
        self.emit(
            "artifact_ready",
            {"metrics": str(artifact_dir / "metrics.json"), "report": report["artifacts"]},
            run_id,
            None,
        )
        self.emit("run_state", {"state": final_state}, run_id, None)

    def _cancel_run(self, run_id: str) -> None:
        self.cancel_active(run_id)
        for cell in self.store.get_cells(run_id, states=["queued", "running"]):
            self.store.update_cell(
                cell["id"], state="cancelled", finished_at=utc_now(), error_json=None
            )
        self.store.recompute_progress(run_id)
        self.store.update_run(run_id, state="cancelled", current_cell_id=None, finished_at=utc_now())
        self.emit("run_state", {"state": "cancelled"}, run_id, None)

    def _cancelled_result(self, cell: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "status": "cancelled",
            "benchmark": cell["benchmark"],
            "task_id": cell["task_id"],
            "strategy_id": cell["strategy_id"],
            "seed": cell["seed"],
            "success": None,
            "score": None,
            "fidelity_pass": None,
            "turns": [],
        }


def _kill_after_grace(process: subprocess.Popen, grace_seconds: float) -> None:
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _fatal_scientific_error(result: dict[str, Any]) -> Optional[str]:
    """Distingue una tarea fallida de un protocolo científicamente inválido."""

    if result.get("fidelity_pass") is False:
        return str(
            result.get("error_message")
            or "La celda no pasó el gate de fidelidad de message_history_v3."
        )
    error_type = str(result.get("error_type") or "").lower()
    message = str(result.get("error_message") or "")
    searchable = f"{error_type} {message}".lower()
    fatal_markers = (
        "fidelity",
        "reasoning leak",
        "reasoning_leak",
        "first-turn",
        "first turn",
        "apply-template",
        "template canary",
        "template mismatch",
        "model mismatch",
        "wrong model",
        "modelo incompatible",
    )
    if any(marker in searchable for marker in fatal_markers):
        return message or error_type or "Gate científico fatal."
    return None
