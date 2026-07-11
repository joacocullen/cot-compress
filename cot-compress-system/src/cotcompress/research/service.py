"""Fachada del control plane: contratos HTTP sobre store/runtime/scheduler."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import stat
import subprocess
import tempfile
import threading
import uuid
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from cotcompress.compression.custom_strategy import validate_custom_strategy_fixture

from .artifacts import append_jsonl, atomic_write_bytes, atomic_write_json, stable_digest
from .broker import ModelBroker
from .catalog import BENCHMARKS, MODEL_PROFILE, catalog_payload
from .metrics import aggregate_run
from .report import build_report
from .runtime import RuntimeManager, SetupManager, build_readiness
from .scheduler import ResearchScheduler
from .schemas import (
    BrokerChatRequest,
    BenchmarkSelection,
    ExperimentConfig,
    ExperimentPatch,
    RunState,
    TERMINAL_RUN_STATES,
    ValidationIssue,
    ValidationResult,
)
from .settings import ResearchSettings
from .storage import ResearchStore, utc_now


class ResearchService:
    def __init__(self, settings: Optional[ResearchSettings] = None):
        self.settings = settings or ResearchSettings.from_env()
        self.settings.ensure_directories()
        self.store = ResearchStore(self.settings.database_path)
        self.runtime = RuntimeManager(self.settings)
        self.setup = SetupManager(self.settings, self.store)
        self.broker = ModelBroker(self.settings, self.runtime)
        self._export_lock = threading.Lock()
        self.scheduler = ResearchScheduler(
            settings=self.settings,
            store=self.store,
            runtime=self.runtime,
            emit=self.emit,
        )
        recovered = self.store.recover_interrupted()
        for run_id in recovered:
            self.emit(
                "warning",
                {
                    "code": "server_recovery",
                    "message": "El control plane se reinició; las celdas incompletas volvieron a la cola.",
                },
                run_id,
                None,
            )
        self.scheduler.start()
        if recovered:
            self.scheduler.notify()

    def shutdown(self) -> None:
        self.scheduler.shutdown()

    # -- catálogo/readiness -------------------------------------------------

    def catalog(self) -> dict[str, Any]:
        return catalog_payload()

    def readiness(self) -> dict[str, Any]:
        return build_readiness(self.settings, self.runtime)

    # -- drafts -------------------------------------------------------------

    def create_experiment(self, config: ExperimentConfig) -> dict[str, Any]:
        row = self.store.create_experiment(str(uuid.uuid4()), config.model_dump(mode="json"))
        return self._present_experiment(row)

    def list_experiments(self) -> list[dict[str, Any]]:
        return [self._present_experiment(row) for row in self.store.list_experiments()]

    def get_experiment(self, experiment_id: str) -> Optional[dict[str, Any]]:
        row = self.store.get_experiment(experiment_id)
        return self._present_experiment(row) if row else None

    def patch_experiment(self, experiment_id: str, patch: ExperimentPatch) -> Optional[dict[str, Any]]:
        current = self.store.get_experiment(experiment_id)
        if not current:
            return None
        merged = {
            **current["config_json"],
            **patch.model_dump(mode="json", exclude_unset=True),
        }
        config = ExperimentConfig.model_validate(merged)
        row = self.store.update_experiment(experiment_id, config.model_dump(mode="json"))
        return self._present_experiment(row) if row else None

    def delete_experiment(self, experiment_id: str) -> bool:
        return self.store.delete_experiment(experiment_id)

    def validate_experiment(self, experiment_id: str) -> ValidationResult:
        row = self.store.get_experiment(experiment_id)
        if not row:
            raise KeyError(experiment_id)
        return self.validate_config(ExperimentConfig.model_validate(row["config_json"]))

    def validate_config(self, config: ExperimentConfig) -> ValidationResult:
        issues: list[ValidationIssue] = []
        expanded: dict[str, list[str]] = {}
        for selection in config.benchmarks:
            try:
                tasks = self._expand_tasks(selection, execution_mode=config.execution_mode)
            except ValueError as exc:
                tasks = []
                issues.append(
                    ValidationIssue(
                        level="blocker",
                        code="tasks_not_frozen",
                        message=str(exc),
                        benchmark=selection.id,
                    )
                )
            expanded[selection.id] = tasks
            if not tasks:
                issues.append(
                    ValidationIssue(
                        level="blocker",
                        code="empty_task_selection",
                        message="La selección no contiene tareas.",
                        benchmark=selection.id,
                    )
                )
        for strategy in config.strategies:
            if strategy.kind != "custom":
                continue
            custom_error = validate_custom_strategy_fixture(strategy.code or "")
            if custom_error:
                issues.append(
                    ValidationIssue(
                        level="blocker",
                        code="invalid_custom_fixture",
                        message=f"{strategy.id}: {custom_error}",
                    )
                )
        if config.execution_mode == "real":
            readiness = self.readiness()
            selected_ids = {selection.id for selection in config.benchmarks}
            for check in readiness["checks"]:
                relevant = check["id"] in {"python", "uv", "llama_cpp", "model", "memory", "disk"}
                relevant = relevant or check["id"] in {f"benchmark:{item}" for item in selected_ids}
                if relevant and check["status"] == "blocked":
                    issues.append(
                        ValidationIssue(
                            level="blocker",
                            code=f"readiness:{check['id']}",
                            message=check["detail"],
                        )
                    )
            runtime = self.runtime.status()
            if not runtime["healthy"]:
                issues.append(
                    ValidationIssue(
                        level="blocker",
                        code="runtime_not_running",
                        message="Iniciá llama.cpp antes de lanzar una corrida real.",
                    )
                )
        else:
            issues.append(
                ValidationIssue(
                    level="info",
                    code="fake_mode",
                    message="La corrida fake valida el producto, no produce evidencia científica.",
                )
            )
        task_count = sum(len(tasks) for tasks in expanded.values())
        total_cells = task_count * len(config.seeds) * len(config.strategies)
        per_cell_disk = (
            20 * 1024 * 1024
            if any(selection.id == "terminal_bench" for selection in config.benchmarks)
            else 5 * 1024 * 1024
        ) if config.execution_mode == "real" else 64 * 1024
        return ValidationResult(
            valid=not any(issue.level == "blocker" for issue in issues),
            total_cells=total_cells,
            task_count=task_count,
            issues=issues,
            expanded_tasks=expanded,
            estimated_seconds=(total_cells * (0.15 if config.execution_mode == "fake" else 600.0)),
            estimated_disk_bytes=total_cells * per_cell_disk,
        )

    # -- runs ---------------------------------------------------------------

    def launch_run(self, experiment_id: str) -> dict[str, Any]:
        experiment = self.store.get_experiment(experiment_id)
        if not experiment:
            raise KeyError(experiment_id)
        config = ExperimentConfig.model_validate(experiment["config_json"])
        validation = self.validate_config(config)
        if not validation.valid:
            raise ValueError(json.dumps(validation.model_dump(mode="json"), ensure_ascii=False))
        run_id = str(uuid.uuid4())
        artifact_dir = self.settings.artifact_root / run_id
        artifact_dir.mkdir(parents=True, exist_ok=False)
        runtime = self.runtime.status(refresh=False)
        loaded_profile = runtime.get("profile") or MODEL_PROFILE
        manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "created_at": utc_now(),
            "protocol": config.protocol,
            "experiment": config.model_dump(mode="json"),
            "expanded_tasks": validation.expanded_tasks,
            "model": {
                **loaded_profile,
                "path": runtime.get("model_path"),
            },
            "llama_cpp": {
                "backend": "llama.cpp",
                "base_url": self.settings.llama_base_url,
                "model_broker_url": (
                    f"{self.settings.control_base_url}/api/research/internal/model/chat"
                ),
                "capabilities": runtime.get("capabilities"),
                "command": runtime.get("command"),
                "template_validation": runtime.get("template_validation"),
            },
            "user_sim_model": (
                loaded_profile["id"]
                if any(selection.id == "tau2_bench" for selection in config.benchmarks)
                else None
            ),
            "benchmarks": {
                selection.id: {
                    "commit": BENCHMARKS[selection.id]["commit"],
                    "repo": BENCHMARKS[selection.id]["repo"],
                }
                for selection in config.benchmarks
            },
            "product_git_commit": _git_commit(Path(__file__).resolve().parents[4]),
            "machine": {
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
        }
        manifest_hash = stable_digest(manifest)
        manifest["manifest_hash"] = manifest_hash
        atomic_write_json(artifact_dir / "manifest.json", manifest)
        cells = self._build_cells(run_id, artifact_dir, config, validation.expanded_tasks)
        self.store.create_run(
            run={
                "id": run_id,
                "experiment_id": experiment_id,
                "state": RunState.QUEUED.value,
                "manifest_hash": manifest_hash,
                "manifest_json": manifest,
                "artifact_dir": str(artifact_dir),
            },
            cells=cells,
        )
        self.emit(
            "run_created",
            {"state": "queued", "total_cells": len(cells), "manifest_hash": manifest_hash},
            run_id,
            None,
        )
        self.scheduler.notify()
        return self._present_run(self.store.get_run(run_id, include_cells=True))

    def list_runs(self) -> list[dict[str, Any]]:
        return [self._present_run(row) for row in self.store.list_runs()]

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        row = self.store.get_run(run_id, include_cells=True)
        return self._present_run(row) if row else None

    def pause_run(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        if run["state"] in TERMINAL_RUN_STATES or run["state"] == "paused":
            return self._present_run(run)
        updated = self.store.update_run(run_id, state="pause_requested", pause_requested=1)
        self.emit("run_state", {"state": "pause_requested"}, run_id, None)
        self.scheduler.notify()
        return self._present_run(updated)

    def resume_run(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        if run["state"] != "paused":
            raise ValueError("solo una corrida pausada se puede reanudar")
        updated = self.store.update_run(run_id, state="queued", pause_requested=0)
        self.emit("run_state", {"state": "queued", "resumed": True}, run_id, None)
        self.scheduler.notify()
        return self._present_run(updated)

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        if run["state"] in TERMINAL_RUN_STATES:
            return self._present_run(run)
        updated = self.store.update_run(run_id, state="cancelling", cancel_requested=1)
        self.emit("run_state", {"state": "cancelling"}, run_id, None)
        self.scheduler.cancel_active(run_id)
        self.scheduler.notify()
        return self._present_run(updated)

    def retry_failed(self, run_id: str) -> dict[str, Any]:
        self._require_run(run_id)
        count = self.store.retry_failed_cells(run_id)
        if not count:
            raise ValueError("la corrida no tiene celdas fallidas para reintentar")
        self.store.recompute_progress(run_id)
        self.emit("run_state", {"state": "queued", "retried_cells": count}, run_id, None)
        self.scheduler.notify()
        return self.get_run(run_id)

    # -- read models --------------------------------------------------------

    def results(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        cells = self.store.get_cells(run_id)
        records = [cell["summary_json"] for cell in cells if cell.get("summary_json")]
        return {
            "run_id": run_id,
            "state": run["state"],
            "records": records,
            "status_counts": dict(Counter(cell["state"] for cell in cells)),
            "artifact_dir": run["artifact_dir"],
        }

    def metrics(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        return aggregate_run(run, self.store.get_cells(run_id))

    def report(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        artifact_dir = Path(run["artifact_dir"])
        report_path = artifact_dir / "report.json"
        report_files = [report_path, artifact_dir / "report.html", artifact_dir / "report.md"]
        if all(path.is_file() for path in report_files):
            try:
                cached = json.loads(report_path.read_text())
            except (OSError, json.JSONDecodeError):
                cached = None
            is_terminal = run["state"] in TERMINAL_RUN_STATES
            if cached and cached.get("ready") == is_terminal and is_terminal:
                return cached
        return build_report(run, self.metrics(run_id), artifact_dir)

    def export_results_json(self, run_id: str) -> Path:
        """Materializa un snapshot legible de los resultados para descarga."""
        run = self._require_run(run_id)
        if run["state"] not in TERMINAL_RUN_STATES:
            raise ValueError("los resultados finales se descargan cuando termina la corrida")
        snapshot = {"schema_version": 2, **self.results(run_id)}
        snapshot.pop("artifact_dir", None)
        return atomic_write_json(Path(run["artifact_dir"]) / "results.json", snapshot)

    def report_artifact(self, run_id: str, format: str, *, require_terminal: bool = False) -> Path:
        """Devuelve un artifact de reporte ya materializado desde el directorio de la corrida."""
        filenames = {"json": "report.json", "html": "report.html", "markdown": "report.md"}
        if format not in filenames:
            raise ValueError(f"formato de reporte desconocido: {format}")
        run = self._require_run(run_id)
        if require_terminal and run["state"] not in TERMINAL_RUN_STATES:
            raise ValueError("el reporte final se descarga cuando termina la corrida")
        self.report(run_id)
        path = Path(run["artifact_dir"]) / filenames[format]
        if not path.is_file():
            raise RuntimeError(f"no se pudo materializar {filenames[format]}")
        return path

    async def generate_narrative(self, run_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        if run["state"] not in {"completed", "completed_with_errors"}:
            raise ValueError("la narrativa solo se genera para una corrida terminada")
        if not self.runtime.status()["healthy"]:
            raise RuntimeError("llama.cpp no está listo para generar la narrativa opcional")
        metrics = self.metrics(run_id)
        metric_values: dict[str, float] = {}
        for benchmark, benchmark_rows in metrics.get("by_benchmark", {}).items():
            for strategy, row in benchmark_rows.get("by_strategy", {}).items():
                for field in (
                    "success_rate",
                    "mean_score",
                    "mean_total_tokens",
                    "mean_latency_ms",
                    "cache_hit_rate",
                ):
                    value = row.get(field)
                    if isinstance(value, (int, float)):
                        metric_values[f"{benchmark}.{strategy}.{field}"] = float(value)
        if not metric_values:
            raise ValueError("no hay métricas verificadas para narrar")
        schema = {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string"},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "metric_id": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["metric_id", "text"],
                        "additionalProperties": False,
                    },
                },
                "caveats": {"type": "array", "items": {"type": "string"}},
                "next_steps": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["executive_summary", "findings", "caveats", "next_steps"],
            "additionalProperties": False,
        }
        prompt = (
            "Redactá una síntesis breve en español usando solamente el fact-sheet JSON. "
            "Cada hallazgo debe referenciar un metric_id exacto. No escribas cifras en el texto: "
            "la interfaz las agrega desde metric_values. No declares causalidad ni significancia "
            "si el fact-sheet no lo dice. Devolvé únicamente JSON válido con el schema pedido.\n\n"
            + json.dumps(
                {"gate": metrics["gate"], "metric_values": metric_values},
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        response = await self.broker.chat(
            BrokerChatRequest(
                run_id=run_id,
                actor="report",
                strategy_id="report_narrative",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=900,
                temperature=0.2,
                think=False,
                freeze_first_turn=False,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "research_narrative", "strict": True, "schema": schema},
                },
            )
        )
        narrative = _extract_json_object(response.get("content") or "")
        _validate_narrative(narrative, metric_values)
        result = {
            "run_id": run_id,
            "generated_at": utc_now(),
            **narrative,
            "metric_values": metric_values,
        }
        atomic_write_json(Path(run["artifact_dir"]) / "narrative.json", result)
        return result

    def trace(self, run_id: str, cell_id: str) -> dict[str, Any]:
        run = self._require_run(run_id)
        cell = self.store.get_cell(cell_id)
        if not cell or cell["run_id"] != run_id:
            raise KeyError(cell_id)
        cell_dir = Path(run["artifact_dir"]) / "cells" / cell_id
        turns = _read_jsonl(cell_dir / "turns.jsonl")
        model_calls = _read_jsonl(cell_dir / "model_calls.jsonl")
        return {
            "run_id": run_id,
            "cell_id": cell_id,
            "record": cell.get("summary_json"),
            "turns": turns,
            "model_calls": model_calls,
            "artifact_paths": {
                "result": cell.get("result_path"),
                "turns": str(cell_dir / "turns.jsonl") if (cell_dir / "turns.jsonl").exists() else None,
                "model_calls": str(cell_dir / "model_calls.jsonl") if (cell_dir / "model_calls.jsonl").exists() else None,
            },
        }

    def export_zip(self, run_id: str) -> Path:
        run = self._require_run(run_id)
        if run["state"] not in TERMINAL_RUN_STATES:
            raise ValueError("el bundle reproducible se descarga cuando termina la corrida")
        with self._export_lock:
            self.export_results_json(run_id)
            self.report(run_id)
            return self._build_export_zip(run_id, Path(run["artifact_dir"]).resolve())

    def _build_export_zip(self, run_id: str, root: Path) -> Path:
        target = root / f"cotcompress-{run_id}.zip"
        prefix = f".{target.name}."
        bundle_manifest = root / "bundle_manifest.json"

        def bundle_files() -> list[Path]:
            files: list[Path] = []
            for path in sorted(root.rglob("*")):
                is_export_temp = (
                    path.parent == root
                    and path.name.startswith(prefix)
                    and path.name.endswith(".tmp")
                )
                if (
                    not path.is_file()
                    or path.is_symlink()
                    or path == target
                    or path == bundle_manifest
                    or is_export_temp
                ):
                    continue
                try:
                    resolved = path.resolve(strict=True)
                except OSError:
                    continue
                if root not in resolved.parents:
                    continue
                files.append(path)
            return files

        files = bundle_files()
        fd, temporary_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=root)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            manifest_entries = []
            with zipfile.ZipFile(
                temporary,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as archive:
                for path in files:
                    relative = path.relative_to(root).as_posix()
                    info = zipfile.ZipInfo(relative, date_time=(2026, 7, 11, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o644 << 16
                    digest = hashlib.sha256()
                    byte_count = 0
                    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                    source_fd = os.open(path, flags)
                    try:
                        if not stat.S_ISREG(os.fstat(source_fd).st_mode):
                            raise ValueError(f"artifact no regular: {relative}")
                        with os.fdopen(source_fd, "rb") as source:
                            source_fd = -1
                            with archive.open(info, "w", force_zip64=True) as destination:
                                while chunk := source.read(1024 * 1024):
                                    destination.write(chunk)
                                    digest.update(chunk)
                                    byte_count += len(chunk)
                    finally:
                        if source_fd >= 0:
                            os.close(source_fd)
                    manifest_entries.append(
                        {
                            "path": relative,
                            "bytes": byte_count,
                            "sha256": digest.hexdigest(),
                        }
                    )

                manifest = {
                    "bundle_schema_version": 1,
                    "run_id": run_id,
                    "files": manifest_entries,
                }
                manifest_bytes = (
                    json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
                ).encode()
                manifest_info = zipfile.ZipInfo(
                    "bundle_manifest.json",
                    date_time=(2026, 7, 11, 0, 0, 0),
                )
                manifest_info.compress_type = zipfile.ZIP_DEFLATED
                manifest_info.external_attr = 0o644 << 16
                archive.writestr(manifest_info, manifest_bytes)
            atomic_write_bytes(bundle_manifest, manifest_bytes)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def compare(self, run_ids: list[str]) -> dict[str, Any]:
        if not 2 <= len(run_ids) <= 8:
            raise ValueError("compare requiere entre 2 y 8 run_id")
        runs = [self._require_run(run_id) for run_id in run_ids]
        reference = runs[0]["manifest_json"]
        confounders: list[str] = []
        paths = [
            ("protocol", lambda m: m.get("protocol")),
            (
                "model",
                lambda m: (
                    (m.get("model") or {}).get("id"),
                    (m.get("model") or {}).get("sha256"),
                ),
            ),
            ("quantization", lambda m: (m.get("model") or {}).get("quantization")),
            (
                "chat_template",
                lambda m: (m.get("model") or {}).get("chat_template"),
            ),
            ("backend", lambda m: (m.get("llama_cpp") or {}).get("backend")),
            ("benchmarks", lambda m: m.get("benchmarks")),
            ("tasks", lambda m: m.get("expanded_tasks")),
            ("user_sim_model", lambda m: m.get("user_sim_model")),
        ]
        for label, getter in paths:
            if any(getter(run["manifest_json"]) != getter(reference) for run in runs[1:]):
                confounders.append(label)
        return {
            "run_ids": run_ids,
            "compatible": not confounders,
            "confounders": confounders,
            "paired_enabled": not confounders,
            "runs": [
                {"run": self._present_run(run), "metrics": self.metrics(run["id"])} for run in runs
            ],
        }

    def import_bundle(self, request: dict[str, Any]) -> dict[str, Any]:
        source = Path(request["path"]).expanduser().resolve()
        records_path = source
        source_manifest: dict[str, Any] = {}
        if source.is_dir():
            for candidate in (
                source / "traces" / "runs.json",
                source / "runs.jsonl",
                source / "results.jsonl",
            ):
                if candidate.is_file():
                    records_path = candidate
                    break
            else:
                raise ValueError("el bundle no contiene traces/runs.json ni runs/results.jsonl")
            try:
                source_manifest = json.loads((source / "manifest.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                source_manifest = {}
        if not records_path.is_file():
            raise ValueError("la ruta de importación no existe")
        if records_path.suffix == ".jsonl":
            raw_records = _read_jsonl(records_path)
        else:
            loaded = json.loads(records_path.read_text())
            raw_records = loaded if isinstance(loaded, list) else loaded.get("records", [])
        if not raw_records:
            raise ValueError("el bundle no contiene registros")
        if len(raw_records) > 10_000:
            raise ValueError("el bundle excede el límite local de 10.000 registros")

        normalized = [self._normalize_imported_record(row, request) for row in raw_records]
        strategies = sorted({row["strategy_id"] for row in normalized})
        benchmark_ids = sorted({row["benchmark"] for row in normalized})
        baseline = "answer_only" if "answer_only" in strategies else strategies[0]
        experiment_config = {
            "name": request.get("label") or f"Import · {records_path.stem}",
            "hypothesis": "",
            "notes": "Bundle importado; no editable como corrida nativa.",
            "baseline": baseline,
            "seeds": sorted({int(row["seed"]) for row in normalized}),
            "benchmarks": [{"id": benchmark, "preset": "manual", "task_ids": []} for benchmark in benchmark_ids],
            "strategies": [{"id": strategy, "kind": "canonical"} for strategy in strategies],
            "generation": {},
            "execution_mode": "real",
            "protocol": "imported",
        }
        experiment = self.store.create_experiment(str(uuid.uuid4()), experiment_config)
        run_id = str(uuid.uuid4())
        artifact_dir = self.settings.artifact_root / run_id
        artifact_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "created_at": utc_now(),
            "imported": True,
            "source_path": str(records_path),
            "source_manifest": source_manifest,
            "provenance": request.get("provenance") or {},
            "experiment": experiment_config,
            "model": {"id": request.get("model") or "unknown"},
            "protocol": "imported",
            "expanded_tasks": {
                benchmark: sorted({row["task_id"] for row in normalized if row["benchmark"] == benchmark})
                for benchmark in benchmark_ids
            },
        }
        manifest_hash = stable_digest(manifest)
        manifest["manifest_hash"] = manifest_hash
        atomic_write_json(artifact_dir / "manifest.json", manifest)
        cells = []
        for ordinal, record in enumerate(normalized):
            cell_id = str(uuid.uuid4())
            cells.append(
                {
                    "id": cell_id,
                    "group_id": stable_digest(
                        {"benchmark": record["benchmark"], "task": record["task_id"], "seed": record["seed"]}
                    )[:24],
                    "ordinal": ordinal,
                    "benchmark": record["benchmark"],
                    "task_id": record["task_id"],
                    "strategy_id": record["strategy_id"],
                    "seed": record["seed"],
                    "state": record["status"],
                    "spec_json": {"execution_mode": "imported", "artifact_dir": str(artifact_dir / "cells" / cell_id)},
                }
            )
        self.store.create_run(
            run={
                "id": run_id,
                "experiment_id": experiment["id"],
                "state": "completed",
                "manifest_hash": manifest_hash,
                "manifest_json": manifest,
                "artifact_dir": str(artifact_dir),
            },
            cells=cells,
        )
        for cell, record in zip(cells, normalized):
            cell_dir = Path(cell["spec_json"]["artifact_dir"])
            result_path = atomic_write_json(cell_dir / "result.json", record)
            self.store.update_cell(
                cell["id"],
                state=record["status"],
                summary_json=record,
                result_path=str(result_path),
                finished_at=utc_now(),
            )
        progress = self.store.recompute_progress(run_id)
        state = "completed_with_errors" if progress["failed_cells"] else "completed"
        run = self.store.update_run(run_id, state=state, started_at=utc_now(), finished_at=utc_now())
        metrics = aggregate_run(run, self.store.get_cells(run_id))
        atomic_write_json(artifact_dir / "metrics.json", metrics)
        build_report(run, metrics, artifact_dir)
        self.emit("run_created", {"state": state, "imported": True}, run_id, None)
        return self.get_run(run_id)

    # -- events -------------------------------------------------------------

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        run_id: Optional[str],
        cell_id: Optional[str],
    ) -> dict[str, Any]:
        event = self.store.append_event(
            event_type=event_type,
            payload=payload,
            run_id=run_id,
            cell_id=cell_id,
        )
        if run_id:
            run = self.store.get_run(run_id)
            if run:
                append_jsonl(Path(run["artifact_dir"]) / "events.jsonl", event)
        return event

    # -- helpers ------------------------------------------------------------

    def _expand_tasks(self, selection: BenchmarkSelection, *, execution_mode: str) -> list[str]:
        if selection.preset == "manual":
            if not selection.task_ids:
                raise ValueError("el preset manual requiere task_ids explícitos")
            tasks = list(selection.task_ids)
        elif selection.preset == "smoke":
            tasks = list(
                selection.task_ids or BENCHMARKS[selection.id]["presets"]["smoke"]
            )
        elif selection.preset == "validated":
            if selection.id == "mtr_bench" and execution_mode == "real":
                tasks = self._discover_tasks(
                    selection.id,
                    {"category": "information_query", "limit": 10},
                )
            else:
                tasks = list(BENCHMARKS[selection.id]["presets"]["validated"])
        elif selection.preset == "sample":
            if not selection.n_tasks:
                raise ValueError("el preset sample requiere n_tasks")
            population = self._discover_tasks(selection.id, {"all": True})
            if selection.n_tasks > len(population):
                raise ValueError("n_tasks excede el benchmark instalado; elegí un N menor")
            tasks = random.Random(selection.sample_seed).sample(population, selection.n_tasks)
        elif selection.preset == "complete":
            tasks = self._discover_tasks(selection.id, {"all": True})
        else:
            raise ValueError(f"preset desconocido: {selection.preset}")
        if selection.n_tasks and selection.preset != "sample":
            tasks = tasks[: selection.n_tasks]
        if len(tasks) != len(set(tasks)):
            raise ValueError("la selección contiene task_ids duplicados")
        return tasks

    def _discover_tasks(
        self,
        benchmark_id: str,
        selector: dict[str, Any],
    ) -> list[str]:
        """Ask the benchmark's isolated worker to enumerate exact IDs."""

        python = self.settings.env_dir / benchmark_id / "bin" / "python"
        checkout = self.settings.benchmark_dir / benchmark_id
        if not python.is_file() or not checkout.is_dir():
            raise ValueError(
                f"{benchmark_id} debe prepararse en Entorno antes de materializar tareas"
            )
        command = [
            str(python),
            "-m",
            "cotmem.pro.task_catalog",
            "--benchmark",
            benchmark_id,
            "--checkout",
            str(checkout),
            "--selector",
            json.dumps(selector, sort_keys=True),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip().splitlines()[-1:] or ["sin detalle"]
            raise ValueError(
                f"no se pudieron materializar tareas de {benchmark_id}: {detail[0]}"
            )
        for line in reversed(completed.stdout.splitlines()):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
                if not payload:
                    break
                return payload
        raise ValueError(f"{benchmark_id} no devolvió una lista JSON de task IDs")

    def _build_cells(
        self,
        run_id: str,
        artifact_dir: Path,
        config: ExperimentConfig,
        expanded: dict[str, list[str]],
    ) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        ordinal = 0
        strategies = {strategy.id: strategy for strategy in config.strategies}
        for selection in config.benchmarks:
            for task_id in expanded[selection.id]:
                for seed in config.seeds:
                    group_id = stable_digest(
                        {"benchmark": selection.id, "task_id": task_id, "seed": seed}
                    )[:24]
                    order = list(strategies)
                    random.Random(int(group_id, 16)).shuffle(order)
                    for strategy_id in order:
                        strategy = strategies[strategy_id]
                        cell_id = str(uuid.uuid4())
                        cell_dir = artifact_dir / "cells" / cell_id
                        spec = {
                            "cell_id": cell_id,
                            "group_id": group_id,
                            "ordinal": ordinal,
                            "benchmark": selection.id,
                            "task_id": task_id,
                            "strategy": strategy.model_dump(mode="json"),
                            "seed": seed,
                            "generation": config.generation.model_dump(mode="json"),
                            "execution_mode": config.execution_mode,
                            "artifact_dir": str(cell_dir),
                        }
                        cells.append(
                            {
                                "id": cell_id,
                                "group_id": group_id,
                                "ordinal": ordinal,
                                "benchmark": selection.id,
                                "task_id": task_id,
                                "strategy_id": strategy_id,
                                "seed": seed,
                                "state": "queued",
                                "spec_json": spec,
                            }
                        )
                        ordinal += 1
        return cells

    def _normalize_imported_record(self, row: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        strategy = str(row.get("strategy_id") or row.get("condition") or row.get("arm") or "answer_only")
        strategy = {
            "preserve": "full_cot",
            "preserve_thinking": "full_cot",
            "visible_history": "answer_only",
        }.get(strategy, strategy.replace("compress:", ""))
        if strategy not in {"full_cot", "structured", "summary", "caveman", "answer_only", "discard"}:
            strategy = "answer_only"
        benchmark = str(request.get("benchmark") or row.get("benchmark") or "tau2_bench")
        aliases = {"tau2-airline": "tau2_bench", "toolsandbox": "tool_sandbox_official", "mtr": "mtr_bench", "tb2-harbor": "terminal_bench"}
        benchmark = aliases.get(benchmark, benchmark)
        if benchmark not in BENCHMARKS:
            raise ValueError(f"benchmark importado desconocido: {benchmark}")
        memory = row.get("memory") or {}
        latency = row.get("latency") or {}
        status = str(row.get("status") or ("error" if row.get("error_type") else "ok"))
        if status not in {"ok", "truncated", "error", "invalid"}:
            status = "error"
        prompt_tokens = row.get("prompt_tokens", memory.get("input_tokens_total"))
        completion_tokens = row.get("completion_tokens", memory.get("output_tokens_total"))
        return {
            "schema_version": 2,
            "status": status,
            "benchmark": benchmark,
            "task_id": str(row.get("task_id") or row.get("task") or "unknown"),
            "strategy_id": strategy,
            "seed": int(row.get("seed") or 0),
            "success": row.get("success"),
            "score": row.get("score", row.get("reward")),
            "official_score": row.get("official_score", row.get("reward")),
            "fidelity_pass": bool(row.get("fidelity_pass", False)),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": row.get("total_tokens") or ((prompt_tokens or 0) + (completion_tokens or 0)),
            "cache_n": row.get("cache_n", 0),
            "prompt_n": row.get("prompt_n", prompt_tokens),
            "latency_ms": row.get("latency_ms") or ((latency.get("duration_sec") or 0) * 1000),
            "error_type": row.get("error_type"),
            "error_message": row.get("error_message"),
            "turns": [],
            "meta": {"imported": True, "source": row},
        }

    def _present_experiment(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "config": row["config_json"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _present_run(self, row: dict[str, Any]) -> dict[str, Any]:
        cells = row.get("cells") or self.store.get_cells(row["id"])
        counts = Counter(cell["state"] for cell in cells)
        total = int(row["total_cells"] or 0)
        durations = [
            duration
            for cell in cells
            if (duration := _duration_seconds(cell.get("started_at"), cell.get("finished_at")))
            is not None
        ]
        remaining = max(0, total - int(row["completed_cells"] or 0))
        eta_low, eta_high = _eta_range(durations, remaining)
        elapsed = _duration_seconds(
            row.get("started_at"),
            row.get("finished_at") or datetime.now(timezone.utc).isoformat(),
        )
        result = {
            "id": row["id"],
            "experiment_id": row["experiment_id"],
            "state": row["state"],
            "manifest_hash": row["manifest_hash"],
            "artifact_dir": row["artifact_dir"],
            "total_cells": total,
            "completed_cells": row["completed_cells"],
            "failed_cells": row["failed_cells"],
            "pause_requested": row["pause_requested"],
            "cancel_requested": row["cancel_requested"],
            "current_cell_id": row.get("current_cell_id"),
            "error": row.get("error_json"),
            "created_at": row["created_at"],
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "updated_at": row["updated_at"],
            "progress": {
                "fraction": (row["completed_cells"] / total) if total else 0.0,
                "elapsed_seconds": elapsed,
                "eta_low_seconds": eta_low,
                "eta_high_seconds": eta_high,
                "eta_sample_cells": len(durations),
                **{state: counts.get(state, 0) for state in ("queued", "running", "ok", "truncated", "error", "invalid", "cancelled")},
            },
            "manifest": row["manifest_json"],
        }
        if "cells" in row:
            result["cells"] = [
                {
                    "id": cell["id"],
                    "group_id": cell["group_id"],
                    "ordinal": cell["ordinal"],
                    "benchmark": cell["benchmark"],
                    "task_id": cell["task_id"],
                    "strategy_id": cell["strategy_id"],
                    "seed": cell["seed"],
                    "state": cell["state"],
                    "attempt": cell["attempt"],
                    "summary": cell.get("summary_json"),
                    "error": cell.get("error_json"),
                    "result_path": cell.get("result_path"),
                    "started_at": cell.get("started_at"),
                    "finished_at": cell.get("finished_at"),
                }
                for cell in cells
            ]
        return result

    def _require_run(self, run_id: str) -> dict[str, Any]:
        run = self.store.get_run(run_id)
        if not run:
            raise KeyError(run_id)
        return run


_SERVICE: Optional[ResearchService] = None
_SERVICE_LOCK = threading.Lock()


def get_research_service() -> ResearchService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = ResearchService()
        return _SERVICE


def reset_research_service_for_tests(settings: Optional[ResearchSettings] = None) -> ResearchService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            _SERVICE.shutdown()
        _SERVICE = ResearchService(settings=settings)
        return _SERVICE


def shutdown_research_service() -> None:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            _SERVICE.shutdown()
            _SERVICE = None


def _git_commit(path: Path) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True, timeout=5
        ).strip()
    except Exception:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _extract_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I | re.S)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("la narrativa del modelo no es JSON válido") from exc
    if not isinstance(parsed, dict):
        raise ValueError("la narrativa del modelo debe ser un objeto JSON")
    return parsed


def _validate_narrative(narrative: dict[str, Any], metric_values: dict[str, float]) -> None:
    required = {"executive_summary", "findings", "caveats", "next_steps"}
    if set(narrative) != required:
        raise ValueError("la narrativa no respeta el schema cerrado")
    if not isinstance(narrative["executive_summary"], str):
        raise ValueError("executive_summary inválido")
    if not isinstance(narrative["findings"], list) or not isinstance(narrative["caveats"], list) or not isinstance(narrative["next_steps"], list):
        raise ValueError("listas de narrativa inválidas")
    texts = [narrative["executive_summary"]]
    for finding in narrative["findings"]:
        if not isinstance(finding, dict) or set(finding) != {"metric_id", "text"}:
            raise ValueError("hallazgo inválido")
        if finding["metric_id"] not in metric_values:
            raise ValueError(f"metric_id inventado: {finding['metric_id']}")
        texts.append(str(finding["text"]))
    texts.extend(str(value) for value in narrative["caveats"])
    texts.extend(str(value) for value in narrative["next_steps"])
    if any(re.search(r"\d", text) for text in texts):
        raise ValueError("la narrativa incluyó cifras libres; se rechaza para evitar alucinaciones")


def _duration_seconds(start: Any, end: Any) -> Optional[float]:
    if not start or not end:
        return None
    try:
        start_at = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        end_at = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (end_at - start_at).total_seconds())


def _eta_range(durations: list[float], remaining_cells: int) -> tuple[Optional[float], Optional[float]]:
    if len(durations) < 3 or remaining_cells <= 0:
        return None, None
    ordered = sorted(max(0.0, float(value)) for value in durations)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(len(ordered) - 1, lower + 1)
        weight = position - lower
        return ordered[lower] * (1 - weight) + ordered[upper] * weight

    return percentile(0.25) * remaining_cells, percentile(0.75) * remaining_cells
