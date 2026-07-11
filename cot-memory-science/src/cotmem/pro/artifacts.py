"""Crash-safe, append-auditable artifact storage for long Pro runs."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .schema import (
    CellResult,
    ExperimentCell,
    ExperimentManifest,
    WorkerEvent,
    stable_json,
)


class ArtifactConflictError(RuntimeError):
    """Raised when resume input differs from an already frozen artifact."""


class AtomicArtifactStore:
    """One portable artifact directory per run.

    Cells are the source of truth and are committed with ``os.replace``.  The
    aggregate ``runs.jsonl`` is rebuilt deterministically from complete cell
    files, so a crash cannot leave a duplicate scientific row on resume.
    Event/turn/model-call files are append-only operational logs.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.cells_dir = self.root / "cells"
        self.claims_dir = self.root / ".claims"
        self._append_lock = threading.Lock()

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def matrix_path(self) -> Path:
        return self.root / "matrix.json"

    def initialize(
        self,
        manifest: ExperimentManifest,
        cells: Iterable[ExperimentCell],
    ) -> None:
        manifest.validate()
        cell_list = list(cells)
        if any(cell.run_id != manifest.run_id for cell in cell_list):
            raise ValueError("Every cell must belong to the manifest run_id")
        if len({cell.cell_id for cell in cell_list}) != len(cell_list):
            raise ValueError("Duplicate cell ids")
        self.cells_dir.mkdir(parents=True, exist_ok=True)
        self.claims_dir.mkdir(parents=True, exist_ok=True)
        manifest_payload = manifest.to_dict()
        matrix_payload = {
            "protocol_version": manifest.protocol_version,
            "run_id": manifest.run_id,
            "manifest_sha256": manifest.digest,
            "n_cells": len(cell_list),
            "cells": [cell.to_dict() for cell in cell_list],
        }
        self._freeze_json(self.manifest_path, manifest_payload, "manifest")
        self._freeze_json(self.matrix_path, matrix_payload, "matrix")

    def load_manifest(self) -> ExperimentManifest:
        return ExperimentManifest.from_dict(_read_json(self.manifest_path))

    def load_matrix(self) -> list[ExperimentCell]:
        data = _read_json(self.matrix_path)
        return [ExperimentCell.from_dict(row) for row in data.get("cells") or ()]

    def result_path(self, cell_id: str) -> Path:
        return self.cells_dir / f"{_safe_id(cell_id)}.json"

    def is_complete(self, cell_id: str) -> bool:
        path = self.result_path(cell_id)
        if not path.exists():
            return False
        try:
            CellResult.from_dict(_read_json(path))
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False
        return True

    def completed_cell_ids(self) -> set[str]:
        return {cell.cell_id for cell in self.load_matrix() if self.is_complete(cell.cell_id)}

    def pending_cells(self) -> list[ExperimentCell]:
        return [cell for cell in self.load_matrix() if not self.is_complete(cell.cell_id)]

    def recover_stale_claims(self) -> list[str]:
        """Remove locks owned by dead PIDs; never steal a live worker's cell."""

        recovered: list[str] = []
        if not self.claims_dir.exists():
            return recovered
        for path in self.claims_dir.glob("*.lock"):
            try:
                owner = int(path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            try:
                os.kill(owner, 0)
            except ProcessLookupError:
                path.unlink(missing_ok=True)
                recovered.append(path.stem)
            except PermissionError:
                continue
        return recovered

    def try_claim(self, cell_id: str, *, owner: Optional[str] = None) -> bool:
        if self.is_complete(cell_id):
            return False
        self.claims_dir.mkdir(parents=True, exist_ok=True)
        path = self.claims_dir / f"{_safe_id(cell_id)}.lock"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(owner or os.getpid()))
            handle.flush()
            os.fsync(handle.fileno())
        return True

    def release_claim(self, cell_id: str) -> None:
        path = self.claims_dir / f"{_safe_id(cell_id)}.lock"
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def write_cell_result(self, result: CellResult) -> Path:
        result.validate()
        matrix = {cell.cell_id: cell for cell in self.load_matrix()}
        expected = matrix.get(result.cell_id)
        if expected is None:
            raise ValueError(f"Cell {result.cell_id} is not in the frozen matrix")
        identity = (
            expected.run_id,
            expected.group_id,
            expected.benchmark,
            expected.task_id,
            expected.strategy,
            int(expected.seed),
        )
        actual = (
            result.run_id,
            result.group_id,
            result.benchmark,
            result.task_id,
            result.strategy,
            int(result.seed),
        )
        if actual != identity:
            raise ValueError(f"Result identity does not match matrix cell {result.cell_id}")
        path = self.result_path(result.cell_id)
        payload = result.to_dict()
        if path.exists():
            current = _read_json(path)
            if current.get("cell_sha256") == payload.get("cell_sha256"):
                self.release_claim(result.cell_id)
                return path
            raise ArtifactConflictError(f"Cell {result.cell_id} already has a different result")
        _atomic_json(path, payload)
        self.release_claim(result.cell_id)
        return path

    def load_results(self) -> list[CellResult]:
        results: list[CellResult] = []
        for cell in self.load_matrix():
            path = self.result_path(cell.cell_id)
            if path.exists():
                results.append(CellResult.from_dict(_read_json(path)))
        return results

    def rebuild_runs_jsonl(self) -> Path:
        path = self.root / "runs.jsonl"
        results = self.load_results()
        rows = [result.to_dict() for result in results]
        _atomic_lines(path, (stable_json(row) for row in rows))
        model_rows = []
        turn_rows = []
        for result in results:
            identity = {
                "protocol_version": result.protocol_version,
                "run_id": result.run_id,
                "cell_id": result.cell_id,
                "group_id": result.group_id,
                "benchmark": result.benchmark,
                "task_id": result.task_id,
                "strategy": result.strategy,
                "seed": result.seed,
            }
            for index, call in enumerate(result.calls):
                model_rows.append({**identity, "call_index": index, **call.__dict__})
            for index, turn in enumerate(result.turns):
                turn_rows.append({**identity, "turn_index": index, **dict(turn)})
        _atomic_lines(self.root / "model_calls.jsonl", (stable_json(row) for row in model_rows))
        _atomic_lines(self.root / "turns.jsonl", (stable_json(row) for row in turn_rows))
        return path

    def append_event(self, event: WorkerEvent) -> Path:
        return self._append_jsonl("events.jsonl", event.to_dict())

    def append_turn(self, row: Mapping[str, Any]) -> Path:
        return self._append_jsonl("turns.jsonl", _with_protocol(row))

    def append_model_call(self, row: Mapping[str, Any]) -> Path:
        return self._append_jsonl("model_calls.jsonl", _with_protocol(row))

    def write_metrics(self, metrics: Mapping[str, Any]) -> Path:
        path = self.root / "metrics.json"
        _atomic_json(path, dict(metrics))
        return path

    def write_worker_result(self, result: CellResult) -> Path:
        """Compatibility artifact adopted by the control-plane scheduler after crashes."""

        result.validate()
        path = self.root / "result.json"
        payload = result.to_dict()
        if path.exists():
            current = _read_json(path)
            if current.get("cell_sha256") != payload.get("cell_sha256"):
                raise ArtifactConflictError("worker result.json differs from the committed cell")
            return path
        _atomic_json(path, payload)
        return path

    def verify_integrity(self) -> dict[str, Any]:
        errors: list[str] = []
        try:
            manifest = self.load_manifest()
            matrix = self.load_matrix()
        except Exception as exc:
            return {"ok": False, "errors": [f"metadata: {type(exc).__name__}: {exc}"]}
        if any(cell.run_id != manifest.run_id for cell in matrix):
            errors.append("matrix contains a foreign run_id")
        for cell in matrix:
            path = self.result_path(cell.cell_id)
            if not path.exists():
                continue
            try:
                result = CellResult.from_dict(_read_json(path))
                if result.cell_id != cell.cell_id:
                    errors.append(f"cell identity mismatch: {cell.cell_id}")
            except Exception as exc:
                errors.append(f"cell {cell.cell_id}: {type(exc).__name__}: {exc}")
        return {
            "ok": not errors,
            "errors": errors,
            "run_id": manifest.run_id,
            "n_cells": len(matrix),
            "n_complete": len(matrix) - len(self.pending_cells()),
        }

    def _freeze_json(self, path: Path, payload: Mapping[str, Any], label: str) -> None:
        if path.exists():
            current = _read_json(path)
            if stable_json(current) != stable_json(payload):
                raise ArtifactConflictError(f"Frozen {label} differs from resume input")
            return
        _atomic_json(path, payload)

    def _append_jsonl(self, filename: str, row: Mapping[str, Any]) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / filename
        line = stable_json(dict(row)) + "\n"
        with self._append_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return path


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def _atomic_lines(path: Path, lines: Iterable[str]) -> None:
    _atomic_text(path, "".join(line.rstrip("\n") + "\n" for line in lines))


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _safe_id(value: str) -> str:
    if not value or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in value):
        raise ValueError(f"Unsafe artifact id: {value!r}")
    return value


def _with_protocol(row: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out.setdefault("protocol_version", 2)
    return out
