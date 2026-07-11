"""SQLite WAL versionado para drafts, corridas, celdas y eventos replayables."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool


SCHEMA_VERSION = 1
_JSON_FIELDS = {
    "config_json",
    "manifest_json",
    "summary_json",
    "error_json",
    "payload_json",
    "request_json",
    "progress_json",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ResearchStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            f"sqlite+pysqlite:///{self.path}",
            connect_args={"check_same_thread": False, "timeout": 30},
            poolclass=NullPool,
        )

        @event.listens_for(self.engine, "connect")
        def _configure_sqlite(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=FULL")
                cursor.execute("PRAGMA busy_timeout=30000")
            finally:
                cursor.close()

        self._migration_lock = threading.Lock()
        self.migrate()

    def connect(self) -> Any:
        """Return the DB-API connection managed by SQLAlchemy's engine.

        The store intentionally keeps explicit SQL at this boundary: SQLite's
        ``BEGIN IMMEDIATE``, ``PRAGMA user_version`` and atomic recovery rules
        are part of the control-plane contract. SQLAlchemy owns connection
        creation/configuration while the versioned migrations stay inspectable.
        """

        conn = self.engine.raw_connection()
        driver_connection = getattr(conn, "driver_connection", conn)
        driver_connection.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def reading(self) -> Iterator[Any]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def migrate(self) -> None:
        with self._migration_lock, self.transaction() as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"DB research schema {version} es más nueva que este servidor ({SCHEMA_VERSION})"
                )
            for target_version in range(version + 1, SCHEMA_VERSION + 1):
                if target_version != 1:
                    raise RuntimeError(f"migración research desconocida: {target_version}")
                conn.executescript(
                    """
                    CREATE TABLE experiments (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE runs (
                        id TEXT PRIMARY KEY,
                        experiment_id TEXT NOT NULL REFERENCES experiments(id),
                        state TEXT NOT NULL,
                        manifest_hash TEXT NOT NULL,
                        manifest_json TEXT NOT NULL,
                        artifact_dir TEXT NOT NULL,
                        total_cells INTEGER NOT NULL DEFAULT 0,
                        completed_cells INTEGER NOT NULL DEFAULT 0,
                        failed_cells INTEGER NOT NULL DEFAULT 0,
                        pause_requested INTEGER NOT NULL DEFAULT 0,
                        cancel_requested INTEGER NOT NULL DEFAULT 0,
                        current_cell_id TEXT,
                        error_json TEXT,
                        created_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE run_cells (
                        id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                        group_id TEXT NOT NULL,
                        ordinal INTEGER NOT NULL,
                        benchmark TEXT NOT NULL,
                        task_id TEXT NOT NULL,
                        strategy_id TEXT NOT NULL,
                        seed INTEGER NOT NULL,
                        state TEXT NOT NULL,
                        attempt INTEGER NOT NULL DEFAULT 0,
                        spec_json TEXT NOT NULL,
                        result_path TEXT,
                        summary_json TEXT,
                        error_json TEXT,
                        started_at TEXT,
                        finished_at TEXT,
                        updated_at TEXT NOT NULL,
                        UNIQUE(run_id, benchmark, task_id, strategy_id, seed)
                    );

                    CREATE TABLE events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT REFERENCES runs(id) ON DELETE CASCADE,
                        cell_id TEXT,
                        type TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE setup_jobs (
                        id TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        state TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        progress_json TEXT NOT NULL,
                        error_json TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        finished_at TEXT
                    );

                    CREATE INDEX idx_runs_state_created ON runs(state, created_at);
                    CREATE INDEX idx_cells_run_state_ordinal ON run_cells(run_id, state, ordinal);
                    CREATE INDEX idx_events_run_id ON events(run_id, id);
                    """
                )
                conn.execute(f"PRAGMA user_version={target_version}")

    # -- Drafts -------------------------------------------------------------

    def create_experiment(self, experiment_id: str, config: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO experiments(id,name,config_json,created_at,updated_at) VALUES(?,?,?,?,?)",
                (experiment_id, config["name"], _dump(config), now, now),
            )
        return self.get_experiment(experiment_id)

    def get_experiment(self, experiment_id: str) -> Optional[dict[str, Any]]:
        with self.reading() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
        return _row(row)

    def list_experiments(self) -> list[dict[str, Any]]:
        with self.reading() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY updated_at DESC").fetchall()
        return [_row(row) for row in rows]

    def update_experiment(self, experiment_id: str, config: dict[str, Any]) -> Optional[dict[str, Any]]:
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE experiments SET name=?, config_json=?, updated_at=? WHERE id=?",
                (config["name"], _dump(config), utc_now(), experiment_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_experiment(experiment_id)

    def delete_experiment(self, experiment_id: str) -> bool:
        with self.transaction() as conn:
            has_runs = conn.execute(
                "SELECT 1 FROM runs WHERE experiment_id=? LIMIT 1", (experiment_id,)
            ).fetchone()
            if has_runs:
                raise ValueError("no se puede borrar un draft que ya tiene corridas")
            return conn.execute("DELETE FROM experiments WHERE id=?", (experiment_id,)).rowcount > 0

    # -- Runs/cells ---------------------------------------------------------

    def create_run(
        self,
        *,
        run: dict[str, Any],
        cells: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO runs(
                    id,experiment_id,state,manifest_hash,manifest_json,artifact_dir,
                    total_cells,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    run["id"],
                    run["experiment_id"],
                    run["state"],
                    run["manifest_hash"],
                    _dump(run["manifest_json"]),
                    run["artifact_dir"],
                    len(cells),
                    now,
                    now,
                ),
            )
            for cell in cells:
                conn.execute(
                    """INSERT INTO run_cells(
                        id,run_id,group_id,ordinal,benchmark,task_id,strategy_id,seed,
                        state,spec_json,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        cell["id"],
                        run["id"],
                        cell["group_id"],
                        cell["ordinal"],
                        cell["benchmark"],
                        cell["task_id"],
                        cell["strategy_id"],
                        cell["seed"],
                        cell["state"],
                        _dump(cell["spec_json"]),
                        now,
                    ),
                )
        return self.get_run(run["id"])

    def get_run(self, run_id: str, *, include_cells: bool = False) -> Optional[dict[str, Any]]:
        with self.reading() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                return None
            result = _row(row)
            if include_cells:
                cell_rows = conn.execute(
                    "SELECT * FROM run_cells WHERE run_id=? ORDER BY ordinal", (run_id,)
                ).fetchall()
                result["cells"] = [_row(cell) for cell in cell_rows]
        return result

    def list_runs(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self.reading() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [_row(row) for row in rows]

    def runnable_runs(self) -> list[dict[str, Any]]:
        with self.reading() as conn:
            rows = conn.execute(
                """SELECT * FROM runs
                   WHERE state IN ('queued','preflight','running','pause_requested','cancelling')
                   ORDER BY created_at"""
            ).fetchall()
        return [_row(row) for row in rows]

    def update_run(self, run_id: str, **changes: Any) -> Optional[dict[str, Any]]:
        allowed = {
            "state",
            "completed_cells",
            "failed_cells",
            "pause_requested",
            "cancel_requested",
            "current_cell_id",
            "error_json",
            "started_at",
            "finished_at",
        }
        values = {key: value for key, value in changes.items() if key in allowed}
        if not values:
            return self.get_run(run_id)
        values["updated_at"] = utc_now()
        columns = ",".join(f"{key}=?" for key in values)
        serialized = [_dump(value) if key.endswith("_json") and value is not None else value for key, value in values.items()]
        with self.transaction() as conn:
            conn.execute(f"UPDATE runs SET {columns} WHERE id=?", (*serialized, run_id))
        return self.get_run(run_id)

    def get_cells(self, run_id: str, *, states: Optional[list[str]] = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM run_cells WHERE run_id=?"
        args: list[Any] = [run_id]
        if states:
            sql += f" AND state IN ({','.join('?' for _ in states)})"
            args.extend(states)
        sql += " ORDER BY ordinal"
        with self.reading() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [_row(row) for row in rows]

    def next_queued_cell(self, run_id: str) -> Optional[dict[str, Any]]:
        with self.reading() as conn:
            row = conn.execute(
                "SELECT * FROM run_cells WHERE run_id=? AND state='queued' ORDER BY ordinal LIMIT 1",
                (run_id,),
            ).fetchone()
        return _row(row)

    def update_cell(self, cell_id: str, **changes: Any) -> Optional[dict[str, Any]]:
        allowed = {
            "state",
            "attempt",
            "result_path",
            "summary_json",
            "error_json",
            "started_at",
            "finished_at",
        }
        values = {key: value for key, value in changes.items() if key in allowed}
        if not values:
            return self.get_cell(cell_id)
        values["updated_at"] = utc_now()
        columns = ",".join(f"{key}=?" for key in values)
        serialized = [_dump(value) if key.endswith("_json") and value is not None else value for key, value in values.items()]
        with self.transaction() as conn:
            conn.execute(f"UPDATE run_cells SET {columns} WHERE id=?", (*serialized, cell_id))
        return self.get_cell(cell_id)

    def get_cell(self, cell_id: str) -> Optional[dict[str, Any]]:
        with self.reading() as conn:
            row = conn.execute("SELECT * FROM run_cells WHERE id=?", (cell_id,)).fetchone()
        return _row(row)

    def retry_failed_cells(self, run_id: str) -> int:
        with self.transaction() as conn:
            cursor = conn.execute(
                """UPDATE run_cells SET state='queued', error_json=NULL, result_path=NULL,
                   summary_json=NULL, started_at=NULL, finished_at=NULL, updated_at=?
                   WHERE run_id=? AND state IN ('error','truncated','invalid','cancelled')""",
                (utc_now(), run_id),
            )
            count = cursor.rowcount
            if count:
                conn.execute(
                    """UPDATE runs SET state='queued', cancel_requested=0, pause_requested=0,
                       current_cell_id=NULL, finished_at=NULL, updated_at=? WHERE id=?""",
                    (utc_now(), run_id),
                )
        return count

    def recompute_progress(self, run_id: str) -> dict[str, int]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT state,COUNT(*) AS n FROM run_cells WHERE run_id=? GROUP BY state",
                (run_id,),
            ).fetchall()
            counts = {row["state"]: int(row["n"]) for row in rows}
            completed = sum(counts.get(state, 0) for state in ("ok", "truncated", "error", "invalid"))
            failed = sum(counts.get(state, 0) for state in ("truncated", "error", "invalid"))
            conn.execute(
                "UPDATE runs SET completed_cells=?, failed_cells=?, updated_at=? WHERE id=?",
                (completed, failed, utc_now(), run_id),
            )
        return {"completed_cells": completed, "failed_cells": failed, **counts}

    def recover_interrupted(self) -> list[str]:
        recovered: list[str] = []
        with self.transaction() as conn:
            running = conn.execute(
                "SELECT id FROM runs WHERE state IN ('preflight','running','pause_requested','finalizing','cancelling')"
            ).fetchall()
            for row in running:
                run_id = row["id"]
                conn.execute(
                    """UPDATE run_cells SET state='queued', started_at=NULL, updated_at=?
                       WHERE run_id=? AND state='running'""",
                    (utc_now(), run_id),
                )
                cancel = conn.execute(
                    "SELECT cancel_requested FROM runs WHERE id=?", (run_id,)
                ).fetchone()[0]
                state = "cancelled" if cancel else "queued"
                conn.execute(
                    """UPDATE runs SET state=?, current_cell_id=NULL,
                       finished_at=CASE WHEN ?='cancelled' THEN ? ELSE NULL END,
                       updated_at=? WHERE id=?""",
                    (state, state, utc_now(), utc_now(), run_id),
                )
                recovered.append(run_id)
        return recovered

    # -- Events -------------------------------------------------------------

    def append_event(
        self,
        *,
        event_type: str,
        payload: dict[str, Any],
        run_id: Optional[str] = None,
        cell_id: Optional[str] = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO events(run_id,cell_id,type,payload_json,created_at) VALUES(?,?,?,?,?)",
                (run_id, cell_id, event_type, _dump(payload), now),
            )
            event_id = int(cursor.lastrowid)
        return {
            "id": event_id,
            "type": event_type,
            "run_id": run_id,
            "cell_id": cell_id,
            "timestamp": now,
            "payload": payload,
        }

    def list_events(self, run_id: str, *, after_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with self.reading() as conn:
            rows = conn.execute(
                """SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT ?""",
                (run_id, int(after_id), int(limit)),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "type": row["type"],
                "run_id": row["run_id"],
                "cell_id": row["cell_id"],
                "timestamp": row["created_at"],
                "payload": json.loads(row["payload_json"]),
            }
            for row in rows
        ]

    # -- Setup jobs ---------------------------------------------------------

    def create_setup_job(self, job_id: str, kind: str, request: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute(
                """INSERT INTO setup_jobs(id,kind,state,request_json,progress_json,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (job_id, kind, "queued", _dump(request), _dump({}), now, now),
            )
        return self.get_setup_job(job_id)

    def get_setup_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.reading() as conn:
            row = conn.execute("SELECT * FROM setup_jobs WHERE id=?", (job_id,)).fetchone()
        return _row(row)

    def list_setup_jobs(self) -> list[dict[str, Any]]:
        with self.reading() as conn:
            rows = conn.execute("SELECT * FROM setup_jobs ORDER BY created_at DESC").fetchall()
        return [_row(row) for row in rows]

    def update_setup_job(self, job_id: str, **changes: Any) -> Optional[dict[str, Any]]:
        allowed = {"state", "progress_json", "error_json", "finished_at"}
        values = {key: value for key, value in changes.items() if key in allowed}
        values["updated_at"] = utc_now()
        columns = ",".join(f"{key}=?" for key in values)
        serialized = [_dump(value) if key.endswith("_json") and value is not None else value for key, value in values.items()]
        with self.transaction() as conn:
            conn.execute(f"UPDATE setup_jobs SET {columns} WHERE id=?", (*serialized, job_id))
        return self.get_setup_job(job_id)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _row(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    out = dict(row)
    for key in list(out):
        if key in _JSON_FIELDS or key == "spec_json":
            if out[key] is not None:
                out[key] = json.loads(out[key])
    for key in ("pause_requested", "cancel_requested"):
        if key in out:
            out[key] = bool(out[key])
    return out
