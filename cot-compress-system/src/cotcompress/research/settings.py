"""Paths y constantes del control plane, configurables sin tocar el repo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


_WORKTREE_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class ResearchSettings:
    runtime_dir: Path
    artifact_root: Path
    database_path: Path
    llama_host: str = "127.0.0.1"
    llama_port: int = 8080
    control_base_url: str = "http://127.0.0.1:8010"
    memory_load_min_gb: float = 24.0
    memory_cell_min_gb: float = 5.0
    memory_terminal_min_gb: float = 8.0
    memory_critical_gb: float = 3.0

    @classmethod
    def from_env(cls) -> "ResearchSettings":
        runtime_dir = Path(
            os.environ.get("COTCOMPRESS_RUNTIME_DIR", _WORKTREE_ROOT / ".runtime")
        ).expanduser()
        artifact_root = Path(
            os.environ.get(
                "COTCOMPRESS_RESEARCH_RESULTS_DIR",
                _WORKTREE_ROOT / "cot-memory-science" / "results" / "pro",
            )
        ).expanduser()
        database_path = Path(
            os.environ.get("COTCOMPRESS_RESEARCH_DB", runtime_dir / "research.sqlite3")
        ).expanduser()
        return cls(
            runtime_dir=runtime_dir,
            artifact_root=artifact_root,
            database_path=database_path,
            llama_host=os.environ.get("COTCOMPRESS_LLAMA_HOST", "127.0.0.1"),
            llama_port=int(os.environ.get("COTCOMPRESS_LLAMA_PORT", "8080")),
            control_base_url=os.environ.get(
                "COTCOMPRESS_SELF_URL", "http://127.0.0.1:8010"
            ).rstrip("/"),
            memory_load_min_gb=float(os.environ.get("COTCOMPRESS_MEMORY_LOAD_MIN_GB", "24")),
            memory_cell_min_gb=float(os.environ.get("COTCOMPRESS_MEMORY_CELL_MIN_GB", "5")),
            memory_terminal_min_gb=float(
                os.environ.get("COTCOMPRESS_MEMORY_TERMINAL_MIN_GB", "8")
            ),
            memory_critical_gb=float(
                os.environ.get("COTCOMPRESS_MEMORY_CRITICAL_GB", "3")
            ),
        )

    def ensure_directories(self) -> None:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def llama_base_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}"

    @property
    def model_dir(self) -> Path:
        return self.runtime_dir / "models"

    @property
    def benchmark_dir(self) -> Path:
        return self.runtime_dir / "benchmarks"

    @property
    def env_dir(self) -> Path:
        return self.runtime_dir / "envs"
