from pathlib import Path

import pytest

from cotmem.pro.task_catalog import enumerate_tasks


def _terminal_task(root: Path, name: str) -> None:
    task = root / "original-tasks" / name
    task.mkdir(parents=True)
    (task / "task.yaml").write_text("instruction: test\n")


def test_terminal_catalog_materializes_sorted_exact_ids(tmp_path):
    _terminal_task(tmp_path, "zeta")
    _terminal_task(tmp_path, "alpha")
    (tmp_path / "original-tasks" / "not-a-task").mkdir()
    assert enumerate_tasks("terminal_bench", checkout=tmp_path) == ["alpha", "zeta"]


def test_task_catalog_rejects_unknown_benchmark(tmp_path):
    with pytest.raises(ValueError, match="benchmark desconocido"):
        enumerate_tasks("mystery", checkout=tmp_path)
