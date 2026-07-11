"""Enumerate exact task IDs from pinned benchmark checkouts.

This module is intentionally invoked with each benchmark's isolated Python
3.12 environment. It prints one JSON value to stdout so the control plane can
freeze exact IDs before expanding the experimental matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def enumerate_tasks(
    benchmark: str,
    *,
    checkout: str | Path,
    selector: Mapping[str, Any] | None = None,
) -> list[str]:
    selector = dict(selector or {})
    root = Path(checkout).expanduser().resolve()
    if benchmark == "mtr_bench":
        from cotmem.tasks.mtr_bench import load_mtr_bench

        category = selector.get("category")
        environments = load_mtr_bench(
            path=str(root),
            categories=str(category) if category else None,
        )
        values = sorted(str(environment.task_id) for environment in environments)
    elif benchmark == "tool_sandbox_official":
        from cotmem.tasks.tool_sandbox_official import load_tool_sandbox_official

        tasks = load_tool_sandbox_official(
            n=None,
            path=root,
            exclude_external_api=bool(selector.get("exclude_external_api", True)),
        )
        values = sorted(str(task.name) for task in tasks)
    elif benchmark == "tau2_bench":
        from tau2.runner.helpers import get_tasks

        domain = str(selector.get("domain") or "airline")
        split = str(selector.get("split") or "base")
        values = sorted(str(task.id) for task in get_tasks(domain, task_split_name=split))
    elif benchmark == "terminal_bench":
        tasks_root = root / "original-tasks"
        values = sorted(
            path.name
            for path in tasks_root.iterdir()
            if path.is_dir() and (path / "task.yaml").is_file()
        )
    else:
        raise ValueError(f"benchmark desconocido: {benchmark}")

    if len(values) != len(set(values)):
        raise RuntimeError(f"{benchmark} produjo IDs duplicados")
    limit = selector.get("limit")
    if limit is not None:
        values = values[: int(limit)]
    if not values:
        raise RuntimeError(f"{benchmark} no produjo task IDs")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--selector", default="{}")
    args = parser.parse_args(argv)
    selector = json.loads(args.selector)
    if not isinstance(selector, dict):
        raise ValueError("--selector debe ser un objeto JSON")
    print(
        json.dumps(
            enumerate_tasks(args.benchmark, checkout=args.checkout, selector=selector),
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
