#!/usr/bin/env python3
"""Validate local readiness for paper_math and MTR-Bench runs without loading a model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "cot-compress-system" / "src"))

from cotmem.serving.mlx_client import MLXModelClient  # noqa: E402
from cotmem.sweep import load_config  # noqa: E402
from cotmem.tasks.mtr_bench import DEFAULT_MTR_UPSTREAM, load_mtr_bench  # noqa: E402
from cotmem.tasks.paper_math import load_paper_math  # noqa: E402


DEFAULT_CONFIGS = [
    "configs/paper_math_smoke_local.yaml",
    "configs/mtr_smoke_local.yaml",
    "configs/paper_math_mlx_local.yaml",
    "configs/mtr_mlx_local.yaml",
    "configs/paper_math_nightly_rule.yaml",
    "configs/mtr_nightly_rule.yaml",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-model", action="store_true", help="Do not load or generate with MLX.")
    ap.add_argument("--mtr-path", default=str(DEFAULT_MTR_UPSTREAM))
    ap.add_argument("--mtr-split", default="test")
    ap.add_argument("--math-path", default="data/lost_in_conversation/math_gsm8k_shards.jsonl")
    ap.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS)
    args = ap.parse_args()

    errors = []

    for rel in args.configs:
        path = ROOT / rel
        if not path.exists():
            errors.append(f"missing config: {path}")
            continue
        try:
            load_config(str(path))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid config {path}: {exc}")

    try:
        math_tasks = load_paper_math(path=ROOT / args.math_path)
        if len(math_tasks) != 103:
            errors.append(f"expected 103 paper_math tasks, got {len(math_tasks)}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"paper_math load failed: {exc}")

    mtr_path = Path(args.mtr_path)
    if not mtr_path.is_absolute():
        mtr_path = ROOT / mtr_path
    if not mtr_path.exists():
        errors.append(
            f"missing MTR upstream at {mtr_path}; run scripts/setup/download_mtr_bench.py"
        )
    else:
        try:
            mtr_tasks = load_mtr_bench(path=str(mtr_path), split=args.mtr_split)
            if not mtr_tasks:
                errors.append(f"MTR loaded zero tasks from {mtr_path}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"MTR load failed: {exc}")

    try:
        client = MLXModelClient(model_path="/tmp/nonexistent-mlx-model", lazy=True)
        if client._model is not None or client._tokenizer is not None:
            errors.append("MLXModelClient loaded a model despite lazy=True")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"MLX lazy construction failed: {exc}")

    if not args.no_model:
        print("Nota: este check no ejecuta generación; usá --no-model para explicitarlo.")

    if errors:
        print("Readiness FAILED:")
        for err in errors:
            print(f"- {err}")
        raise SystemExit(1)

    print("Readiness OK:")
    print(f"- configs: {len(args.configs)}")
    print("- paper_math tasks: 103")
    print(f"- MTR path: {mtr_path}")
    print("- MLX client: lazy construction OK")


if __name__ == "__main__":
    main()
