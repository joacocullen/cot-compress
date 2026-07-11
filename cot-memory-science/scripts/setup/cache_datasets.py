#!/usr/bin/env python3
"""Pre-cachea datasets/benchmarks al hf_cache de jcullen. LOGIN NODE (con internet).

Los nodos de cómputo corren offline (HF_DATASETS_OFFLINE=1), así que todo lo que
use el harness debe bajarse acá primero.

    python3 scripts/setup/cache_datasets.py
"""
import os
import sys

CACHE = os.environ.get("HF_HOME", "/share/data3/jcullen/hf_cache")
os.environ.setdefault("HF_HOME", CACHE)


def cache_hf_datasets():
    from datasets import load_dataset

    jobs = [
        ("openai/gsm8k", "main", "test"),       # backbone primario
        ("openai/gsm8k", "main", "train"),
        ("HuggingFaceH4/MATH-500", None, "test"),  # MATH (subset gradeable)
    ]
    for name, cfg, split in jobs:
        try:
            ds = load_dataset(name, cfg, split=split, cache_dir=os.path.join(CACHE, "datasets"))
            print(f"OK dataset {name}:{cfg}:{split}  n={len(ds)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR dataset {name}: {exc!r}", file=sys.stderr, flush=True)


def cache_hf_repo_datasets():
    """Datasets que viven como repos en el Hub (StructFlowBench)."""
    from huggingface_hub import snapshot_download

    repos = ["Jinnan/StructFlowBench"]
    for repo in repos:
        try:
            p = snapshot_download(repo_id=repo, repo_type="dataset",
                                  cache_dir=os.path.join(CACHE, "datasets"), resume_download=True)
            print(f"OK repo-dataset {repo} -> {p}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR repo {repo}: {exc!r}", file=sys.stderr, flush=True)


def note_git_clones():
    print(
        "\nNOTA: MTR-Bench se distribuye como repo de código + datos.\n"
        "Para el flujo local de este harness, usá:\n"
        "  python scripts/setup/download_mtr_bench.py --force\n"
        "En cluster, podés clonar o descargar el repo oficial a una ruta local equivalente.\n"
        "seqBench, si se retoma, requiere descarga aparte:\n"
        "  git clone https://github.com/<...>/seqBench    /share/data3/jcullen/benchmarks/seqBench\n"
        "(ver tasks/mtr_bench.py y mechanism/inject.py para el formato esperado).",
        flush=True,
    )


if __name__ == "__main__":
    cache_hf_datasets()
    cache_hf_repo_datasets()
    note_git_clones()
