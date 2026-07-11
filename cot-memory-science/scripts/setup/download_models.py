#!/usr/bin/env python3
"""Descarga modelos al hf_cache de jcullen. Correr en el LOGIN NODE (pinky, con internet);
los nodos de computo no tienen DNS/internet.

Linea activa = Qwen-only. El default es la familia Qwen 3.x; los modelos legacy
(DeepSeek/Gemma) NO se descargan por defecto. Pasar ids explicitos para overridear.

    # default (lista DEFAULT_MODELS de abajo):
    python3 scripts/setup/download_models.py

    # ids explicitos por CLI:
    python3 scripts/setup/download_models.py Qwen/Qwen3.6-27B Qwen/Qwen3.5-27B-Instruct

    # o por env (separar por coma o espacio):
    MODELS="Qwen/Qwen3.6-27B" python3 scripts/setup/download_models.py

NOTA: el id EXACTO del Qwen 3.6 27B vLLM-compatible hay que confirmarlo (el repo usa
quants MLX-only en las configs locales, que vLLM no carga). Por eso el default es un
placeholder y conviene pasar el id real por CLI/env.
"""
import os
import re
import sys
import time

from huggingface_hub import snapshot_download

# Layout estandar: vLLM con HF_HOME=X busca en X/hub. Descargamos ahi.
HF_HOME = os.environ.get("HF_HOME", "/share/data3/jcullen/hf_cache")
CACHE_DIR = os.path.join(HF_HOME, "hub")
MAX_WORKERS = int(os.environ.get("HF_DOWNLOAD_MAX_WORKERS", "4"))

# Default Qwen-only (artefactos vLLM-compatibles de la linea activa).
# NOTA pinky: estos pesos YA estan cacheados en el cluster (changazo/wisznia); este
# script solo hace falta en una maquina SIN ese cache compartido. Ver
# docs/setup-pinky-cluster.md.
DEFAULT_MODELS = [
    "Qwen/Qwen3.6-27B-FP8",        # principal (FP8; requiere vLLM 0.20.0)
    # "Qwen/Qwen3.5-27B-GPTQ-Int4",  # comparacion (quant GPTQ-Int4; confound vs FP8)
]
ALLOW = ["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.model", "merges.txt", "vocab.json"]


def _models_from_args():
    if len(sys.argv) > 1:
        return sys.argv[1:]
    env = os.environ.get("MODELS")
    if env:
        return [m for m in re.split(r"[,\s]+", env.strip()) if m]
    return DEFAULT_MODELS


def main():
    models = _models_from_args()
    print(f"cache_dir={CACHE_DIR}  max_workers={MAX_WORKERS}", flush=True)
    print(f"modelos: {models}", flush=True)
    failures = 0
    for repo in models:
        print("\n" + "=" * 80 + f"\nSTART {repo}", flush=True)
        t0 = time.time()
        try:
            path = snapshot_download(repo_id=repo, cache_dir=CACHE_DIR, allow_patterns=ALLOW,
                                     max_workers=MAX_WORKERS, resume_download=True)
            print(f"DONE {repo} -> {path}  ({time.time() - t0:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {repo}: {exc!r}", file=sys.stderr, flush=True)
    print("\nFIN." + (f" {failures} fallo(s)." if failures else ""), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
