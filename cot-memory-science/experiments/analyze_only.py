"""Regenera métricas y figuras desde un results.jsonl ya existente.

Útil porque el contenedor vLLM no trae matplotlib/scipy: el barrido escribe
results.jsonl + metrics.json en el job, y las figuras se generan después en el
login node con un python que tenga matplotlib (p.ej. specter_env).

    PYTHONPATH=src:../cot-compress-system/src \
      python experiments/analyze_only.py --out /share/data3/jcullen/results/primary_7b
"""

from __future__ import annotations

import argparse

from cotmem.sweep import analyze, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directorio con results.jsonl")
    ap.add_argument("--config", default="configs/primary.yaml")
    args = ap.parse_args()
    analyze(args.out, load_config(args.config))


if __name__ == "__main__":
    main()
