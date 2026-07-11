"""Corre el CORTE PRIMARIO preregistrado (configs/primary.yaml).

Corte primario (para evitar la explosión combinatoria):
  5 condiciones c(·) + baseline  ×  dependencia graduada (sharding)  ×  1 modelo
  ×  varios seeds por celda.
Todo lo demás (más modelos, fuentes external/rule, otros benchmarks, mecanismo) =
exploratorio (ver run_exploratory.py).

Uso:
    python experiments/run_primary.py --config configs/primary.yaml
    python experiments/run_primary.py --dry-run --limit 2   # plumbing sin servidor
"""

from __future__ import annotations

import argparse

from cotmem.sweep import run_sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/primary.yaml")
    ap.add_argument("--out", default=None, help="directorio de resultados (def: RESULTS_DIR o ./results)")
    ap.add_argument("--dry-run", action="store_true", help="modelo de prueba, sin servidor vLLM")
    ap.add_argument("--limit", type=int, default=None, help="cap de tareas por nivel (debug)")
    args = ap.parse_args()
    run_sweep(args.config, out_dir=args.out, dry_run=args.dry_run, limit=args.limit)


if __name__ == "__main__":
    main()
