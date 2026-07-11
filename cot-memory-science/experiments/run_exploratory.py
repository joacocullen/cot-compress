"""Corre el corte EXPLORATORIO (v2): fuentes external/rule, test de mecanismo
(inyección de error), modelo más grande, etc. Configurable por YAML.

Uso:
    python experiments/run_exploratory.py --config configs/exploratory.yaml
"""

from __future__ import annotations

import argparse

from cotmem.sweep import run_sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exploratory.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run_sweep(args.config, out_dir=args.out, dry_run=args.dry_run, exploratory=True, limit=args.limit)


if __name__ == "__main__":
    main()
