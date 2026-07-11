"""Genera el reporte HTML standalone del harness agentico Preserve Thinking.

Lee runs.jsonl (schema AgenticRunRecord/AgenticTurnLog, ver
src/cotmem/agentic/schema.py) y escribe un reporte HTML autocontenido con
cabecera de metricas por condicion, bloque McNemar, bloque del modelo de
costo, y pares discordantes/concordantes con citas verificadas.

Uso:
    PYTHONPATH=cot-memory-science/src:cot-compress-system/src \
      python experiments/build_agentic_report.py --results-dir results/dryrun_tsb
"""

from __future__ import annotations

import argparse

from cotmem.agentic.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="directorio con runs.jsonl")
    parser.add_argument(
        "--out",
        default=None,
        help="ruta del HTML de salida (default: <results-dir>/report.html)",
    )
    args = parser.parse_args()
    out = build_report(args.results_dir, args.out)
    print(f"[agentic] reporte escrito en {out}")


if __name__ == "__main__":
    main()
