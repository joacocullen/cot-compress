"""Gate de fidelidad para corridas agenticas preserve_thinking vs visible_history.

Lee runs.jsonl (schema AgenticRunRecord/AgenticTurnLog, ver
src/cotmem/agentic/schema.py) y FALLA (exit 1) si detecta cualquiera de estas
violaciones de protocolo:

  1. Un turno (`AgenticTurnLog`) de una fila `preserve_thinking` tiene
     `prompt_reasoning_expected_messages > 0` (es decir, el harness esperaba que
     el razonamiento del turno anterior estuviera preservado en el prompt) pero
     `prompt_contains_preserved_reasoning == False`. Esto es lo mismo que mide
     `pt_effective_rate` en preserve_thinking.py: solo cuenta turnos donde la
     preservacion era exigible, no el turno 0 (nada que preservar todavia) ni
     turnos donde el anterior no tenia CoT explicito.
  2. Una fila `visible_history` tiene `prompt_reasoning_tokens > 0` en algun
     turno (fuga de razonamiento hacia la condicion que deberia descartarlo).
  3. Cualquier fila con `error_type` seteado (corrida bloqueada/rota) o con
     `success is None` sin error (estado `blocked_record`).

Uso:
    PYTHONPATH=cot-memory-science/src:cot-compress-system/src \
      python experiments/check_fidelity_gate.py --results-dir results/agentic_qwen36_tool_sandbox_mlx15_full
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

from cotmem.agentic.metrics import load_agentic_results
from cotmem.agentic.schema import PRESERVE_THINKING, VISIBLE_HISTORY, AgenticRunRecord


def check_fidelity(records: list[AgenticRunRecord]) -> tuple[bool, list[str]]:
    """Retorna (passed, violations). No imprime nada (para poder testear)."""
    violations: list[str] = []

    for r in records:
        if r.condition == PRESERVE_THINKING and r.turn_count > 0:
            for log in r.logs:
                expected = int(log.prompt_reasoning_expected_messages or 0)
                if expected > 0 and not log.prompt_contains_preserved_reasoning:
                    violations.append(
                        f"preserve_thinking fidelity: {r.task_id} seed={r.seed} "
                        f"turn={log.turn_idx} esperaba reasoning preservado "
                        f"(prompt_reasoning_expected_messages={expected}) pero "
                        "prompt_contains_preserved_reasoning=False"
                    )

        if r.condition == VISIBLE_HISTORY:
            if int(r.prompt_reasoning_tokens or 0) > 0:
                violations.append(
                    f"visible_history leak: {r.task_id} seed={r.seed} "
                    f"prompt_reasoning_tokens={r.prompt_reasoning_tokens} (deberia ser 0)"
                )
            for log in r.logs:
                if int(log.prompt_reasoning_tokens or 0) > 0:
                    violations.append(
                        f"visible_history leak: {r.task_id} seed={r.seed} "
                        f"turn={log.turn_idx} prompt_reasoning_tokens={log.prompt_reasoning_tokens} "
                        "(deberia ser 0)"
                    )

        if r.error_type:
            violations.append(
                f"error row: {r.benchmark}/{r.task_id} condition={r.condition} "
                f"seed={r.seed} error_type={r.error_type}"
            )
        elif r.success is None:
            violations.append(
                f"blocked row: {r.benchmark}/{r.task_id} condition={r.condition} "
                f"seed={r.seed} success=None sin error_type"
            )

    # Chequeo a nivel corrida: si hay filas preserve_thinking multi-turno pero en
    # NINGUNA se espero reasoning preservado, el gate pasaria en vacio (tipico de
    # un chat template que no honra preserve_thinking). Eso tambien es violacion.
    pt_rows = [
        r for r in records
        if r.condition == PRESERVE_THINKING and not r.error_type and r.turn_count > 1
    ]
    if pt_rows:
        total_expected = sum(
            int(log.prompt_reasoning_expected_messages or 0)
            for r in pt_rows
            for log in r.logs
        )
        if total_expected == 0:
            violations.append(
                f"preserve_thinking vacuo: {len(pt_rows)} filas multi-turno y ningun "
                "turno espero reasoning preservado (prompt_reasoning_expected_messages=0 "
                "en toda la corrida); probable template que no preserva"
            )

    return (len(violations) == 0), violations


def _summary_table(records: list[AgenticRunRecord]) -> str:
    by_condition: dict[str, list[AgenticRunRecord]] = defaultdict(list)
    for r in records:
        by_condition[r.condition].append(r)

    lines = [f"{'condicion':<20}{'n':>6}{'success_rate':>14}{'mean_score':>12}{'errores':>10}"]
    for condition in sorted(by_condition):
        rows = by_condition[condition]
        n = len(rows)
        successes = [1.0 if r.success is True else 0.0 for r in rows if r.success is not None]
        scores = [r.score for r in rows if r.score is not None]
        n_err = len([r for r in rows if r.error_type])
        sr = sum(successes) / len(successes) if successes else float("nan")
        ms = sum(scores) / len(scores) if scores else float("nan")
        lines.append(f"{condition:<20}{n:>6}{sr:>14.3f}{ms:>12.3f}{n_err:>10}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True, help="directorio con runs.jsonl")
    args = ap.parse_args()

    runs_path = f"{args.results_dir.rstrip('/')}/runs.jsonl"
    records = load_agentic_results(runs_path)
    if not records:
        print(f"No encontre registros validos en {runs_path}")
        print("GATE FAIL")
        return 1

    print(_summary_table(records))
    print()

    passed, violations = check_fidelity(records)
    for v in violations:
        print(f"  - {v}")

    print()
    print("GATE PASS" if passed else "GATE FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
