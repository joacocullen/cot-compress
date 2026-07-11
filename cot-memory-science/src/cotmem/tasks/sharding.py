"""Sharding de problemas STEM en tareas multiturno con dependencia del RAZONAMIENTO.

El régimen no trivial del paper exige que el turno N+1 dependa del RAZONAMIENTO
intermedio de N, no solo de su respuesta final (que siempre se conserva). Por eso
el turno 0 resuelve el problema etiquetando cada intermedio como ``[R1],[R2],…``
y los turnos siguientes piden una operación NUEVA sobre un intermedio (``tomá [Rj]
y sumale d``), que NO se puede recuperar de la respuesta final sola.

Graduación de la dependencia (verificada por dependency.manipulation_check):

  - high        : se consulta un intermedio TEMPRANO (no recuperable de la respuesta
                  final) -> borrar el razonamiento hace caer el desempeño.
  - medium      : se consulta un intermedio del medio.
  - low         : se consulta el ÚLTIMO intermedio (= respuesta final, recuperable
                  del answer que siempre se conserva) -> baja dependencia (control).
  - independent : pregunta nueva sin relación con el razonamiento previo (out-of-regime).

El verificador (grading.py) compara numéricamente cada turno.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .grading import extract_final_number

# Anotación de calculadora de GSM8K: <<48+24=72>>
_ANNOT_RE = re.compile(r"<<\s*([^=>]+?)\s*=\s*([^>]+?)\s*>>")
_LABEL_RE = re.compile(r"\[R(\d+)\](.*?)(?=\[R\d+\]|$)", re.DOTALL | re.IGNORECASE)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass
class Turn:
    prompt: str
    reference_answer: Optional[str] = None
    # qué del razonamiento previo debería reutilizar este turno (para evaluar
    # dependencia y para el manipulation check)
    depends_on_prev_reasoning: bool = False
    # Follow-ups dependientes: referencia dinámica a la traza producida.
    source_label: Optional[str] = None
    delta: Optional[float] = None


@dataclass
class MultiTurnTask:
    task_id: str
    turns: List[Turn] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


# --- Parsing de la cadena de cálculo -----------------------------------------


def _parse_steps(answer: str):
    """Devuelve [(expr, res_str, res_float), ...] de las anotaciones <<...>>."""
    steps = []
    for expr, res in _ANNOT_RE.findall(answer):
        res_str = res.strip()
        try:
            res_f = float(res_str.replace(",", "").replace("$", ""))
        except ValueError:
            res_f = None
        steps.append((expr.strip(), res_str, res_f))
    return steps


def extract_labeled_values(reasoning: str) -> dict[str, float]:
    """Extrae el valor final de cada bloque ``[Rj]`` producido por el modelo."""
    values: dict[str, float] = {}
    for idx, block in _LABEL_RE.findall(reasoning or ""):
        numbers = _NUMBER_RE.findall(block)
        if not numbers:
            continue
        try:
            values[f"R{int(idx)}"] = float(numbers[-1].replace(",", ""))
        except ValueError:
            continue
    return values


def _final_answer(answer: str) -> Optional[str]:
    m = re.search(r"####\s*(.+)", answer)
    return m.group(1).strip() if m else None


def _fmt_num(x: float) -> str:
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:.4g}"


def reference_from_labeled_trace(turn: Turn, values: dict[str, float]) -> Optional[str]:
    """Calcula el target de un follow-up desde la traza observada."""
    if turn.source_label is None:
        return turn.reference_answer
    if turn.source_label not in values or turn.delta is None:
        return None
    return _fmt_num(values[turn.source_label] + turn.delta)


# Operaciones nuevas (deterministas) que se aplican al intermedio consultado.
_DELTAS = (10, 7, 5, 3)


def _choose_queries(m: int, level: str) -> List[int]:
    """Índices (1-based) de intermedios a consultar, según el nivel de dependencia."""
    if m <= 0:
        return []
    if level == "high":
        early = [j for j in (1, 2) if j < m]   # tempranos, no recuperables del final
        return early or [1]
    if level == "medium":
        return [max(1, (m + 1) // 2)]
    if level == "low":
        return [m]                              # último = respuesta final (recuperable)
    return [1]                                  # independent: una pregunta nueva


def shard_task(problem: dict, *, dependency_level: str = "high") -> MultiTurnTask:
    """Convierte un problema GSM8K en una tarea multiturno con la dependencia pedida.

    `problem`: dict con keys 'question', 'answer' (texto crudo GSM8K) y opcional 'id'.
    """
    question = problem["question"].strip()
    answer = problem["answer"]
    steps = _parse_steps(answer)
    final = _final_answer(answer)
    task_id = str(problem.get("id", abs(hash(question)) % (10 ** 8)))
    m = len(steps)

    if m == 0:
        # Sin cadena anotada: tarea de un solo turno (no entra al régimen multiturno).
        return MultiTurnTask(
            task_id=task_id,
            turns=[Turn(prompt=question, reference_answer=final or answer.strip())],
            meta={"grade_kind": "gsm8k", "dependency_level": dependency_level, "n_steps": 0},
        )

    # Turno 0: resolver etiquetando los intermedios como [R1], [R2], ...
    turn0 = Turn(
        prompt=(
            "Resolvé el problema mostrando tu razonamiento paso a paso. Etiquetá "
            "cada resultado intermedio, en orden, como [R1], [R2], [R3], etc. "
            f"\n\nProblema: {question}\n\n"
            "Terminá con una línea 'Respuesta final: <número>'."
        ),
        reference_answer=final,
        depends_on_prev_reasoning=False,
    )
    turns: List[Turn] = [turn0]

    final_f = extract_final_number(final or "")
    for qi, j in enumerate(_choose_queries(m, dependency_level)):
        res_f = steps[j - 1][2]
        if res_f is None:
            continue
        d = _DELTAS[qi % len(_DELTAS)]
        if dependency_level == "independent":
            a, b = 11 + qi, 3
            turns.append(Turn(
                prompt=f"Pregunta nueva, sin relación con lo anterior: ¿cuánto es {a} * {b}? Respondé solo con el número.",
                reference_answer=str(a * b),
                depends_on_prev_reasoning=False,
            ))
        elif dependency_level == "low" and final_f is not None:
            # Referencia la RESPUESTA FINAL (recuperable del answer que se conserva):
            # baja dependencia del razonamiento -> control.
            turns.append(Turn(
                prompt=f"Tomá la respuesta final del problema y sumale {d}. Respondé solo con el número.",
                reference_answer=_fmt_num(final_f + d),
                depends_on_prev_reasoning=False,
            ))
        else:
            # Referencia un intermedio TEMPRANO por etiqueta: solo vive en el
            # razonamiento -> alta dependencia (high/medium).
            turns.append(Turn(
                prompt=(
                    f"Tomá el valor que etiquetaste como [R{j}] en el razonamiento "
                    f"del primer turno y sumale {d}. Respondé solo con el número."
                ),
                reference_answer=_fmt_num(res_f + d),
                depends_on_prev_reasoning=True,
                source_label=f"R{j}",
                delta=float(d),
            ))

    return MultiTurnTask(
        task_id=task_id,
        turns=turns,
        meta={
            "grade_kind": "gsm8k",
            "dependency_level": dependency_level,
            "n_steps": m,
            "final_answer": final,
        },
    )


def shard_many(problems, *, dependency_level: str = "high") -> List[MultiTurnTask]:
    return [shard_task(p, dependency_level=dependency_level) for p in problems]


# --- Carga de datasets (offline-friendly) ------------------------------------


def load_gsm8k(n: Optional[int] = None, *, split: str = "test",
               cache_dir: Optional[str] = None, path: Optional[str] = None,
               allow_fixture: Optional[bool] = None):
    """Carga problemas GSM8K. Orden de preferencia (offline-friendly):

    1. JSONL local (`path` o $GSM8K_DIR o /share/data3/jcullen/benchmarks/gsm8k) —
       solo stdlib, sirve dentro del contenedor (sin `datasets`/pandas).
    2. librería `datasets` (si está disponible; id actual: ``openai/gsm8k``).
    3. fixture embebido (3 problemas) — SOLO si ``allow_fixture`` lo permite
       (default: env ``GSM8K_ALLOW_FIXTURE=1``). Caer al fixture en una corrida
       real contamina los resultados sin aviso, así que por defecto falla.
    """
    base = path or os.environ.get("GSM8K_DIR") or "/share/data3/jcullen/benchmarks/gsm8k"
    fp = os.path.join(base, f"{split}.jsonl") if os.path.isdir(base) else base
    if fp and os.path.exists(fp):
        items = []
        with open(fp) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                items.append({"id": f"gsm8k-{split}-{i}", "question": d["question"], "answer": d["answer"]})
        return items[:n] if n else items

    load_error: Optional[Exception] = None
    try:
        from datasets import load_dataset

        try:
            ds = load_dataset("openai/gsm8k", "main", split=split, cache_dir=cache_dir)
        except Exception:
            # id historico, por compatibilidad con `datasets` viejos
            ds = load_dataset("gsm8k", "main", split=split, cache_dir=cache_dir)
        items = [{"id": f"gsm8k-{split}-{i}", "question": r["question"], "answer": r["answer"]}
                 for i, r in enumerate(ds)]
        return items[:n] if n else items
    except Exception as e:  # noqa: BLE001 - queremos reportar cualquier fallo de carga
        load_error = e

    if allow_fixture is None:
        allow_fixture = os.environ.get("GSM8K_ALLOW_FIXTURE") == "1"
    if allow_fixture:
        print(
            "[load_gsm8k] AVISO: usando el fixture embebido de "
            f"{len(GSM8K_FIXTURE)} problemas (no es GSM8K real). "
            f"Motivo: {type(load_error).__name__}: {load_error}"
        )
        items = list(GSM8K_FIXTURE)
        return items[:n] if n else items
    raise RuntimeError(
        "No se pudo cargar GSM8K (ni JSONL local ni HuggingFace). "
        "Descargalo al login node / localmente y seteá GSM8K_DIR, o exportá "
        "GSM8K_ALLOW_FIXTURE=1 si REALMENTE querés el fixture de 3 problemas "
        f"(solo tests). Último error: {type(load_error).__name__}: {load_error}"
    )


# Fixture mínimo (formato GSM8K real) para tests y smoke sin red ni dataset.
GSM8K_FIXTURE = [
    {
        "id": "fix-0",
        "question": (
            "Natalia sold clips to 48 of her friends in April, and then she sold "
            "half as many clips in May. How many clips did Natalia sell altogether "
            "in April and May?"
        ),
        "answer": (
            "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
            "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
            "#### 72"
        ),
    },
    {
        "id": "fix-1",
        "question": (
            "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 "
            "minutes of babysitting. How much did she earn?"
        ),
        "answer": (
            "Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.\n"
            "Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.\n"
            "#### 10"
        ),
    },
    {
        "id": "fix-2",
        "question": (
            "James writes a 3-page letter to 2 different friends twice a week. How "
            "many pages does he write a year?"
        ),
        "answer": (
            "He writes each friend 3*2=<<3*2=6>>6 pages a week.\n"
            "So he writes 6*2=<<6*2=12>>12 pages every week.\n"
            "That means he writes 12*52=<<12*52=624>>624 pages a year.\n"
            "#### 624"
        ),
    },
]
