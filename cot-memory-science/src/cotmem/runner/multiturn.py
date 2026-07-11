"""Orquestación de una conversación multiturno bajo una condición.

Implementa el pipeline de la Figura 1 del paper:
  por cada turno:
    salida = modelo(contexto)
    cot, ans = extract(salida)
    c = compress(cot)                 # condición = elección de estrategia c(·)
    contexto_{N+1} = prompt_{N+1} ⊕ c(cot_N) ⊕ ans_N
Registra todo para las métricas (incluida la utilidad futura N+k).

Diseño offline: ensamblamos NOSOTROS el contexto (con el razonamiento previo ya
comprimido) y lo mandamos como un único prompt a `model_call`. Así controlamos
exactamente qué razonamiento se reinyecta, que es justamente la variable del
experimento. No hace falta que el servidor mantenga estado.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..compression import CompressionSource, get_strategy
from ..extraction import extract
from ..tasks.grading import grade
from ..tasks.sharding import extract_labeled_values, reference_from_labeled_trace

DEFAULT_SYSTEM = "Sos un asistente que razona paso a paso y da respuestas concisas."


def _wordcount(text: str) -> int:
    return len(text.split())


@dataclass
class BaseTrace:
    """Turno inicial congelado que comparten todas las condiciones."""

    raw: str
    context: str
    cot: str
    answer: str
    trace_hash: str
    labeled_values: Dict[str, float] = field(default_factory=dict)
    initial_correct: bool = False
    valid: bool = False
    invalid_reasons: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ModelContext(str):
    """Prompt legible para fixtures con mensajes chat para clientes reales."""

    def __new__(cls, text: str, messages: List[dict]):
        obj = str.__new__(cls, text)
        obj.messages = messages
        return obj


@dataclass
class RunConfig:
    strategy: str = "structured"                  # condición c(·)
    source: CompressionSource = CompressionSource.SELF
    model_call: Optional[Callable[[str], str]] = None  # contexto -> salida cruda
    compressor_call: Optional[Callable[[str], str]] = None  # para self/external
    inject_error: bool = False                    # test de mecanismo (mechanism/)
    seed: Optional[int] = None
    # --- extensiones de implementación (no rompen las firmas previas) ---
    token_counter: Callable[[str], int] = _wordcount   # para costo amortizado
    system_prompt: str = DEFAULT_SYSTEM
    ablate: Optional[str] = None                   # None | "delete" | "scramble" (manip. check)
    error_injector: Optional[Callable[..., Tuple[str, object]]] = None  # (cot, seed) -> (cot', inj)
    grader: Optional[Callable[..., bool]] = None   # grader custom (answer, turn, task)->bool (p.ej. juez LLM)
    base_trace: Optional[BaseTrace] = None         # misma traza inicial para todas las condiciones


@dataclass
class TurnLog:
    turn_idx: int
    cot: str
    answer: str
    compressed: str
    correct: Optional[bool] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    depends_on_prev: bool = False
    compression_ok: bool = True
    injected_error_span: Optional[str] = None
    error_survived: Optional[bool] = None
    reference_answer: Optional[str] = None
    grading_basis: str = "gold"
    trace_hash: Optional[str] = None
    memory_tokens: int = 0
    raw_cot_tokens: int = 0
    compression_input_tokens: int = 0
    compression_output_tokens: int = 0
    invalid_action: bool = False
    action_type: str = "unknown"
    terminal_reason: str = "not_terminal"
    loop_detected: bool = False
    loop_retries: int = 0
    loop_resolved: Optional[bool] = None


@dataclass
class RunResult:
    task_id: str
    config: RunConfig
    logs: List[TurnLog] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def _scramble(text: str, seed: int) -> str:
    import random

    toks = text.split()
    random.Random(seed).shuffle(toks)
    return " ".join(toks)


def _call_with_seed(fn: Callable, prompt: str, *, seed: int) -> str:
    """Invoca callables nuevos con seed sin romper fixtures de firma antigua."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return fn(prompt)
    accepts_seed = any(
        p.name == "seed" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )
    return fn(prompt, seed=seed) if accepts_seed else fn(prompt)


def _call_with_seed_temp(fn: Callable, prompt: str, *, seed: int, temperature: float) -> str:
    """Como _call_with_seed pero además intenta pasar `temperature` (retry anti-loop).

    Si el callable no acepta temperature (fixtures viejos, backends sin override),
    cae al camino de solo-seed sin romper.
    """
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return fn(prompt)
    names = {p.name for p in params}
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    kwargs = {}
    if "seed" in names or has_var_kw:
        kwargs["seed"] = seed
    if "temperature" in names or has_var_kw:
        kwargs["temperature"] = temperature
    return fn(prompt, **kwargs) if kwargs else fn(prompt)


def _last_usage(fn: Optional[Callable]) -> Dict[str, int]:
    """Lee usage del cliente asociado a un método bound, si está disponible."""
    owner = getattr(fn, "__self__", None)
    usage = getattr(owner, "last_usage", None)
    return usage if isinstance(usage, dict) else {}


# --- detección de loops de razonamiento (rumiación dentro del <think>) --------
# Umbrales calibrados sobre la corrida mtr_pt2 2026-07-02: los loops reales
# superan ambos; los turnos sanos no superan ninguno. Vive acá (módulo compartido)
# para que lo usen tanto el runner de sweep (mtr_bench) como el de Preserve
# Thinking sin import circular.
_LOOP_SENT_MIN = 3      # misma oración (>25 chars) repetida 3+ veces
_LOOP_SHINGLE_MIN = 5   # mismo 8-grama de palabras repetido 5+ veces


def detect_think_loop(raw: str) -> bool:
    """True si el razonamiento muestra rumiación repetitiva.

    Mira dentro del <think>...</think>; si el think no cerró (típico de un loop
    truncado por max_tokens), analiza todo el texto disponible.
    """
    m = re.search(r"<think>(.*?)(</think>|$)", raw, re.S)
    text = m.group(1) if m else raw
    sents = [s.strip().lower() for s in re.split(r"[.\n]", text) if len(s.strip()) > 25]
    if sents and max(Counter(sents).values()) >= _LOOP_SENT_MIN:
        return True
    words = text.lower().split()
    if len(words) >= 8:
        shingles = Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
        if max(shingles.values()) >= _LOOP_SHINGLE_MIN:
            return True
    return False


def _assemble_context(system: str, history: List[dict], current_prompt: str, *, ablate=None, seed=0) -> str:
    """Construye el contexto textual del turno actual a partir de la memoria previa.

    `history` es una lista de bloques {reasoning, answer} de turnos pasados,
    donde `reasoning` ya es c(CoT) (comprimido) según la condición.
    """
    parts = []
    for i, blk in enumerate(history):
        if not blk.get("retain", True):
            continue
        reasoning = blk["reasoning"]
        if ablate == "delete":
            reasoning = ""
        elif ablate == "scramble" and reasoning:
            reasoning = _scramble(reasoning, seed + i)
        parts.append(f"[Memoria del turno {i + 1}]")
        if reasoning and reasoning.strip() != (blk["answer"] or "").strip():
            parts.append(f"Razonamiento previo (comprimido): {reasoning}")
        if blk.get("retain_answer", True) and blk.get("answer"):
            parts.append(f"Respuesta previa: {blk['answer']}")
        parts.append("")
    parts.append(f"[Turno actual]\n{current_prompt}")
    body = "\n".join(parts)
    flat = f"{system}\n\n{body}"
    return ModelContext(flat, [
        {"role": "system", "content": system},
        {"role": "user", "content": body},
    ])


def freeze_base_trace(task, config: RunConfig) -> BaseTrace:
    """Genera y valida una única traza inicial para una tarea/seed."""
    if config.model_call is None:
        raise ValueError("RunConfig.model_call es obligatorio para generar la traza base.")
    seed = config.seed or 0
    turn0 = task.turns[0]
    context = _assemble_context(config.system_prompt, [], turn0.prompt, seed=seed)
    raw = _call_with_seed(config.model_call, context, seed=seed)
    usage = _last_usage(config.model_call)
    ext = extract(raw)
    values = extract_labeled_values(ext.cot)
    initial_correct = bool(
        turn0.reference_answer is not None
        and grade(ext.answer, turn0.reference_answer, kind=task.meta.get("grade_kind", "gsm8k"))
    )
    required = sorted({
        getattr(t, "source_label", None)
        for t in task.turns
        if getattr(t, "source_label", None)
    })
    reasons = []
    if not ext.had_explicit_cot or not ext.cot:
        reasons.append("missing_cot")
    if not initial_correct:
        reasons.append("incorrect_initial_answer")
    missing = [label for label in required if label not in values]
    if missing:
        reasons.append("missing_labels:" + ",".join(missing))
    return BaseTrace(
        raw=raw,
        context=context,
        cot=ext.cot,
        answer=ext.answer,
        trace_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        labeled_values=values,
        initial_correct=initial_correct,
        valid=not reasons,
        invalid_reasons=reasons,
        prompt_tokens=int(usage.get("prompt_tokens", config.token_counter(context))),
        completion_tokens=int(usage.get("completion_tokens", config.token_counter(raw))),
    )


def run_conversation(task, config: RunConfig) -> RunResult:
    """Corre una tarea multiturno bajo `config`.

    `task` debe exponer `.turns` (con `.prompt`, `.reference_answer`,
    `.depends_on_prev_reasoning`) y `.meta` (con `grade_kind`).
    """
    if config.model_call is None:
        raise ValueError("RunConfig.model_call es obligatorio para correr la conversación.")

    strategy = get_strategy(config.strategy)
    grade_kind = task.meta.get("grade_kind", "gsm8k")
    seed = config.seed or 0
    base_trace = config.base_trace or freeze_base_trace(task, config)
    labeled_values = base_trace.labeled_values

    history: List[dict] = []
    logs: List[TurnLog] = []

    for idx, turn in enumerate(task.turns):
        context = _assemble_context(
            config.system_prompt, history, turn.prompt, ablate=config.ablate, seed=seed
        )
        raw = (
            base_trace.raw
            if idx == 0
            else _call_with_seed(config.model_call, context, seed=seed + idx)
        )
        model_usage = (
            _last_usage(config.model_call)
            if idx > 0
            else {
                "prompt_tokens": base_trace.prompt_tokens,
                "completion_tokens": base_trace.completion_tokens,
            }
        )
        ext = extract(raw)

        correct = None
        reference_answer = turn.reference_answer
        grading_basis = "gold"
        if getattr(turn, "source_label", None) is not None:
            reference_answer = reference_from_labeled_trace(turn, labeled_values)
            grading_basis = "observed_trace"
        if config.grader is not None:
            correct = config.grader(ext.answer, turn, task)
        elif reference_answer is not None:
            correct = grade(ext.answer, reference_answer, kind=grade_kind)

        # Posible inyección de error controlado en el CoT antes de comprimir.
        cot_to_compress = ext.cot
        injected_span = None
        if config.inject_error and config.error_injector is not None and ext.cot:
            cot_to_compress, injection = config.error_injector(ext.cot, seed=seed + idx)
            injected_span = getattr(injection, "error_span", None)

        compressor_call = None
        if config.compressor_call is not None:
            def compressor_call(prompt):
                return _call_with_seed(
                    config.compressor_call, prompt, seed=10_000 + seed + idx
                )
        cres = strategy.compress(
            _turn_reasoning(cot_to_compress, ext.answer),
            source=config.source,
            llm_call=compressor_call,
        )
        compression_usage = _last_usage(config.compressor_call) if compressor_call else {}

        survived = None
        if injected_span is not None:
            survived = injected_span.strip() != "" and injected_span.lower() in cres.text.lower()

        logs.append(
            TurnLog(
                turn_idx=idx,
                cot=ext.cot,
                answer=ext.answer,
                compressed=cres.text,
                correct=correct,
                prompt_tokens=int(
                    model_usage.get("prompt_tokens", config.token_counter(context))
                ),
                completion_tokens=int(
                    model_usage.get("completion_tokens", config.token_counter(raw))
                ),
                depends_on_prev=getattr(turn, "depends_on_prev_reasoning", False),
                compression_ok=cres.ok,
                injected_error_span=injected_span,
                error_survived=survived,
                reference_answer=reference_answer,
                grading_basis=grading_basis,
                trace_hash=base_trace.trace_hash,
                memory_tokens=config.token_counter(cres.text) if cres.text else 0,
                raw_cot_tokens=config.token_counter(cot_to_compress) if cot_to_compress else 0,
                compression_input_tokens=(
                    int(compression_usage.get(
                        "prompt_tokens", config.token_counter(cot_to_compress)
                    ))
                    if config.strategy in {"structured", "summary", "caveman"}
                    and config.source is not CompressionSource.RULE
                    else 0
                ),
                compression_output_tokens=(
                    int(compression_usage.get(
                        "completion_tokens", config.token_counter(cres.text)
                    ))
                    if config.strategy in {"structured", "summary", "caveman"}
                    and config.source is not CompressionSource.RULE
                    else 0
                ),
            )
        )
        history.append({
            "reasoning": cres.text,
            "answer": ext.answer,
            "retain": config.strategy != "discard",
            "retain_answer": config.strategy != "discard",
        })

    return RunResult(
        task_id=task.task_id,
        config=config,
        logs=logs,
        meta={
            "strategy": config.strategy,
            "source": config.source.value,
            "seed": seed,
            "dependency_level": task.meta.get("dependency_level"),
            "grade_kind": grade_kind,
            "trace_hash": base_trace.trace_hash,
            "trace_valid": base_trace.valid,
            "trace_invalid_reasons": base_trace.invalid_reasons,
        },
    )


def _turn_reasoning(cot: str, answer: str):
    """Construye el TurnReasoning del núcleo compartido sin acoplar el import arriba."""
    from cotcompress.compression.base import TurnReasoning

    return TurnReasoning(cot=cot, answer=answer)
