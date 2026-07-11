"""Runner for paper-style sharded instructions.

The visible user shards are shared across compression conditions. The
experimental variable remains only the injected memory representation c(CoT).
"""

from __future__ import annotations

import hashlib
from typing import List

from ..compression import CompressionSource, get_strategy
from ..extraction import extract
from ..tasks.grading import grade
from .multiturn import (
    BaseTrace,
    ModelContext,
    RunConfig,
    RunResult,
    TurnLog,
    _call_with_seed,
    _last_usage,
    _scramble,
    _turn_reasoning,
)


PAPER_SHARDS_LEVEL = "paper_shards"


def assemble_sharded_context(
    system: str,
    visible_shards: List[str],
    current_shard: str,
    memory_history: List[dict],
    *,
    turn_idx: int,
    n_shards: int,
    ablate=None,
    seed: int = 0,
) -> ModelContext:
    """Build the prompt for one shard reveal."""
    memory_parts = []
    for i, blk in enumerate(memory_history):
        if not blk.get("retain", True):
            continue
        reasoning = blk["reasoning"]
        if ablate == "delete":
            reasoning = ""
        elif ablate == "scramble" and reasoning:
            reasoning = _scramble(reasoning, seed + i)
        memory_parts.append(f"[Memoria experimental del turno {i + 1}]")
        if reasoning and reasoning.strip() != (blk["answer"] or "").strip():
            memory_parts.append(f"Razonamiento previo (comprimido): {reasoning}")
        if blk.get("retain_answer", True) and blk.get("answer"):
            memory_parts.append(f"Respuesta previa: {blk['answer']}")
        memory_parts.append("")

    visible_parts = ["[Historial visible de shards]"]
    for i, shard in enumerate(visible_shards, start=1):
        visible_parts.append(f"Shard {i}/{n_shards}: {shard}")
    visible_parts.append(f"Shard {turn_idx + 1}/{n_shards}: {current_shard}")

    if turn_idx + 1 == n_shards:
        instruction = (
            "Ya recibiste todas las partes del problema. Resolvelo usando toda "
            "la informacion disponible y termina con 'Respuesta final: <numero>'."
        )
    else:
        instruction = (
            "Integra esta nueva parte del problema. Si todavia falta informacion, "
            "manten un estado breve y no inventes una respuesta final."
        )

    body = "\n".join(memory_parts + visible_parts + ["", "[Turno actual]", instruction])
    flat = f"{system}\n\n{body}"
    return ModelContext(flat, [
        {"role": "system", "content": system},
        {"role": "user", "content": body},
    ])


def freeze_sharded_instruction_trace(task, config: RunConfig) -> BaseTrace:
    """Freeze the first shard output so conditions can share the same start."""
    if config.model_call is None:
        raise ValueError("RunConfig.model_call es obligatorio para generar la traza base.")
    seed = config.seed or 0
    context = assemble_sharded_context(
        config.system_prompt,
        [],
        task.shards[0],
        [],
        turn_idx=0,
        n_shards=len(task.shards),
        seed=seed,
    )
    raw = _call_with_seed(config.model_call, context, seed=seed)
    usage = _last_usage(config.model_call)
    ext = extract(raw)
    reasons = []
    if not ext.had_explicit_cot or not ext.cot:
        reasons.append("missing_cot")
    return BaseTrace(
        raw=raw,
        context=context,
        cot=ext.cot,
        answer=ext.answer,
        trace_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        labeled_values={},
        initial_correct=False,
        valid=not reasons,
        invalid_reasons=reasons,
        prompt_tokens=int(usage.get("prompt_tokens", config.token_counter(context))),
        completion_tokens=int(usage.get("completion_tokens", config.token_counter(raw))),
    )


def run_sharded_instruction(task, config: RunConfig) -> RunResult:
    """Run a paper-style sharded instruction task under one compression strategy."""
    if config.model_call is None:
        raise ValueError("RunConfig.model_call es obligatorio para correr la conversación.")
    if not task.shards:
        raise ValueError("La tarea shardeada no tiene shards.")

    strategy = get_strategy(config.strategy)
    seed = config.seed or 0
    base_trace = config.base_trace or freeze_sharded_instruction_trace(task, config)
    grade_kind = task.meta.get("grade_kind", "gsm8k")
    visible_shards: List[str] = []
    history: List[dict] = []
    logs: List[TurnLog] = []

    for idx, shard in enumerate(task.shards):
        context = assemble_sharded_context(
            config.system_prompt,
            visible_shards,
            shard,
            history,
            turn_idx=idx,
            n_shards=len(task.shards),
            ablate=config.ablate,
            seed=seed,
        )
        raw = (
            base_trace.raw
            if idx == 0
            else _call_with_seed(config.model_call, context, seed=seed + idx)
        )
        usage = (
            {
                "prompt_tokens": base_trace.prompt_tokens,
                "completion_tokens": base_trace.completion_tokens,
            }
            if idx == 0
            else _last_usage(config.model_call)
        )
        ext = extract(raw)

        is_final_turn = idx + 1 == len(task.shards)
        reference_answer = task.reference_answer if is_final_turn else None
        correct = None
        if reference_answer is not None:
            correct = grade(ext.answer, reference_answer, kind=grade_kind)

        compressor_call = None
        if config.compressor_call is not None:
            def compressor_call(prompt):
                return _call_with_seed(
                    config.compressor_call, prompt, seed=10_000 + seed + idx
                )
        cres = strategy.compress(
            _turn_reasoning(ext.cot, ext.answer),
            source=config.source,
            llm_call=compressor_call,
        )
        compression_usage = _last_usage(config.compressor_call) if compressor_call else {}

        logs.append(TurnLog(
            turn_idx=idx,
            cot=ext.cot,
            answer=ext.answer,
            compressed=cres.text,
            correct=correct,
            prompt_tokens=int(usage.get("prompt_tokens", config.token_counter(context))),
            completion_tokens=int(usage.get("completion_tokens", config.token_counter(raw))),
            depends_on_prev=idx > 0,
            compression_ok=cres.ok,
            reference_answer=reference_answer,
            grading_basis="gold_final" if is_final_turn else "not_graded",
            trace_hash=base_trace.trace_hash,
            memory_tokens=config.token_counter(cres.text) if cres.text else 0,
            raw_cot_tokens=config.token_counter(ext.cot) if ext.cot else 0,
            compression_input_tokens=(
                int(compression_usage.get("prompt_tokens", config.token_counter(ext.cot)))
                if config.strategy in {"structured", "summary", "caveman"}
                and config.source is not CompressionSource.RULE
                else 0
            ),
            compression_output_tokens=(
                int(compression_usage.get("completion_tokens", config.token_counter(cres.text)))
                if config.strategy in {"structured", "summary", "caveman"}
                and config.source is not CompressionSource.RULE
                else 0
            ),
        ))
        history.append({
            "reasoning": cres.text,
            "answer": ext.answer,
            "retain": config.strategy != "discard",
            "retain_answer": config.strategy != "discard",
        })
        visible_shards.append(shard)

    return RunResult(
        task_id=task.task_id,
        config=config,
        logs=logs,
        meta={
            "strategy": config.strategy,
            "source": config.source.value,
            "seed": seed,
            "dependency_level": PAPER_SHARDS_LEVEL,
            "grade_kind": grade_kind,
            "trace_hash": base_trace.trace_hash,
            "trace_valid": base_trace.valid,
            "trace_invalid_reasons": base_trace.invalid_reasons,
            "task_family": "paper_math",
            "benchmark": task.meta.get("benchmark", "lost_in_conversation"),
        },
    )
