"""Preserve Thinking pilot runner.

This module is intentionally separate from ``sweep.py``. The original sweep
varies compression strategies c(CoT); this pilot varies only the Qwen chat
template policy for historical assistant reasoning.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence

import yaml

from .extraction import ExtractionResult, extract
from .metrics import metrics as M
from .runner.multiturn import DEFAULT_SYSTEM, _call_with_seed, _last_usage, detect_think_loop
from .sweep import make_callables
from .tasks.grading import grade
from .tasks.mtr_bench import (
    _extract_mtr_action,
    _mtr_action_candidates,
    _with_mtr_turn_budget,
    load_mtr_bench,
)
from .tasks.paper_math import load_paper_math
from .tasks.tool_sandbox import (
    TOOL_SANDBOX_BENCHMARK,
    TOOL_SANDBOX_LEVEL,
    extract_tool_sandbox_action,
    load_tool_sandbox,
    tool_sandbox_action_span,
)
from .tasks.tool_sandbox_official import (
    OFFICIAL_SUCCESS_THRESHOLD,
    TOOL_SANDBOX_OFFICIAL_BENCHMARK,
    TOOL_SANDBOX_OFFICIAL_LEVEL,
    OfficialFirstTurnTrace,
    freeze_official_first_turn,
    load_tool_sandbox_official,
    run_official_scenario,
)


VISIBLE_HISTORY = "visible_history"
PRESERVE_THINKING = "preserve_thinking"
PRESERVE_CONDITIONS = (VISIBLE_HISTORY, PRESERVE_THINKING)
PROTOCOL_VERSION = 3
SOURCE = "native_chat"


def _wordcount(text: str) -> int:
    return max(1, len(str(text).split()))


class NativeChatContext(str):
    """Readable prompt string carrying native chat messages and template kwargs."""

    def __new__(cls, messages: List[dict], chat_template_kwargs: dict):
        text = render_native_messages(messages, chat_template_kwargs=chat_template_kwargs)
        obj = str.__new__(cls, text)
        obj.messages = messages
        obj.chat_template_kwargs = chat_template_kwargs
        return obj


@dataclass
class PreserveRunConfig:
    condition: str = VISIBLE_HISTORY
    model_call: Optional[Callable] = None
    token_counter: Callable[[str], int] = _wordcount
    system_prompt: str = DEFAULT_SYSTEM
    seed: int = 0
    chat_template_kwargs: dict = field(default_factory=dict)


@dataclass
class PreserveBaseTrace:
    raw: str
    context: str
    cot: str
    answer: str
    trace_hash: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    had_explicit_cot: bool = False
    unclosed_thinking: bool = False
    valid: bool = True
    invalid_reasons: List[str] = field(default_factory=list)


@dataclass
class PreserveTurnLog:
    turn_idx: int
    cot: str
    answer: str
    compressed: str
    correct: Optional[bool]
    reference_answer: Optional[str]
    grading_basis: str
    trace_hash: str
    prompt_tokens: int
    completion_tokens: int
    depends_on_prev: bool
    memory_tokens: int = 0
    raw_cot_tokens: int = 0
    compression_input_tokens: int = 0
    compression_output_tokens: int = 0
    compression_ok: bool = True
    injected_error_span: Optional[str] = None
    error_survived: Optional[bool] = None
    invalid_action: bool = False
    action_type: str = "unknown"
    terminal_reason: str = "not_terminal"
    unclosed_thinking: bool = False
    milestone_score: Optional[float] = None
    repeated_tool: bool = False
    prompt_reasoning_tokens: int = 0
    prompt_reasoning_messages: int = 0
    prompt_reasoning_expected_messages: int = 0
    prompt_contains_preserved_reasoning: bool = False
    prompt_template_fallback_applied: bool = False
    loop_detected: bool = False
    loop_retries: int = 0
    loop_resolved: Optional[bool] = None


@dataclass
class PreserveRunResult:
    task_id: str
    config: PreserveRunConfig
    logs: List[PreserveTurnLog]
    meta: dict


def render_native_messages(messages: List[dict], *, chat_template_kwargs: Optional[dict] = None) -> str:
    """Render a readable approximation of what the chat template will see."""
    preserve = bool((chat_template_kwargs or {}).get("preserve_thinking"))
    lines = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant" and preserve and msg.get("reasoning_content"):
            content = f"<think>\n{msg['reasoning_content']}\n</think>\n\n{content}"
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def make_native_context(messages: List[dict], *, chat_template_kwargs: dict) -> NativeChatContext:
    return NativeChatContext(messages, chat_template_kwargs)


def condition_chat_template_kwargs(base_kwargs: dict, condition: str) -> dict:
    if condition not in PRESERVE_CONDITIONS:
        raise ValueError(f"Condicion Preserve Thinking desconocida: {condition}")
    out = dict(base_kwargs or {})
    out.setdefault("enable_thinking", True)
    out["preserve_thinking"] = condition == PRESERVE_THINKING
    return out


def assistant_message(answer: str, cot: str) -> dict:
    msg = {"role": "assistant", "content": answer or ""}
    if cot:
        msg["reasoning_content"] = cot
    return msg


def _paper_user_prompt(shard: str, *, turn_idx: int, n_shards: int) -> str:
    lines = [f"Shard {turn_idx + 1}/{n_shards}: {shard}", ""]
    if turn_idx + 1 == n_shards:
        lines.append(
            "Ya recibiste todas las partes del problema. Resolvelo usando toda "
            "la informacion disponible y termina con 'Respuesta final: <numero>'."
        )
    else:
        lines.append(
            "Integra esta nueva parte del problema. Si todavia falta informacion, "
            "manten un estado breve y no inventes una respuesta final."
        )
    return "\n".join(lines)


def _call_model(config: PreserveRunConfig, messages: List[dict], *, seed_offset: int = 0, temperature: Optional[float] = None):
    if config.model_call is None:
        raise ValueError("PreserveRunConfig.model_call es obligatorio.")
    kwargs = condition_chat_template_kwargs(config.chat_template_kwargs, config.condition)
    context = make_native_context(messages, chat_template_kwargs=kwargs)
    if temperature is not None:
        try:
            raw = config.model_call(context, seed=config.seed + seed_offset, temperature=temperature)
        except TypeError:
            # backend sin soporte de override (fake/mlx viejos): solo cambia el seed
            raw = _call_with_seed(config.model_call, context, seed=config.seed + seed_offset)
    else:
        raw = _call_with_seed(config.model_call, context, seed=config.seed + seed_offset)
    usage = _last_usage(config.model_call)
    return raw, context, usage


def freeze_preserve_paper_trace(task, config: PreserveRunConfig) -> PreserveBaseTrace:
    base_config = PreserveRunConfig(
        condition=VISIBLE_HISTORY,
        model_call=config.model_call,
        token_counter=config.token_counter,
        system_prompt=config.system_prompt,
        seed=config.seed,
        chat_template_kwargs=config.chat_template_kwargs,
    )
    messages = [
        {"role": "system", "content": base_config.system_prompt},
        {"role": "user", "content": _paper_user_prompt(task.shards[0], turn_idx=0, n_shards=len(task.shards))},
    ]
    raw, context, usage = _call_model(base_config, messages)
    ext = extract(raw)
    return _base_trace_from_raw(raw, context, ext, base_config)


def freeze_preserve_mtr_trace(env, config: PreserveRunConfig, *, max_turns: int = 12) -> PreserveBaseTrace:
    base_config = PreserveRunConfig(
        condition=VISIBLE_HISTORY,
        model_call=config.model_call,
        token_counter=config.token_counter,
        system_prompt=config.system_prompt,
        seed=config.seed,
        chat_template_kwargs=config.chat_template_kwargs,
    )
    obs = _with_mtr_turn_budget(_env_initial(env, seed=base_config.seed), turn_idx=0, max_turns=max_turns)
    messages = [
        {"role": "system", "content": base_config.system_prompt},
        {"role": "user", "content": obs},
    ]
    raw, context, usage = _call_model(base_config, messages)
    ext, unclosed_thinking = extract_mtr_generation(raw, thinking_enabled=_thinking_enabled(base_config))
    action = _extract_mtr_action(ext.answer)
    trace = _base_trace_from_raw(raw, context, ext, base_config, unclosed_thinking=unclosed_thinking)
    trace.answer = action
    return trace


def freeze_preserve_tool_sandbox_trace(env, config: PreserveRunConfig) -> PreserveBaseTrace:
    base_config = PreserveRunConfig(
        condition=VISIBLE_HISTORY,
        model_call=config.model_call,
        token_counter=config.token_counter,
        system_prompt=config.system_prompt,
        seed=config.seed,
        chat_template_kwargs=config.chat_template_kwargs,
    )
    obs = _env_initial(env, seed=base_config.seed)
    messages = [
        {"role": "system", "content": base_config.system_prompt},
        {"role": "user", "content": obs},
    ]
    raw, context, usage = _call_model(base_config, messages)
    ext, unclosed_thinking = extract_tool_sandbox_generation(
        raw, thinking_enabled=_thinking_enabled(base_config)
    )
    action = extract_tool_sandbox_action(ext.answer)
    trace = _base_trace_from_raw(
        raw, context, ext, base_config, unclosed_thinking=unclosed_thinking
    )
    trace.answer = action
    return trace


def _base_trace_from_raw(
    raw: str,
    context: NativeChatContext,
    ext,
    config: PreserveRunConfig,
    *,
    unclosed_thinking: bool = False,
) -> PreserveBaseTrace:
    usage = _last_usage(config.model_call)
    reasons = []
    if not raw.strip():
        reasons.append("empty_generation")
    return PreserveBaseTrace(
        raw=raw,
        context=str(context),
        cot=ext.cot,
        answer=ext.answer,
        trace_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        prompt_tokens=int(usage.get("prompt_tokens", config.token_counter(str(context)))),
        completion_tokens=int(usage.get("completion_tokens", config.token_counter(raw))),
        had_explicit_cot=ext.had_explicit_cot,
        unclosed_thinking=unclosed_thinking,
        valid=not reasons,
        invalid_reasons=reasons,
    )


def run_preserve_paper_math(task, config: PreserveRunConfig, *, base_trace: PreserveBaseTrace) -> PreserveRunResult:
    messages = [{"role": "system", "content": config.system_prompt}]
    logs: List[PreserveTurnLog] = []
    grade_kind = task.meta.get("grade_kind", "gsm8k")

    for idx, shard in enumerate(task.shards):
        current = messages + [
            {"role": "user", "content": _paper_user_prompt(shard, turn_idx=idx, n_shards=len(task.shards))}
        ]
        if idx == 0:
            raw = base_trace.raw
            usage = {
                "prompt_tokens": base_trace.prompt_tokens,
                "completion_tokens": base_trace.completion_tokens,
            }
            context = make_native_context(
                current,
                chat_template_kwargs=condition_chat_template_kwargs(config.chat_template_kwargs, config.condition),
            )
        else:
            raw, context, usage = _call_model(config, current, seed_offset=idx)
        ext = extract(raw)
        is_final = idx + 1 == len(task.shards)
        reference = task.reference_answer if is_final else None
        correct = grade(ext.answer, reference, kind=grade_kind) if reference is not None else None
        logs.append(_make_log(
            idx,
            ext,
            answer=ext.answer,
            correct=correct,
            reference_answer=reference,
            grading_basis="gold_final" if is_final else "not_graded",
            trace_hash=base_trace.trace_hash,
            context=context,
            raw=raw,
            usage=usage,
            config=config,
            depends_on_prev=idx > 0,
        ))
        messages = current + [assistant_message(ext.answer, ext.cot)]

    return PreserveRunResult(
        task_id=task.task_id,
        config=config,
        logs=logs,
        meta=_meta(config, task.task_id, "paper_shards", base_trace.trace_hash, "paper_math"),
    )


def run_preserve_mtr(
    env,
    config: PreserveRunConfig,
    *,
    base_trace: PreserveBaseTrace,
    max_turns: int = 12,
    max_context_tokens: Optional[int] = None,
    loop_retries: int = 0,
    retry_temperatures: tuple = (0.6, 0.9),
) -> PreserveRunResult:
    obs = _env_initial(env, seed=config.seed)
    messages = [{"role": "system", "content": config.system_prompt}]
    logs: List[PreserveTurnLog] = []
    stopped = False
    exit_reason = "timeout"

    for idx in range(max_turns):
        turn_obs = _with_mtr_turn_budget(obs, turn_idx=idx, max_turns=max_turns)
        current = messages + [{"role": "user", "content": turn_obs}]
        loop_detected = False
        retries_used = 0
        loop_resolved: Optional[bool] = None
        if idx == 0:
            raw = base_trace.raw
            usage = {
                "prompt_tokens": base_trace.prompt_tokens,
                "completion_tokens": base_trace.completion_tokens,
            }
            context = make_native_context(
                current,
                chat_template_kwargs=condition_chat_template_kwargs(config.chat_template_kwargs, config.condition),
            )
        else:
            raw, context, usage = _call_model(config, current, seed_offset=idx)
            # Retry anti-loop: si el razonamiento rumia, re-tirar el MISMO turno
            # con sampling (temperatura + seed distinto). Sin repeat_penalty ni
            # DRY: con Qwen 3.6 empujan al modelo a degenerar en emojis. La doc
            # de Qwen ya advierte que greedy (temp 0.0) produce repeticion en
            # thinking mode; esto aplica ese fix solo al turno afectado.
            loop_detected = detect_think_loop(raw)
            if loop_detected and loop_retries > 0:
                loop_resolved = False
                for attempt in range(min(loop_retries, len(retry_temperatures))):
                    retries_used += 1
                    raw2, context2, usage2 = _call_model(
                        config,
                        current,
                        seed_offset=idx + 101 * (attempt + 1),
                        temperature=retry_temperatures[attempt],
                    )
                    raw, context, usage = raw2, context2, usage2
                    if not detect_think_loop(raw2):
                        loop_resolved = True
                        break
        ext, unclosed_thinking = extract_mtr_generation(raw, thinking_enabled=_thinking_enabled(config))
        action = _extract_mtr_action(ext.answer)
        action_type = _mtr_action_type(action)
        feedback, done, correct = env.step(action)
        invalid_action = _mtr_invalid_action(action, feedback, done=done)
        terminal_reason = _mtr_terminal_reason(
            done=done,
            correct=correct,
            invalid_action=invalid_action,
        )
        logs.append(_make_log(
            idx,
            ext,
            answer=action,
            correct=correct,
            reference_answer=getattr(env, "reference_answer", None),
            grading_basis="env",
            trace_hash=base_trace.trace_hash,
            context=context,
            raw=raw,
            usage=usage,
            config=config,
            depends_on_prev=idx > 0,
            invalid_action=invalid_action,
            action_type=action_type,
            terminal_reason=terminal_reason,
            unclosed_thinking=unclosed_thinking,
            loop_detected=loop_detected,
            loop_retries=retries_used,
            loop_resolved=loop_resolved,
        ))
        messages = current + [assistant_message(action, ext.cot)]
        obs = feedback
        if done:
            stopped = True
            exit_reason = terminal_reason
            break
        # Watchdog de contexto: corta el episodio cuando el presupuesto de
        # contexto (prompt+completion del ultimo turno) se agota, en lugar de
        # depender solo de max_turns. El limite real es la ventana del server.
        used_ctx = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
        if max_context_tokens and used_ctx >= max_context_tokens:
            stopped = True
            exit_reason = "context_budget"
            logs[-1].terminal_reason = "context_budget"
            break

    if logs and not stopped and logs[-1].correct is None:
        logs[-1].correct = False
        logs[-1].terminal_reason = "timeout"
        exit_reason = "timeout"
    elif not logs:
        exit_reason = "empty_episode"

    meta = _meta(config, env.task_id, "interactive", base_trace.trace_hash, "mtr_bench")
    meta["exit_reason"] = exit_reason
    return PreserveRunResult(
        task_id=env.task_id,
        config=config,
        logs=logs,
        meta=meta,
    )


def run_preserve_tool_sandbox(
    env,
    config: PreserveRunConfig,
    *,
    base_trace: PreserveBaseTrace,
    max_turns: int = 8,
) -> PreserveRunResult:
    obs = _env_initial(env, seed=config.seed)
    messages = [{"role": "system", "content": config.system_prompt}]
    logs: List[PreserveTurnLog] = []
    stopped = False
    exit_reason = "timeout"

    for idx in range(max_turns):
        current = messages + [{"role": "user", "content": obs}]
        if idx == 0:
            raw = base_trace.raw
            usage = {
                "prompt_tokens": base_trace.prompt_tokens,
                "completion_tokens": base_trace.completion_tokens,
            }
            context = make_native_context(
                current,
                chat_template_kwargs=condition_chat_template_kwargs(config.chat_template_kwargs, config.condition),
            )
        else:
            raw, context, usage = _call_model(config, current, seed_offset=idx)
        ext, unclosed_thinking = extract_tool_sandbox_generation(
            raw, thinking_enabled=_thinking_enabled(config)
        )
        action = extract_tool_sandbox_action(ext.answer)
        step = env.step(action)
        logs.append(_make_log(
            idx,
            ext,
            answer=action,
            correct=step.correct,
            reference_answer=getattr(env, "reference_answer", None),
            grading_basis="env_milestones",
            trace_hash=base_trace.trace_hash,
            context=context,
            raw=raw,
            usage=usage,
            config=config,
            depends_on_prev=idx > 0,
            invalid_action=step.invalid_action,
            action_type=step.action_type,
            terminal_reason=step.terminal_reason,
            unclosed_thinking=unclosed_thinking,
            milestone_score=step.milestone_score,
            repeated_tool=step.repeated_tool,
        ))
        messages = current + [assistant_message(action, ext.cot)]
        obs = step.feedback
        if step.done:
            stopped = True
            exit_reason = step.terminal_reason
            break

    if logs and not stopped and logs[-1].correct is None:
        logs[-1].correct = False
        logs[-1].terminal_reason = "timeout"
        exit_reason = "timeout"
    elif not logs:
        exit_reason = "empty_episode"

    meta = _meta(config, env.task_id, TOOL_SANDBOX_LEVEL, base_trace.trace_hash, TOOL_SANDBOX_BENCHMARK)
    meta["exit_reason"] = exit_reason
    return PreserveRunResult(
        task_id=env.task_id,
        config=config,
        logs=logs,
        meta=meta,
    )


def freeze_preserve_tool_sandbox_official_trace(
    task,
    config: PreserveRunConfig,
) -> PreserveBaseTrace:
    base_config = PreserveRunConfig(
        condition=VISIBLE_HISTORY,
        model_call=config.model_call,
        token_counter=config.token_counter,
        system_prompt=config.system_prompt,
        seed=config.seed,
        chat_template_kwargs=config.chat_template_kwargs,
    )
    official = freeze_official_first_turn(task, base_config)
    return PreserveBaseTrace(
        raw=official.raw,
        context=official.context,
        cot=official.cot,
        answer=official.answer,
        trace_hash=official.trace_hash,
        prompt_tokens=official.prompt_tokens,
        completion_tokens=official.completion_tokens,
        had_explicit_cot=official.had_explicit_cot,
        unclosed_thinking=official.unclosed_thinking,
        valid=official.valid,
        invalid_reasons=official.invalid_reasons,
    )


def run_preserve_tool_sandbox_official(
    task,
    config: PreserveRunConfig,
    *,
    base_trace: PreserveBaseTrace,
    output_dir: str,
    max_messages: Optional[int] = None,
) -> PreserveRunResult:
    official_trace = OfficialFirstTurnTrace(
        raw=base_trace.raw,
        context=base_trace.context,
        cot=base_trace.cot,
        answer=base_trace.answer,
        trace_hash=base_trace.trace_hash,
        prompt_tokens=base_trace.prompt_tokens,
        completion_tokens=base_trace.completion_tokens,
        had_explicit_cot=base_trace.had_explicit_cot,
        unclosed_thinking=base_trace.unclosed_thinking,
        valid=base_trace.valid,
        invalid_reasons=base_trace.invalid_reasons,
    )
    outcome = run_official_scenario(
        task,
        config,
        base_trace=official_trace,
        output_directory=output_dir,
        max_messages=max_messages,
    )
    metrics = outcome.metrics
    success = (
        metrics.get("exception_type") is None
        and float(metrics.get("similarity", 0.0)) >= OFFICIAL_SUCCESS_THRESHOLD
    )
    exit_reason = _official_exit_reason(metrics, success=success, max_messages=max_messages)
    logs: List[PreserveTurnLog] = []
    records = outcome.records
    for idx, record in enumerate(records):
        is_last = idx + 1 == len(records)
        terminal = exit_reason if is_last else "not_terminal"
        ext = ExtractionResult(
            cot=record.cot,
            answer=record.answer,
            had_explicit_cot=record.had_explicit_cot,
        )
        logs.append(_make_log(
            idx,
            ext,
            answer=record.answer,
            correct=success if is_last else None,
            reference_answer="official_tool_sandbox_milestones" if is_last else None,
            grading_basis="official_tool_sandbox",
            trace_hash=base_trace.trace_hash,
            context=record.prompt,
            raw=record.raw,
            usage={
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": record.completion_tokens,
                "prompt_reasoning_tokens": record.prompt_reasoning_tokens,
                "prompt_reasoning_messages": record.prompt_reasoning_messages,
                "prompt_reasoning_expected_messages": record.prompt_reasoning_expected_messages,
                "prompt_contains_preserved_reasoning": record.prompt_contains_preserved_reasoning,
                "prompt_template_fallback_applied": record.prompt_template_fallback_applied,
            },
            config=config,
            depends_on_prev=idx > 0,
            invalid_action=record.invalid_action,
            action_type=record.action_type,
            terminal_reason=terminal,
            unclosed_thinking=record.unclosed_thinking,
            milestone_score=float(metrics.get("milestone_similarity", 0.0)) if is_last else None,
        ))
    if not logs:
        ext = ExtractionResult(cot="", answer="", had_explicit_cot=False)
        logs.append(_make_log(
            0,
            ext,
            answer="",
            correct=False,
            reference_answer="official_tool_sandbox_milestones",
            grading_basis="official_tool_sandbox",
            trace_hash=base_trace.trace_hash,
            context="",
            raw="",
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            config=config,
            depends_on_prev=False,
            invalid_action=True,
            action_type="none",
            terminal_reason=exit_reason,
            milestone_score=float(metrics.get("milestone_similarity", 0.0)),
        ))

    meta = _meta(
        config,
        task.task_id,
        TOOL_SANDBOX_OFFICIAL_LEVEL,
        base_trace.trace_hash,
        TOOL_SANDBOX_OFFICIAL_BENCHMARK,
    )
    meta["exit_reason"] = exit_reason
    meta["official_metrics"] = metrics
    meta["artifacts"] = {
        "output_directory": outcome.output_directory,
        "conversation_path": outcome.conversation_path,
        "pretty_print_path": outcome.pretty_print_path,
    }
    meta["categories"] = list(getattr(task, "categories", []))
    return PreserveRunResult(
        task_id=task.task_id,
        config=config,
        logs=logs,
        meta=meta,
    )


def _make_log(
    turn_idx: int,
    ext,
    *,
    answer: str,
    correct: Optional[bool],
    reference_answer: Optional[str],
    grading_basis: str,
    trace_hash: str,
    context: NativeChatContext,
    raw: str,
    usage: dict,
    config: PreserveRunConfig,
    depends_on_prev: bool,
    invalid_action: bool = False,
    action_type: str = "unknown",
    terminal_reason: str = "not_terminal",
    unclosed_thinking: bool = False,
    milestone_score: Optional[float] = None,
    repeated_tool: bool = False,
    loop_detected: bool = False,
    loop_retries: int = 0,
    loop_resolved: Optional[bool] = None,
) -> PreserveTurnLog:
    stored_reasoning = ext.cot if config.condition == PRESERVE_THINKING else ""
    return PreserveTurnLog(
        turn_idx=turn_idx,
        cot=ext.cot,
        answer=answer,
        compressed=stored_reasoning,
        correct=correct,
        reference_answer=reference_answer,
        grading_basis=grading_basis,
        trace_hash=trace_hash,
        prompt_tokens=int(usage.get("prompt_tokens", config.token_counter(str(context)))),
        completion_tokens=int(usage.get("completion_tokens", config.token_counter(raw))),
        depends_on_prev=depends_on_prev,
        memory_tokens=config.token_counter(stored_reasoning) if stored_reasoning else 0,
        raw_cot_tokens=config.token_counter(ext.cot) if ext.cot else 0,
        prompt_reasoning_tokens=int(usage.get("prompt_reasoning_tokens", 0) or 0),
        prompt_reasoning_messages=int(usage.get("prompt_reasoning_messages", 0) or 0),
        prompt_reasoning_expected_messages=int(usage.get("prompt_reasoning_expected_messages", 0) or 0),
        prompt_contains_preserved_reasoning=bool(usage.get("prompt_contains_preserved_reasoning", False)),
        prompt_template_fallback_applied=bool(usage.get("prompt_template_fallback_applied", False)),
        invalid_action=invalid_action,
        action_type=action_type,
        terminal_reason=terminal_reason,
        unclosed_thinking=unclosed_thinking,
        milestone_score=milestone_score,
        repeated_tool=repeated_tool,
        loop_detected=loop_detected,
        loop_retries=loop_retries,
        loop_resolved=loop_resolved,
    )


def _meta(config: PreserveRunConfig, task_id: str, level: str, trace_hash: str, benchmark: str) -> dict:
    return {
        "condition": config.condition,
        "strategy": config.condition,
        "source": SOURCE,
        "dependency_level": level,
        "seed": config.seed,
        "task_id": task_id,
        "trace_hash": trace_hash,
        "benchmark": benchmark,
        "protocol_version": PROTOCOL_VERSION,
    }


def _env_initial(env, *, seed: int):
    try:
        return env.initial(seed=seed)
    except TypeError:
        return env.initial()


_MTR_ACTION_RE = re.compile(r"^My\s+(Query|Answer|Choice|Guess|Move|Operation)\s*:", re.I)
def _thinking_enabled(config: PreserveRunConfig) -> bool:
    return condition_chat_template_kwargs(config.chat_template_kwargs, config.condition).get(
        "enable_thinking", True
    ) is not False


def extract_mtr_generation(raw: str, *, thinking_enabled: bool = True):
    """Extract reasoning/action from Qwen MTR generations.

    Qwen's chat template primes generation with ``<think>\n``. MLX returns only
    generated tokens, so a truncated generation can contain reasoning followed by
    an action line but no opening tag or closing ``</think>``. For MTR we can
    still preserve the generated reasoning by splitting before the last action
    line, while recording that the thinking block was unclosed.
    """
    ext = extract(raw)
    if ext.had_explicit_cot or not thinking_enabled:
        return ext, False

    candidates = sorted(_mtr_action_candidates(raw or ""), key=lambda item: item[0])
    if not candidates:
        if thinking_enabled and (raw or "").strip():
            return ExtractionResult(
                cot=(raw or "").strip(),
                answer="",
                had_explicit_cot=False,
            ), True
        return ext, False
    pos, answer = candidates[-1]
    cot = (raw or "")[:pos].strip()
    if not cot:
        return ExtractionResult(cot="", answer=answer, had_explicit_cot=False), False
    return ExtractionResult(cot=cot, answer=answer, had_explicit_cot=False), True


def extract_tool_sandbox_generation(raw: str, *, thinking_enabled: bool = True):
    """Extract reasoning/action from ToolSandbox-style generations."""
    ext = extract(raw)
    if ext.had_explicit_cot or not thinking_enabled:
        return ext, False

    span = tool_sandbox_action_span(raw or "")
    if span is None:
        return ext, False
    start, _end, action = span
    cot = (raw or "")[:start].strip()
    if not cot:
        return ExtractionResult(cot="", answer=action, had_explicit_cot=False), False
    return ExtractionResult(cot=cot, answer=action, had_explicit_cot=False), True


def _mtr_invalid_action(action: str, feedback: str, *, done: Optional[bool] = None) -> bool:
    if not _MTR_ACTION_RE.search(action or ""):
        return True
    if done is False:
        return False
    text = str(feedback or "").lower()
    return "invalid" in text


def _mtr_action_type(action: str) -> str:
    match = _MTR_ACTION_RE.search(action or "")
    return match.group(1).lower() if match else "unknown"


def _mtr_terminal_reason(*, done: bool, correct: Optional[bool], invalid_action: bool) -> str:
    if not done:
        return "not_terminal"
    if invalid_action:
        return "invalid_action"
    if correct is True:
        return "success"
    return "stopped_without_success"


def _official_exit_reason(metrics: dict, *, success: bool, max_messages: Optional[int]) -> str:
    if metrics.get("exception_type"):
        return "exception"
    if success:
        return "success"
    if max_messages is not None and int(metrics.get("turn_count", 0)) >= int(max_messages):
        return "timeout"
    return "stopped_without_success"


def dump_preserve_result(r: PreserveRunResult) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "experiment_kind": "preserve_thinking",
        "condition": r.meta["condition"],
        "strategy": r.meta["strategy"],
        "source": r.meta["source"],
        "dependency_level": r.meta["dependency_level"],
        "seed": r.meta["seed"],
        "task_id": r.task_id,
        "trace_hash": r.meta["trace_hash"],
        "benchmark": r.meta["benchmark"],
        "exit_reason": r.meta.get("exit_reason"),
        "official_metrics": r.meta.get("official_metrics"),
        "artifacts": r.meta.get("artifacts"),
        "categories": r.meta.get("categories"),
        "logs": [log.__dict__ for log in r.logs],
    }


def load_preserve_results(path: str) -> List[SimpleNamespace]:
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("protocol_version") != PROTOCOL_VERSION:
                continue
            logs = [SimpleNamespace(**lg) for lg in d["logs"]]
            out.append(SimpleNamespace(
                task_id=d["task_id"],
                logs=logs,
                meta={
                    "condition": d["condition"],
                    "strategy": d["strategy"],
                    "source": d["source"],
                    "dependency_level": d["dependency_level"],
                    "seed": d["seed"],
                    "trace_hash": d.get("trace_hash"),
                    "benchmark": d.get("benchmark"),
                    "protocol_version": d.get("protocol_version"),
                    "exit_reason": d.get("exit_reason"),
                    "official_metrics": d.get("official_metrics"),
                    "artifacts": d.get("artifacts"),
                    "categories": d.get("categories"),
                },
            ))
    return out


def _result_key(condition: str, level: str, seed: int, task_id: str) -> str:
    return f"preserve_v1|{condition}|{level}|{seed}|{task_id}"


def _trace_key(level: str, seed: int, task_id: str) -> str:
    return f"{level}|{seed}|{task_id}"


def _existing_keys(path: str):
    keys = set()
    for r in load_preserve_results(path):
        keys.add(_result_key(r.meta["condition"], r.meta["dependency_level"], r.meta["seed"], r.task_id))
    return keys


def _dump_base_trace(trace: PreserveBaseTrace, *, level: str, seed: int, task_id: str) -> dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "dependency_level": level,
        "seed": seed,
        "task_id": task_id,
        "raw": trace.raw,
        "context": trace.context,
        "cot": trace.cot,
        "answer": trace.answer,
        "trace_hash": trace.trace_hash,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
        "had_explicit_cot": trace.had_explicit_cot,
        "unclosed_thinking": trace.unclosed_thinking,
        "valid": trace.valid,
        "invalid_reasons": trace.invalid_reasons,
    }


def _load_base_traces(path: str) -> Dict[str, PreserveBaseTrace]:
    traces = {}
    if not os.path.exists(path):
        return traces
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("protocol_version") != PROTOCOL_VERSION:
                continue
            traces[_trace_key(d["dependency_level"], d["seed"], d["task_id"])] = PreserveBaseTrace(
                raw=d["raw"],
                context=d["context"],
                cot=d.get("cot", ""),
                answer=d.get("answer", ""),
                trace_hash=d["trace_hash"],
                prompt_tokens=d.get("prompt_tokens", 0),
                completion_tokens=d.get("completion_tokens", 0),
                had_explicit_cot=d.get("had_explicit_cot", False),
                unclosed_thinking=d.get("unclosed_thinking", False),
                valid=d.get("valid", True),
                invalid_reasons=d.get("invalid_reasons", []),
            )
    return traces


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _get(cfg, *keys, default=None):
    cur = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _normalize_benchmark_names(names: Optional[Sequence[str] | str]) -> Optional[List[str]]:
    if names is None:
        return None
    if isinstance(names, str):
        raw = [p.strip() for p in names.split(",")]
    else:
        raw = [str(p).strip() for p in names]
    aliases = {
        "lost_in_conversation_math": "paper_math",
        "paper_shards": "paper_math",
        "mtr": "mtr_bench",
        "toolsandbox": TOOL_SANDBOX_BENCHMARK,
        "tool_sandbox_inspired": TOOL_SANDBOX_BENCHMARK,
        "toolsandbox_official": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
        "official_toolsandbox": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
    }
    out = [aliases.get(name, name) for name in raw if name]
    return out or None


def _configured_families(cfg, benchmarks: Optional[Sequence[str] | str] = None) -> List[str]:
    override = _normalize_benchmark_names(benchmarks)
    if override:
        return override
    families = _get(cfg, "tasks", "families", default=None)
    if families:
        return _normalize_benchmark_names(families) or ["paper_math"]
    return _normalize_benchmark_names(_get(cfg, "tasks", "family", default="paper_math")) or ["paper_math"]


def _family_data(cfg, family: str) -> dict:
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    if isinstance(data, dict) and isinstance(data.get(family), dict):
        return data[family]
    return data if isinstance(data, dict) else {}


def build_preserve_tasks(
    cfg,
    *,
    benchmarks: Optional[Sequence[str] | str] = None,
) -> Dict[str, list]:
    families = _configured_families(cfg, benchmarks)
    tasks_by_level: Dict[str, list] = {}
    for family in families:
        data_cfg = _family_data(cfg, family)
        for level, tasks in _build_preserve_tasks_for_family(family, data_cfg).items():
            tasks_by_level.setdefault(level, []).extend(tasks)
    return tasks_by_level


def _build_preserve_tasks_for_family(family: str, data_cfg: dict) -> Dict[str, list]:
    if family in {"paper_math", "lost_in_conversation_math"}:
        return {
            "paper_shards": load_paper_math(
                n=data_cfg.get("n_problems", 20),
                path=data_cfg.get("path"),
            )
        }
    if family == "mtr_bench":
        return {
            "interactive": load_mtr_bench(
                n=data_cfg.get("n_tasks", 10),
                path=data_cfg.get("path"),
                split=data_cfg.get("split", "test"),
                categories=data_cfg.get("categories"),
                game_types=data_cfg.get("game_types"),
            )
        }
    if family == TOOL_SANDBOX_BENCHMARK:
        return {
            TOOL_SANDBOX_LEVEL: load_tool_sandbox(
                n=data_cfg.get("n_tasks", 3),
                path=data_cfg.get("path"),
            )
        }
    if family == TOOL_SANDBOX_OFFICIAL_BENCHMARK:
        return {
            TOOL_SANDBOX_OFFICIAL_LEVEL: load_tool_sandbox_official(
                n=data_cfg.get("n_tasks", data_cfg.get("n_scenarios", 10)),
                path=data_cfg.get("path") or data_cfg.get("upstream_path"),
                scenario_names=data_cfg.get("scenario_names"),
                test_mode=bool(data_cfg.get("test_mode", False)),
                categories=data_cfg.get("categories"),
                exclude_external_api=bool(data_cfg.get("exclude_external_api", True)),
                preferred_tool_backend=data_cfg.get("preferred_tool_backend", "DEFAULT"),
            )
        }
    raise ValueError(
        "Preserve Thinking solo soporta paper_math, mtr_bench, "
        f"{TOOL_SANDBOX_BENCHMARK} y {TOOL_SANDBOX_OFFICIAL_BENCHMARK}, no {family!r}"
    )


def _preserve_task_family(task) -> str:
    if hasattr(task, "shards"):
        return "paper_math"
    if getattr(task, "benchmark", None) == TOOL_SANDBOX_OFFICIAL_BENCHMARK:
        return TOOL_SANDBOX_OFFICIAL_BENCHMARK
    if getattr(task, "benchmark", None) == TOOL_SANDBOX_BENCHMARK:
        return TOOL_SANDBOX_BENCHMARK
    return "mtr_bench"


def run_preserve_sweep(
    config_path: str,
    *,
    out_dir: Optional[str] = None,
    dry_run: bool = False,
    limit: Optional[int] = None,
    benchmarks: Optional[Sequence[str] | str] = None,
) -> str:
    cfg = load_config(config_path)
    out_dir = out_dir or _get(cfg, "output", "dir", default=None) or os.path.join(
        "results", cfg.get("experiment", "preserve_thinking")
    )
    os.makedirs(out_dir, exist_ok=True)
    jsonl = os.path.join(out_dir, "results.jsonl")
    traces_jsonl = os.path.join(out_dir, "base_traces.jsonl")

    conditions = cfg.get("conditions", list(PRESERVE_CONDITIONS))
    unknown = [c for c in conditions if c not in PRESERVE_CONDITIONS]
    if unknown:
        raise ValueError(f"Condiciones Preserve Thinking desconocidas: {unknown}")
    seeds = cfg.get("seeds", [0])
    max_turns = _get(cfg, "max_turns", default=12)
    max_context_tokens = _get(cfg, "max_context_tokens", default=None)
    loop_retries = int(_get(cfg, "loop_retries", default=0) or 0)
    retry_temperatures = tuple(_get(cfg, "retry_temperatures", default=[0.6, 0.9]) or [0.6, 0.9])
    chat_template_kwargs = _get(cfg, "model", "chat_template_kwargs", default={}) or {}
    system_prompt = _get(cfg, "model", "system_prompt", default=None) or DEFAULT_SYSTEM

    model_call, _compressor_call, token_counter = make_callables(cfg, dry_run=dry_run)
    tasks_by_level = build_preserve_tasks(cfg, benchmarks=benchmarks)
    if limit:
        tasks_by_level = {k: v[:limit] for k, v in tasks_by_level.items()}

    done = _existing_keys(jsonl)
    traces = _load_base_traces(traces_jsonl)
    n_new = 0
    with open(jsonl, "a") as fout, open(traces_jsonl, "a") as ftraces:
        for level, tasks in tasks_by_level.items():
            for seed in seeds:
                for task in tasks:
                    base_config = PreserveRunConfig(
                        condition=VISIBLE_HISTORY,
                        model_call=model_call,
                        token_counter=token_counter,
                        system_prompt=system_prompt,
                        seed=seed,
                        chat_template_kwargs=chat_template_kwargs,
                    )
                    tk = _trace_key(level, seed, task.task_id)
                    trace = traces.get(tk)
                    task_family = _preserve_task_family(task)
                    if trace is None:
                        if task_family == "mtr_bench":
                            trace = freeze_preserve_mtr_trace(task, base_config, max_turns=max_turns)
                        elif task_family == TOOL_SANDBOX_OFFICIAL_BENCHMARK:
                            trace = freeze_preserve_tool_sandbox_official_trace(task, base_config)
                        elif task_family == TOOL_SANDBOX_BENCHMARK:
                            trace = freeze_preserve_tool_sandbox_trace(task, base_config)
                        else:
                            trace = freeze_preserve_paper_trace(task, base_config)
                        traces[tk] = trace
                        ftraces.write(json.dumps(_dump_base_trace(
                            trace, level=level, seed=seed, task_id=task.task_id
                        )) + "\n")
                        ftraces.flush()
                    for condition in conditions:
                        key = _result_key(condition, level, seed, task.task_id)
                        if key in done:
                            continue
                        run_config = PreserveRunConfig(
                            condition=condition,
                            model_call=model_call,
                            token_counter=token_counter,
                            system_prompt=system_prompt,
                            seed=seed,
                            chat_template_kwargs=chat_template_kwargs,
                        )
                        if task_family == "mtr_bench":
                            result = run_preserve_mtr(
                                task,
                                run_config,
                                base_trace=trace,
                                max_turns=max_turns,
                                max_context_tokens=max_context_tokens,
                                loop_retries=loop_retries,
                                retry_temperatures=retry_temperatures,
                            )
                        elif task_family == TOOL_SANDBOX_OFFICIAL_BENCHMARK:
                            result = run_preserve_tool_sandbox_official(
                                task,
                                run_config,
                                base_trace=trace,
                                output_dir=out_dir,
                                max_messages=max_turns,
                            )
                        elif task_family == TOOL_SANDBOX_BENCHMARK:
                            result = run_preserve_tool_sandbox(
                                task, run_config, base_trace=trace, max_turns=max_turns
                            )
                        else:
                            result = run_preserve_paper_math(task, run_config, base_trace=trace)
                        fout.write(json.dumps(dump_preserve_result(result)) + "\n")
                        fout.flush()
                        done.add(key)
                        n_new += 1
    print(f"[preserve] corridas nuevas: {n_new}; resultados en {jsonl}")
    analyze_preserve(out_dir)
    return jsonl


def analyze_preserve(out_dir: str):
    results = load_preserve_results(os.path.join(out_dir, "results.jsonl"))
    if not results:
        print("[preserve:analyze] sin resultados.")
        return
    by_condition: Dict[str, list] = {}
    for result in results:
        by_condition.setdefault(result.meta["condition"], []).append(result)

    metrics_out = {}
    for condition, runs in by_condition.items():
        metrics_out[condition] = _preserve_metrics_row(runs)

    preserve = by_condition.get(PRESERVE_THINKING, [])
    visible = by_condition.get(VISIBLE_HISTORY, [])
    delta, ci, n_pairs, n_tasks = M.paired_performance_delta(preserve, visible)
    metrics_out["paired_delta_preserve_vs_visible"] = {
        "delta": delta,
        "ci95": ci,
        "n_pairs": n_pairs,
        "n_tasks": n_tasks,
    }

    by_benchmark: Dict[str, Dict[str, list]] = {}
    for result in results:
        benchmark = result.meta.get("benchmark") or "unknown"
        by_benchmark.setdefault(benchmark, {}).setdefault(result.meta["condition"], []).append(result)
    metrics_out["by_benchmark"] = {}
    for benchmark, grouped in sorted(by_benchmark.items()):
        bench_metrics = {}
        for condition, runs in grouped.items():
            bench_metrics[condition] = _preserve_metrics_row(runs)
        bench_preserve = grouped.get(PRESERVE_THINKING, [])
        bench_visible = grouped.get(VISIBLE_HISTORY, [])
        b_delta, b_ci, b_pairs, b_tasks = M.paired_performance_delta(
            bench_preserve, bench_visible
        )
        bench_metrics["paired_delta_preserve_vs_visible"] = {
            "delta": b_delta,
            "ci95": b_ci,
            "n_pairs": b_pairs,
            "n_tasks": b_tasks,
        }
        metrics_out["by_benchmark"][benchmark] = bench_metrics

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)

    print("\n=== Preserve Thinking metrics ===")
    for condition in PRESERVE_CONDITIONS:
        if condition not in metrics_out:
            continue
        row = metrics_out[condition]
        print(
            f"{condition:18s} perf={row['performance']:.2f} "
            f"tokens={row['mean_tokens_per_conversation']:.0f} "
            f"turns={row['mean_turns_to_stop']:.2f} "
            f"invalid={row['invalid_action_rate']:.2f} "
            f"answers={row['answer_attempt_rate']:.2f} "
            f"timeouts={row['timeout_rate']:.2f} "
            f"cot_tok={row['mean_raw_cot_tokens_per_turn']:.1f} "
            f"unclosed={row['unclosed_thinking_rate']:.2f} "
            f"pt_eff={row['pt_effective_rate']:.2f} "
            f"loops={row['loops_detected']} (resueltos={row['loops_resolved']}) "
            f"exits={row['exit_reason_counts']}"
        )
    if len(metrics_out["by_benchmark"]) > 1:
        print("\n=== Preserve Thinking metrics by benchmark ===")
        for benchmark, bench_metrics in metrics_out["by_benchmark"].items():
            parts = []
            for condition in PRESERVE_CONDITIONS:
                if condition in bench_metrics:
                    parts.append(f"{condition}={bench_metrics[condition]['performance']:.2f}")
            print(f"{benchmark:22s} " + " ".join(parts))
    print(f"[preserve:analyze] metrics.json en {out_dir}/")


def _preserve_metrics_row(runs: list) -> dict:
    token_values = [M.conversation_tokens(r) for r in runs]
    prompt_token_values = [
        sum(int(getattr(log, "prompt_tokens", 0) or 0) for log in r.logs)
        for r in runs
    ]
    completion_token_values = [
        sum(int(getattr(log, "completion_tokens", 0) or 0) for log in r.logs)
        for r in runs
    ]
    prompt_reasoning_token_values = [
        sum(int(getattr(log, "prompt_reasoning_tokens", 0) or 0) for log in r.logs)
        for r in runs
    ]
    turn_values = [len(r.logs) for r in runs]
    invalid_values = [
        1.0 if _log_invalid_action(log) else 0.0
        for r in runs
        for log in r.logs
    ]
    raw_cot_values = [
        float(getattr(log, "raw_cot_tokens", 0) or 0)
        for r in runs
        for log in r.logs
    ]
    unclosed_values = [
        1.0 if getattr(log, "unclosed_thinking", False) else 0.0
        for r in runs
        for log in r.logs
    ]
    repeated_values = [
        1.0 if getattr(log, "repeated_tool", False) else 0.0
        for r in runs
        for log in r.logs
    ]
    pt_effective_values = [
        1.0 if getattr(log, "prompt_contains_preserved_reasoning", False) else 0.0
        for r in runs
        for log in r.logs
        if int(getattr(log, "prompt_reasoning_expected_messages", 0) or 0) > 0
    ]
    milestone_values = [
        float(getattr(r.logs[-1], "milestone_score"))
        for r in runs
        if r.logs and getattr(r.logs[-1], "milestone_score", None) is not None
    ]
    official_similarity_values = [
        float(r.meta.get("official_metrics", {}).get("similarity"))
        for r in runs
        if isinstance(r.meta.get("official_metrics"), dict)
        and r.meta.get("official_metrics", {}).get("similarity") is not None
    ]
    official_milestone_values = [
        float(r.meta.get("official_metrics", {}).get("milestone_similarity"))
        for r in runs
        if isinstance(r.meta.get("official_metrics"), dict)
        and r.meta.get("official_metrics", {}).get("milestone_similarity") is not None
    ]
    official_minefield_values = [
        float(r.meta.get("official_metrics", {}).get("minefield_similarity"))
        for r in runs
        if isinstance(r.meta.get("official_metrics"), dict)
        and r.meta.get("official_metrics", {}).get("minefield_similarity") is not None
    ]
    official_exception_values = [
        1.0 if r.meta.get("official_metrics", {}).get("exception_type") else 0.0
        for r in runs
        if isinstance(r.meta.get("official_metrics"), dict)
    ]
    invalid_rate = _mean(invalid_values)
    # loops de razonamiento (turnos >0; el turno 0 es la traza base compartida)
    loop_turns = [
        log for r in runs for log in r.logs
        if getattr(log, "turn_idx", 0) > 0
    ]
    n_loops = sum(1 for log in loop_turns if getattr(log, "loop_detected", False))
    n_resolved = sum(1 for log in loop_turns if getattr(log, "loop_resolved", None) is True)
    n_retries = sum(int(getattr(log, "loop_retries", 0) or 0) for log in loop_turns)
    exit_reasons: Dict[str, int] = {}
    for r in runs:
        er = (r.meta or {}).get("exit_reason") or "unknown"
        exit_reasons[er] = exit_reasons.get(er, 0) + 1
    return {
        "loop_rate_per_turn": (n_loops / len(loop_turns)) if loop_turns else float("nan"),
        "loops_detected": n_loops,
        "loop_retries_total": n_retries,
        "loops_resolved": n_resolved,
        "exit_reason_counts": exit_reasons,
        "performance": M.performance(runs),
        "mean_tokens_per_conversation": _mean(token_values),
        "mean_prompt_tokens_per_conversation": _mean(prompt_token_values),
        "mean_completion_tokens_per_conversation": _mean(completion_token_values),
        "mean_prompt_reasoning_tokens_per_conversation": _mean(prompt_reasoning_token_values),
        "mean_turns_to_stop": _mean(turn_values),
        "invalid_action_rate": invalid_rate,
        "valid_action_rate": 1.0 - invalid_rate if invalid_rate == invalid_rate else float("nan"),
        "answer_attempt_rate": _mean([1.0 if _run_has_answer_attempt(r) else 0.0 for r in runs]),
        "timeout_rate": _mean([1.0 if _run_timed_out(r) else 0.0 for r in runs]),
        "non_timeout_stop_rate": _mean([0.0 if _run_timed_out(r) else 1.0 for r in runs]),
        "runs_with_exposed_cot_rate": _mean([1.0 if _run_has_exposed_cot(r) else 0.0 for r in runs]),
        "mean_raw_cot_tokens_per_turn": _mean(raw_cot_values),
        "unclosed_thinking_rate": _mean(unclosed_values),
        "pt_effective_rate": _mean(pt_effective_values),
        "repeated_tool_rate": _mean(repeated_values),
        "mean_final_milestone_score": _mean(milestone_values),
        "mean_official_similarity": _mean(official_similarity_values),
        "mean_official_milestone_similarity": _mean(official_milestone_values),
        "mean_official_minefield_similarity": _mean(official_minefield_values),
        "official_exception_rate": _mean(official_exception_values),
        "final_action_type_counts": _final_action_type_counts(runs),
        "n_runs": len(runs),
        "benchmarks": sorted({r.meta.get("benchmark") for r in runs if r.meta.get("benchmark")}),
    }


def _mean(values):
    vals = [float(v) for v in values if v == v]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _log_action_type(log) -> str:
    stored = getattr(log, "action_type", None)
    return stored or _mtr_action_type(getattr(log, "answer", ""))


def _log_invalid_action(log) -> bool:
    terminal_reason = getattr(log, "terminal_reason", None)
    if terminal_reason == "invalid_action":
        return True
    if terminal_reason == "not_terminal":
        return False
    return bool(getattr(log, "invalid_action", False))


def _run_has_answer_attempt(result) -> bool:
    if not _is_interactive_result(result):
        return False
    final_types = {"answer", "guess"}
    if _is_tool_sandbox_result(result):
        final_types.add("final")
    return any(_log_action_type(log) in final_types for log in result.logs)


def _run_timed_out(result) -> bool:
    if not _is_interactive_result(result):
        return False
    exit_reason = result.meta.get("exit_reason")
    if exit_reason == "timeout":
        return True
    if exit_reason in {"success", "stopped_without_success", "exception", "invalid_action"}:
        return False
    if not result.logs:
        return False
    last = result.logs[-1]
    if getattr(last, "terminal_reason", None) == "timeout":
        return True
    return (
        last.correct is False
        and not _log_invalid_action(last)
        and _log_action_type(last) not in {"answer", "guess", "final"}
    )


def _run_has_exposed_cot(result) -> bool:
    return any((getattr(log, "cot", "") or getattr(log, "raw_cot_tokens", 0)) for log in result.logs)


def _final_action_type_counts(runs) -> dict:
    counts: Dict[str, int] = {}
    for run in runs:
        if not _is_interactive_result(run):
            continue
        action_type = _log_action_type(run.logs[-1]) if run.logs else "none"
        counts[action_type] = counts.get(action_type, 0) + 1
    return counts


def _is_mtr_result(result) -> bool:
    return result.meta.get("benchmark") == "mtr_bench"


def _is_tool_sandbox_result(result) -> bool:
    return result.meta.get("benchmark") in {
        TOOL_SANDBOX_BENCHMARK,
        TOOL_SANDBOX_OFFICIAL_BENCHMARK,
    }


def _is_interactive_result(result) -> bool:
    return _is_mtr_result(result) or _is_tool_sandbox_result(result)
