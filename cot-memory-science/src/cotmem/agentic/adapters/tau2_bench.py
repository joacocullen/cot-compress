"""Adapter for tau2-bench / tau3-style text tasks.

The real upstream package currently requires Python 3.12+. The adapter is
therefore written so imports happen lazily and the common harness can still
produce explicit blocked rows on unsupported local Python versions.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ...extraction import extract
from ...preserve_thinking import (
    PRESERVE_THINKING,
    assistant_message,
    condition_chat_template_kwargs,
    make_native_context,
)
from ...runner.multiturn import _call_with_seed, _last_usage
from ..schema import AgenticRunRecord, AgenticTurnLog, blocked_record


TAU2_BENCHMARK = "tau2_bench"
DEFAULT_UPSTREAM_PATH = (
    Path(__file__).resolve().parents[4] / "data" / "tau2_bench" / "upstream_local"
)


# tau2's registry.register_agent_factory raises ValueError on a duplicate name
# (see tau2/registry.py). _run_real_tau2_task is called once per
# (task, condition, seed), so a fixed agent name would only succeed for the
# very first call and turn every subsequent call into a blocked_record. Give
# each registration a fresh, process-unique name instead.
_AGENT_NAME_COUNTER = 0


@dataclass
class QwenTau2State:
    messages: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)


def run_tau2_agentic(
    *,
    cfg: dict,
    out_dir: str,
    model_call,
    token_counter,
    dry_run: bool,
    seeds: Sequence[int],
    conditions: Sequence[str],
    limit: int | None = None,
) -> list[AgenticRunRecord]:
    data_cfg = _family_data(cfg, TAU2_BENCHMARK)
    model_id, backend = _model_id_backend(cfg)
    domain = str(data_cfg.get("domain", "mock"))
    split = data_cfg.get("split", "base")
    task_ids = data_cfg.get("task_ids")
    n_tasks = int(data_cfg.get("n_tasks", 2))
    if limit is not None:
        n_tasks = min(n_tasks, int(limit))

    if dry_run or backend == "fake":
        return _fake_tau2_records(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            domain=domain,
            n_tasks=n_tasks,
        )

    if sys.version_info < (3, 12):
        return _blocked_tau2(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            domain=domain,
            task_ids=_planned_task_ids(domain, task_ids, n_tasks),
            error_type="python_version_unsupported",
            error_message=(
                "tau2-bench declares Python >=3.12,<3.14. "
                f"Current interpreter is {sys.version.split()[0]}."
            ),
        )

    try:
        mods = ensure_tau2(data_cfg.get("path") or data_cfg.get("upstream_path"))
        tasks = mods["get_tasks"](domain, task_ids=task_ids, task_split_name=split)
    except TypeError:
        try:
            tasks = mods["get_tasks"](domain, task_ids=task_ids)
        except Exception as exc:
            return _blocked_tau2(
                seeds=seeds,
                conditions=conditions,
                model_id=model_id,
                backend=backend,
                domain=domain,
                task_ids=_planned_task_ids(domain, task_ids, n_tasks),
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
    except Exception as exc:
        return _blocked_tau2(
            seeds=seeds,
            conditions=conditions,
            model_id=model_id,
            backend=backend,
            domain=domain,
            task_ids=_planned_task_ids(domain, task_ids, n_tasks),
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    tasks = list(tasks)[:n_tasks]
    records: list[AgenticRunRecord] = []
    for seed in seeds:
        for task in tasks:
            for condition in conditions:
                try:
                    records.append(
                        _run_real_tau2_task(
                            mods=mods,
                            cfg=cfg,
                            task=task,
                            domain=domain,
                            condition=condition,
                            seed=int(seed),
                            out_dir=out_dir,
                            model_call=model_call,
                            token_counter=token_counter,
                            model_id=model_id,
                            backend=backend,
                        )
                    )
                except Exception as exc:
                    records.append(
                        blocked_record(
                            benchmark=TAU2_BENCHMARK,
                            task_id=f"tau2/{domain}/{getattr(task, 'id', getattr(task, 'task_id', 'unknown'))}",
                            condition=condition,
                            seed=int(seed),
                            model_id=model_id,
                            backend=backend,
                            domain=domain,
                            error_type=type(exc).__name__,
                            error_message=traceback.format_exc(limit=8),
                        )
                    )
    return records


def ensure_tau2(path: Optional[str | Path] = None) -> dict[str, Any]:
    root = Path(path or DEFAULT_UPSTREAM_PATH).expanduser().resolve()
    src = root / "src"
    if not (src / "tau2").is_dir():
        raise FileNotFoundError(
            f"No encontre tau2-bench en {root}. Ejecuta scripts/setup_tau2_bench.py."
        )
    src_s = str(src)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)
    from tau2.agent.base_agent import HalfDuplexAgent  # type: ignore
    from tau2.data_model.message import AssistantMessage, SystemMessage, ToolCall  # type: ignore
    from tau2.data_model.simulation import TextRunConfig  # type: ignore
    from tau2.registry import registry  # type: ignore
    from tau2.runner import get_tasks, run_single_task  # type: ignore

    return {
        "HalfDuplexAgent": HalfDuplexAgent,
        "AssistantMessage": AssistantMessage,
        "SystemMessage": SystemMessage,
        "ToolCall": ToolCall,
        "TextRunConfig": TextRunConfig,
        "registry": registry,
        "get_tasks": get_tasks,
        "run_single_task": run_single_task,
    }


def make_qwen_tau2_agent_class(mods: dict[str, Any], harness_config: dict[str, Any]):
    base = mods["HalfDuplexAgent"]
    assistant_cls = mods["AssistantMessage"]
    tool_call_cls = mods["ToolCall"]

    class QwenTau2Agent(base):
        def __init__(self, tools, domain_policy, **kwargs):
            super().__init__(tools=tools, domain_policy=domain_policy)
            self.model_call = harness_config["model_call"]
            self.token_counter = harness_config["token_counter"]
            self.system_prompt = harness_config["system_prompt"]
            self.condition = harness_config["condition"]
            self.seed = int(harness_config["seed"])
            self.chat_template_kwargs = harness_config["chat_template_kwargs"]

        def get_init_state(self, message_history=None):
            state = QwenTau2State(messages=[], records=[])
            if message_history:
                for msg in message_history:
                    state.messages.append(_tau_message_to_chat(msg))
            return state

        def generate_next_message(self, message, state):
            state.messages.append(_tau_message_to_chat(message))
            chat_messages = self._chat_messages(state)
            kwargs = condition_chat_template_kwargs(self.chat_template_kwargs, self.condition)
            context = make_native_context(chat_messages, chat_template_kwargs=kwargs)
            started = time.time()
            raw = _call_with_seed(self.model_call, context, seed=self.seed + len(state.records))
            usage = _last_usage(self.model_call)
            ext = extract(raw)
            parsed = parse_tau2_generation(ext.answer or raw, tool_names={t.name for t in self.tools})
            if parsed["kind"] == "tool":
                msg = assistant_cls(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        tool_call_cls(
                            name=parsed["tool_name"],
                            arguments=parsed["arguments"],
                            requestor="assistant",
                        )
                    ],
                    usage=usage,
                    raw_data={"raw": raw},
                    generation_time_seconds=time.time() - started,
                )
                content = f"TOOL: {parsed['tool_name']}({json.dumps(parsed['arguments'], sort_keys=True)})"
            else:
                content = parsed["content"] or ext.answer or raw
                msg = assistant_cls.text(
                    content=content,
                    usage=usage,
                    raw_data={"raw": raw},
                    generation_time_seconds=time.time() - started,
                )
            state.records.append(
                {
                    "raw": raw,
                    "cot": ext.cot,
                    "answer": content,
                    "prompt": str(context),
                    "usage": usage,
                    "kind": parsed["kind"],
                    "tool_name": parsed.get("tool_name"),
                    "had_explicit_cot": ext.had_explicit_cot,
                }
            )
            state.messages.append(assistant_message(content, ext.cot if self.condition == PRESERVE_THINKING else ""))
            return msg, state

        def _chat_messages(self, state):
            system = (
                f"{self.system_prompt}\n\n"
                f"Domain policy:\n{self.domain_policy}\n\n"
                f"Available tools:\n{_render_tools(self.tools)}\n\n"
                "Reply with either TOOL: tool_name({json}) or FINAL: text."
            )
            return [{"role": "system", "content": system}] + state.messages

    return QwenTau2Agent


def parse_tau2_generation(raw: str, *, tool_names: set[str]) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.upper().startswith("FINAL:"):
        return {"kind": "message", "content": text.split(":", 1)[1].strip()}
    if text.upper().startswith("TOOL:"):
        body = text.split(":", 1)[1].strip()
        name, args = _parse_tool_call(body)
        if name in tool_names:
            return {"kind": "tool", "tool_name": name, "arguments": args, "content": ""}
        return {"kind": "invalid_tool", "tool_name": name, "arguments": args, "content": text}
    return {"kind": "message", "content": text}


def _run_real_tau2_task(
    *,
    mods: dict[str, Any],
    cfg: dict,
    task,
    domain: str,
    condition: str,
    seed: int,
    out_dir: str,
    model_call,
    token_counter,
    model_id: str,
    backend: str,
) -> AgenticRunRecord:
    global _AGENT_NAME_COUNTER
    _AGENT_NAME_COUNTER += 1
    agent_name = f"qwen_pt_agent_{_AGENT_NAME_COUNTER}"
    system_prompt = _get(cfg, "model", "system_prompt", default="You are a helpful customer service agent.")
    chat_template_kwargs = _get(cfg, "model", "chat_template_kwargs", default={}) or {}
    agent_cls = make_qwen_tau2_agent_class(
        mods,
        {
            "model_call": model_call,
            "token_counter": token_counter,
            "system_prompt": system_prompt,
            "condition": condition,
            "seed": seed,
            "chat_template_kwargs": chat_template_kwargs,
        },
    )

    def factory(tools, domain_policy, **kwargs):
        del kwargs
        return agent_cls(tools=tools, domain_policy=domain_policy)

    mods["registry"].register_agent_factory(factory, agent_name)
    config = mods["TextRunConfig"](
        domain=domain,
        agent=agent_name,
        user=str(_get(cfg, "data", TAU2_BENCHMARK, "user", default="user_simulator")),
        llm_agent="qwen-local",
        llm_user=str(_get(cfg, "data", TAU2_BENCHMARK, "llm_user", default="mock")),
        llm_args_user=dict(_get(cfg, "data", TAU2_BENCHMARK, "llm_args_user", default={}) or {}),
        max_steps=int(_get(cfg, "max_turns", default=30)),
        seed=seed,
    )
    result = mods["run_single_task"](config, task, seed=seed, save_dir=Path(out_dir) / "tau2_bench")
    return tau2_result_to_agentic(
        result,
        condition=condition,
        seed=seed,
        model_id=model_id,
        backend=backend,
        domain=domain,
        user_sim_model=_user_sim_model(cfg, model_id),
    )


def _user_sim_model(cfg: dict, model_id: str) -> str:
    """Modelo real detras del user-sim, para dejar registro en el record.

    Cuando la corrida usa el shim in-process (``model.user_sim_server.port``
    configurado), el user-simulator de tau2 le pega via litellm al MISMO
    modelo MLX que el agente (ver serving/user_sim_server.py) -- no hay un
    segundo modelo cargado. Devuelve el path/id del modelo del agente en ese
    caso, o "" si no hay shim configurado (p.ej. llm_user=mock).
    """
    port = _get(cfg, "model", "user_sim_server", "port", default=None)
    return model_id if port else ""


def tau2_result_to_agentic(
    result,
    *,
    condition: str,
    seed: int,
    model_id: str,
    backend: str,
    domain: str,
    user_sim_model: str = "",
) -> AgenticRunRecord:
    reward_info = getattr(result, "reward_info", None)
    reward = getattr(reward_info, "reward", None)
    score = float(reward if reward is not None else 0.0)
    messages = list(getattr(result, "messages", []) or [])
    logs: list[AgenticTurnLog] = []
    prompt = completion = reasoning = 0
    invalid = 0
    for idx, msg in enumerate(messages):
        if getattr(msg, "role", None) != "assistant":
            continue
        usage = getattr(msg, "usage", None) or {}
        prompt += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion += int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        reasoning += int(usage.get("prompt_reasoning_tokens", 0) or 0)
        action_type = "tool" if getattr(msg, "tool_calls", None) else "message"
        logs.append(
            AgenticTurnLog(
                turn_idx=len(logs),
                action_type=action_type,
                prompt_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
                completion_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
                prompt_reasoning_tokens=int(usage.get("prompt_reasoning_tokens", 0) or 0),
                prompt_reasoning_expected_messages=int(usage.get("prompt_reasoning_expected_messages", 0) or 0),
                prompt_contains_preserved_reasoning=bool(usage.get("prompt_contains_preserved_reasoning", False)),
                invalid_action=False,
                content=str(getattr(msg, "content", "") or ""),
            )
        )
    task_id = str(getattr(result, "task_id", getattr(result, "id", "unknown")))
    return AgenticRunRecord(
        benchmark=TAU2_BENCHMARK,
        task_id=f"tau2/{domain}/{task_id}",
        condition=condition,
        seed=seed,
        model_id=model_id,
        backend=backend,
        success=score >= 1.0,
        score=score,
        official_score=score,
        steps=len(logs),
        turn_count=len(logs),
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_reasoning_tokens=reasoning,
        pt_effective_rate=None,
        invalid_action_count=invalid,
        trace_hash=hashlib.sha256(json.dumps([str(m) for m in messages]).encode()).hexdigest(),
        first_turn_trace_hash=None,
        domain=domain,
        user_sim_model=user_sim_model,
        logs=logs,
        artifacts={},
        meta={"reward_info": str(reward_info) if reward_info else None},
    )


def _fake_tau2_records(
    *,
    seeds: Sequence[int],
    conditions: Sequence[str],
    model_id: str,
    backend: str,
    domain: str,
    n_tasks: int,
) -> list[AgenticRunRecord]:
    records: list[AgenticRunRecord] = []
    for seed in seeds:
        for idx in range(n_tasks):
            trace = hashlib.sha256(f"tau2|{domain}|{idx}|{seed}|first".encode()).hexdigest()
            for condition in conditions:
                pt = condition == PRESERVE_THINKING
                logs = [
                    AgenticTurnLog(
                        turn_idx=0,
                        action_type="tool",
                        prompt_tokens=120,
                        completion_tokens=32,
                        raw_cot_tokens=18,
                        content='TOOL: lookup_order({"id": "fixture"})',
                    ),
                    AgenticTurnLog(
                        turn_idx=1,
                        action_type="message",
                        prompt_tokens=170 + (24 if pt else 0),
                        completion_tokens=28,
                        prompt_reasoning_tokens=24 if pt else 0,
                        prompt_reasoning_expected_messages=1 if pt else 0,
                        prompt_contains_preserved_reasoning=pt,
                        raw_cot_tokens=14,
                        terminal_reason="success",
                        content="FINAL: done",
                    ),
                ]
                records.append(
                    AgenticRunRecord(
                        benchmark=TAU2_BENCHMARK,
                        task_id=f"tau2/{domain}/dry_run_{idx}",
                        condition=condition,
                        seed=int(seed),
                        model_id=model_id,
                        backend=backend,
                        success=True,
                        score=1.0,
                        official_score=1.0,
                        steps=2,
                        turn_count=2,
                        prompt_tokens=sum(log.prompt_tokens for log in logs),
                        completion_tokens=sum(log.completion_tokens for log in logs),
                        prompt_reasoning_tokens=sum(log.prompt_reasoning_tokens for log in logs),
                        pt_effective_rate=1.0 if pt else None,
                        trace_hash=trace,
                        first_turn_trace_hash=trace,
                        domain=domain,
                        logs=logs,
                        meta={"dry_run": True},
                    )
                )
    return records


def _blocked_tau2(
    *,
    seeds: Sequence[int],
    conditions: Sequence[str],
    model_id: str,
    backend: str,
    domain: str,
    task_ids: Sequence[str],
    error_type: str,
    error_message: str,
) -> list[AgenticRunRecord]:
    return [
        blocked_record(
            benchmark=TAU2_BENCHMARK,
            task_id=task_id,
            condition=condition,
            seed=int(seed),
            model_id=model_id,
            backend=backend,
            domain=domain,
            error_type=error_type,
            error_message=error_message,
        )
        for seed in seeds
        for task_id in task_ids
        for condition in conditions
    ]


def _tau_message_to_chat(msg) -> dict[str, Any]:
    role = getattr(msg, "role", "user")
    content = getattr(msg, "content", None)
    if getattr(msg, "tool_calls", None):
        content = "\n".join(str(tc) for tc in msg.tool_calls)
    return {"role": role if role in {"user", "assistant", "system"} else "user", "content": content or str(msg)}


def _render_tools(tools) -> str:
    lines = []
    for tool in tools:
        try:
            schema = tool.openai_schema["function"]
            lines.append(
                f"- {schema['name']}: {schema.get('description', '')}\n"
                f"  parameters: {json.dumps(schema.get('parameters', {}), sort_keys=True)}"
            )
        except Exception:
            lines.append(f"- {getattr(tool, 'name', str(tool))}")
    return "\n".join(lines)


def _parse_tool_call(body: str) -> tuple[str, dict[str, Any]]:
    name = body
    args: dict[str, Any] = {}
    if "(" in body and body.endswith(")"):
        name, raw_args = body.split("(", 1)
        raw_args = raw_args[:-1].strip()
        if raw_args:
            args = json.loads(raw_args)
    return name.strip(), args


def _planned_task_ids(domain: str, task_ids, n_tasks: int) -> list[str]:
    if task_ids:
        return [f"tau2/{domain}/{tid}" for tid in task_ids[:n_tasks]]
    return [f"tau2/{domain}/task_{i}" for i in range(max(1, n_tasks))]


def _family_data(cfg: dict, family: str) -> dict:
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    if isinstance(data, dict) and isinstance(data.get(family), dict):
        return data[family]
    return data if isinstance(data, dict) else {}


def _get(cfg: dict, *keys, default=None):
    cur: Any = cfg
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _model_id_backend(cfg: dict) -> tuple[str, str]:
    model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    return str(model.get("path") or model.get("name") or "unknown"), str(model.get("backend") or "unknown")
