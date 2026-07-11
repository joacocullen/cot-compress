"""Adapter for Apple's official ToolSandbox scenarios.

The upstream checkout lives under ``data/tool_sandbox/upstream_local`` and is
ignored by git. This module imports it dynamically so the rest of the PT runner
can stay lightweight when the official benchmark is not installed.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import random
import re
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..extraction import extract
from ..agentic.memory_policy import apply_memory_policy, chat_template_kwargs_for_policy
from ..runner.multiturn import _call_with_seed, _last_usage
from ..serving.prompt_diagnostics import preserved_reasoning_diagnostics, reasoning_snippets


TOOL_SANDBOX_OFFICIAL_BENCHMARK = "tool_sandbox_official"
TOOL_SANDBOX_OFFICIAL_LEVEL = "official_tool_use"
OFFICIAL_PROMPT_MARKER = "TOOL_SANDBOX_OFFICIAL_ACTION_FORMAT"
OFFICIAL_SUCCESS_THRESHOLD = 0.999

DEFAULT_UPSTREAM_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "tool_sandbox" / "upstream_local"
)

# Copied from apple/ToolSandbox tool_sandbox/cli/utils.py at the manifest commit.
OFFICIAL_TEST_SCENARIO_NAMES = [
    "send_message_with_contact_content_cellular_off_multiple_user_turn",
    "send_message_with_contact_content_cellular_off_multiple_user_turn_10_distraction_tools",
    "send_message_with_contact_content_cellular_off_3_distraction_tools_arg_description_scrambled",
]

RAPID_API_TOOLS = {
    "convert_currency",
    "search_lat_lon",
    "search_location_around_lat_lon",
    "search_stock",
    "search_weather_around_lat_lon",
}


@dataclass
class OfficialModules:
    RoleType: Any
    DatabaseNamespace: Any
    ScenarioCategories: Any
    ToolBackend: Any
    Message: Any
    ExecutionEnvironment: Any
    get_current_context: Callable[[], Any]
    set_current_context: Callable[[Any], None]
    named_scenarios: Callable[..., dict[str, Any]]


@dataclass
class OfficialToolSandboxTask:
    task_id: str
    name: str
    scenario: Any
    categories: list[str]
    upstream_path: str
    benchmark: str = TOOL_SANDBOX_OFFICIAL_BENCHMARK
    meta: dict = field(default_factory=dict)


@dataclass
class ParsedOfficialAction:
    kind: str
    raw: str
    content: str = ""
    tool_name: Optional[str] = None
    args: Optional[dict[str, Any]] = None
    raw_arguments: str = ""
    invalid_reason: Optional[str] = None


@dataclass
class OfficialAgentRecord:
    turn_idx: int
    raw: str
    cot: str
    answer: str
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    had_explicit_cot: bool
    unclosed_thinking: bool
    action_type: str
    invalid_action: bool
    prompt_reasoning_leak_messages: int = 0
    tool_name: Optional[str] = None
    invalid_reason: Optional[str] = None
    prompt_reasoning_tokens: int = 0
    prompt_reasoning_messages: int = 0
    prompt_reasoning_expected_messages: int = 0
    prompt_contains_preserved_reasoning: bool = False
    prompt_template_fallback_applied: bool = False


@dataclass
class OfficialFirstTurnTrace:
    raw: str
    context: str
    cot: str
    answer: str
    trace_hash: str
    prompt_tokens: int
    completion_tokens: int
    had_explicit_cot: bool = False
    unclosed_thinking: bool = False
    valid: bool = True
    invalid_reasons: list[str] = field(default_factory=list)


@dataclass
class OfficialRunOutcome:
    task: OfficialToolSandboxTask
    condition: str
    seed: int
    records: list[OfficialAgentRecord]
    metrics: dict[str, Any]
    output_directory: str
    conversation_path: Optional[str]
    pretty_print_path: Optional[str]
    exception_type: Optional[str] = None
    traceback: Optional[str] = None


_MODULES: Optional[OfficialModules] = None


def ensure_official_toolsandbox(path: Optional[str | Path] = None) -> OfficialModules:
    """Import official ToolSandbox from the local ignored checkout."""

    global _MODULES
    root = Path(path or DEFAULT_UPSTREAM_PATH).expanduser().resolve()
    if not (root / "tool_sandbox").is_dir():
        raise FileNotFoundError(
            f"No encontre ToolSandbox oficial en {root}. Ejecuta "
            "`python scripts/setup_tool_sandbox_official.py` primero."
        )
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)

    try:
        from tool_sandbox.common.execution_context import (  # type: ignore
            DatabaseNamespace,
            RoleType,
            ScenarioCategories,
            get_current_context,
            set_current_context,
        )
        from tool_sandbox.common.message_conversion import Message  # type: ignore
        from tool_sandbox.common.tool_discovery import ToolBackend  # type: ignore
        from tool_sandbox.roles.execution_environment import (  # type: ignore
            ExecutionEnvironment,
        )
        from tool_sandbox.scenarios import named_scenarios  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "No pude importar el ToolSandbox oficial. Revisa que las dependencias "
            "minimas esten instaladas; el setup esperado usa el checkout local en "
            f"{root}."
        ) from exc

    _MODULES = OfficialModules(
        RoleType=RoleType,
        DatabaseNamespace=DatabaseNamespace,
        ScenarioCategories=ScenarioCategories,
        ToolBackend=ToolBackend,
        Message=Message,
        ExecutionEnvironment=ExecutionEnvironment,
        get_current_context=get_current_context,
        set_current_context=set_current_context,
        named_scenarios=named_scenarios,
    )
    return _MODULES


def load_tool_sandbox_official(
    *,
    n: Optional[int] = 10,
    path: Optional[str | Path] = None,
    scenario_names: Optional[Sequence[str] | str] = None,
    test_mode: bool = False,
    categories: Optional[Sequence[str] | str] = None,
    exclude_external_api: bool = True,
    preferred_tool_backend: str = "DEFAULT",
    sample_seed: Optional[int] = None,
) -> list[OfficialToolSandboxTask]:
    """Load official ToolSandbox scenarios with optional category/name filtering."""

    mods = ensure_official_toolsandbox(path)
    backend = getattr(mods.ToolBackend, preferred_tool_backend)
    scenarios = mods.named_scenarios(preferred_tool_backend=backend)

    names = _normalize_list(scenario_names)
    if test_mode and not names:
        names = list(OFFICIAL_TEST_SCENARIO_NAMES)

    if names:
        missing = [name for name in names if name not in scenarios]
        if missing:
            raise KeyError(f"Escenarios ToolSandbox inexistentes: {missing}")
        items = [(name, scenarios[name]) for name in names]
    else:
        items = sorted(scenarios.items(), key=lambda item: item[0])

    wanted_categories = _normalize_category_names(categories)
    if wanted_categories:
        items = [
            (name, scenario)
            for name, scenario in items
            if wanted_categories.intersection(_scenario_category_names(scenario))
        ]

    if exclude_external_api and not os.environ.get("RAPID_API_KEY"):
        items = [
            (name, scenario)
            for name, scenario in items
            if not scenario_requires_external_api(scenario)
        ]

    if n is not None:
        n_int = int(n)
        if sample_seed is not None and not names:
            rng = random.Random(int(sample_seed))
            items = rng.sample(items, k=min(n_int, len(items)))
            items = sorted(items, key=lambda item: item[0])
        else:
            items = items[:n_int]
    if not items:
        raise ValueError("El filtro de ToolSandbox oficial no dejo escenarios para correr.")

    root = str(Path(path or DEFAULT_UPSTREAM_PATH).expanduser())
    return [
        OfficialToolSandboxTask(
            task_id=f"tool-sandbox-official/{name}",
            name=name,
            scenario=scenario,
            categories=sorted(_scenario_category_names(scenario)),
            upstream_path=root,
            meta={
                "task_family": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
                "benchmark": TOOL_SANDBOX_OFFICIAL_BENCHMARK,
                "scenario_name": name,
                "categories": sorted(_scenario_category_names(scenario)),
                "sampling_seed": sample_seed,
            },
        )
        for name, scenario in items
    ]


def scenario_requires_external_api(scenario: Any) -> bool:
    tools = set(scenario.starting_context.tool_allow_list or [])
    return bool(tools.intersection(RAPID_API_TOOLS))


def freeze_official_first_turn(
    task: OfficialToolSandboxTask,
    config: Any,
) -> OfficialFirstTurnTrace:
    """Run only the first official agent response under visible-history settings."""

    mods = ensure_official_toolsandbox(task.upstream_path)
    agent = QwenToolSandboxAgent(config=config, upstream_path=task.upstream_path)
    roles = {
        mods.RoleType.USER: DeterministicToolSandboxUser(upstream_path=task.upstream_path),
        mods.RoleType.EXECUTION_ENVIRONMENT: mods.ExecutionEnvironment(),
        mods.RoleType.AGENT: agent,
    }
    try:
        _prepare_official_context(task.scenario, roles, task.name, mods)
        sandbox_db = mods.get_current_context().get_database(
            mods.DatabaseNamespace.SANDBOX, drop_sandbox_message_index=False
        )
        for _ in range(8):
            recipient = sandbox_db["recipient"][-1]
            roles[recipient].respond()
            sandbox_db = mods.get_current_context().get_database(
                mods.DatabaseNamespace.SANDBOX, drop_sandbox_message_index=False
            )
            if recipient == mods.RoleType.AGENT and agent.records:
                record = agent.records[0]
                return OfficialFirstTurnTrace(
                    raw=record.raw,
                    context=record.prompt,
                    cot=record.cot,
                    answer=record.answer,
                    trace_hash=hashlib.sha256(record.raw.encode("utf-8")).hexdigest(),
                    prompt_tokens=record.prompt_tokens,
                    completion_tokens=record.completion_tokens,
                    had_explicit_cot=record.had_explicit_cot,
                    unclosed_thinking=record.unclosed_thinking,
                    valid=not record.invalid_action,
                    invalid_reasons=[record.invalid_reason] if record.invalid_reason else [],
                )
    except Exception as exc:
        raw = ""
        return OfficialFirstTurnTrace(
            raw=raw,
            context="",
            cot="",
            answer="",
            trace_hash=hashlib.sha256(f"{task.task_id}|freeze_error".encode()).hexdigest(),
            prompt_tokens=0,
            completion_tokens=0,
            valid=False,
            invalid_reasons=[f"{type(exc).__name__}: {exc}"],
        )
    finally:
        for role in roles.values():
            teardown = getattr(role, "teardown", None)
            if callable(teardown):
                teardown()
    raise RuntimeError(f"No pude capturar el primer turno oficial para {task.task_id}")


def run_official_scenario(
    task: OfficialToolSandboxTask,
    config: Any,
    *,
    base_trace: OfficialFirstTurnTrace,
    output_directory: str | Path,
    max_messages: Optional[int] = None,
) -> OfficialRunOutcome:
    """Run and evaluate one official scenario with the Qwen adapter."""

    mods = ensure_official_toolsandbox(task.upstream_path)
    scenario = copy.deepcopy(task.scenario)
    if max_messages is not None:
        scenario.max_messages = int(max_messages)

    condition = getattr(config, "condition", "visible_history")
    seed = int(getattr(config, "seed", 0))
    output_root = Path(output_directory) / "tool_sandbox_official" / condition / f"seed_{seed}"
    output_root.mkdir(parents=True, exist_ok=True)

    agent = QwenToolSandboxAgent(
        config=config,
        upstream_path=task.upstream_path,
        first_raw_override=base_trace.raw if base_trace.raw else None,
        first_usage={
            "prompt_tokens": base_trace.prompt_tokens,
            "completion_tokens": base_trace.completion_tokens,
        },
    )
    roles = {
        mods.RoleType.USER: DeterministicToolSandboxUser(upstream_path=task.upstream_path),
        mods.RoleType.EXECUTION_ENVIRONMENT: mods.ExecutionEnvironment(),
        mods.RoleType.AGENT: agent,
    }
    metrics: dict[str, Any]
    exc_type = None
    tb = None
    try:
        result = scenario.play_and_evaluate(
            roles=roles,
            output_directory=output_root,
            scenario_name=task.name,
        )
        evaluation = result.evaluation_result
        metrics = {
            "name": task.name,
            "categories": task.categories,
            "similarity": float(evaluation.similarity),
            "milestone_similarity": float(evaluation.milestone_similarity),
            "minefield_similarity": float(evaluation.minefield_similarity),
            "turn_count": int(evaluation.turn_count),
            "milestone_mapping": _jsonable(evaluation.milestone_mapping),
            "minefield_mapping": _jsonable(evaluation.minefield_mapping),
            "exception_type": None,
            "traceback": None,
        }
    except Exception as exc:
        exc_type = type(exc).__name__
        tb = traceback.format_exc()
        metrics = {
            "name": task.name,
            "categories": task.categories,
            "similarity": 0.0,
            "milestone_similarity": 0.0,
            "minefield_similarity": 0.0,
            "turn_count": int(getattr(scenario, "max_messages", 0)),
            "milestone_mapping": {},
            "minefield_mapping": {},
            "exception_type": exc_type,
            "traceback": tb,
        }
        failure_dir = output_root / "trajectories" / task.name
        failure_dir.mkdir(parents=True, exist_ok=True)
        (failure_dir / "traceback.txt").write_text(tb, encoding="utf-8")
    finally:
        for role in roles.values():
            teardown = getattr(role, "teardown", None)
            if callable(teardown):
                teardown()

    scenario_dir = output_root / "trajectories" / task.name
    conversation = scenario_dir / "conversation.json"
    pretty = scenario_dir / "pretty_print.txt"
    return OfficialRunOutcome(
        task=task,
        condition=condition,
        seed=seed,
        records=list(agent.records),
        metrics=metrics,
        output_directory=str(scenario_dir),
        conversation_path=str(conversation) if conversation.exists() else None,
        pretty_print_path=str(pretty) if pretty.exists() else None,
        exception_type=exc_type,
        traceback=tb,
    )


class OfficialChatContext(str):
    """Prompt string carrying native chat messages for MLXModelClient."""

    def __new__(cls, messages: list[dict[str, Any]], chat_template_kwargs: dict):
        text = _render_messages(messages, chat_template_kwargs)
        obj = str.__new__(cls, text)
        obj.messages = messages
        obj.chat_template_kwargs = chat_template_kwargs
        return obj


class QwenToolSandboxAgent:
    """ToolSandbox role that calls the project model callable as the agent."""

    model_name = "qwen_tool_sandbox_agent"

    def __init__(
        self,
        *,
        config: Any,
        upstream_path: Optional[str | Path] = None,
        first_raw_override: Optional[str] = None,
        first_usage: Optional[dict[str, int]] = None,
    ):
        self.mods = ensure_official_toolsandbox(upstream_path)
        self.role_type = self.mods.RoleType.AGENT
        self.config = config
        self.upstream_path = str(upstream_path or DEFAULT_UPSTREAM_PATH)
        self.first_raw_override = first_raw_override
        self.first_usage = dict(first_usage or {})
        self.records: list[OfficialAgentRecord] = []

    def respond(self, ending_index: Optional[int] = None) -> None:
        messages = _get_messages(self.mods, ending_index=ending_index)
        _validate_recipient(messages, self.role_type)
        visible = _filter_messages(messages, self.role_type)
        if visible and visible[-1].sender == self.mods.RoleType.SYSTEM:
            return

        available_tools = _available_tools(self.mods, self.role_type, scrambling_allowed=True)
        condition = getattr(self.config, "condition", "visible_history")
        pre_policy_messages = self._to_chat_messages(visible, available_tools)
        kwargs = chat_template_kwargs_for_policy(
            getattr(self.config, "chat_template_kwargs", {}),
            condition,
        )
        chat_messages = apply_memory_policy(
            pre_policy_messages,
            memory_policy=condition,
            inject_into_content=bool(getattr(self.config, "pt_inject_into_content", False)),
        )
        context = OfficialChatContext(chat_messages, kwargs)
        prompt_text = str(context)
        if self.first_raw_override is not None and not self.records:
            raw = self.first_raw_override
            usage = dict(self.first_usage)
        else:
            raw = _call_with_seed(
                getattr(self.config, "model_call"),
                context,
                seed=int(getattr(self.config, "seed", 0)) + len(self.records),
            )
            usage = _last_usage(getattr(self.config, "model_call"))
            prompt_text = _last_prompt_text(getattr(self.config, "model_call")) or prompt_text

        prompt_diagnostics = _prompt_diagnostics(
            prompt_text,
            pre_policy_messages,
            kwargs,
            getattr(self.config, "token_counter", _wordcount),
            usage,
        )
        reasoning_leak_messages = 0
        if not kwargs.get("preserve_thinking"):
            leaked = reasoning_snippets(pre_policy_messages, preserve=True)
            reasoning_leak_messages = sum(
                1 for snippet in leaked if snippet in (prompt_text or "")
            )

        cot, answer, had_explicit, unclosed = split_official_generation(
            raw,
            thinking_enabled=bool(kwargs.get("enable_thinking", True)),
        )
        parsed = parse_official_agent_action(answer or raw, set(available_tools))
        response = self._message_from_action(parsed, available_tools)

        record = OfficialAgentRecord(
            turn_idx=len(self.records),
            raw=raw,
            cot=cot,
            answer=_action_answer_for_record(parsed),
            prompt=prompt_text,
            prompt_tokens=int(
                usage.get(
                    "prompt_tokens",
                    getattr(self.config, "token_counter", _wordcount)(prompt_text),
                )
            ),
            completion_tokens=int(
                usage.get(
                    "completion_tokens",
                    getattr(self.config, "token_counter", _wordcount)(raw),
                )
            ),
            prompt_reasoning_leak_messages=reasoning_leak_messages,
            prompt_reasoning_tokens=int(prompt_diagnostics["prompt_reasoning_tokens"]),
            prompt_reasoning_messages=int(prompt_diagnostics["prompt_reasoning_messages"]),
            prompt_reasoning_expected_messages=int(prompt_diagnostics["prompt_reasoning_expected_messages"]),
            prompt_contains_preserved_reasoning=bool(prompt_diagnostics["prompt_contains_preserved_reasoning"]),
            prompt_template_fallback_applied=bool(prompt_diagnostics.get("prompt_template_fallback_applied", False)),
            had_explicit_cot=had_explicit,
            unclosed_thinking=unclosed,
            action_type=parsed.kind,
            invalid_action=parsed.kind == "invalid_tool",
            tool_name=parsed.tool_name,
            invalid_reason=parsed.invalid_reason,
        )
        self.records.append(record)
        _add_messages(self.mods, [response])

    def teardown(self) -> None:
        return None

    def _to_chat_messages(self, messages: list[Any], available_tools: dict[str, Callable[..., Any]]) -> list[dict[str, Any]]:
        system_chunks = [str(getattr(self.config, "system_prompt", "") or "").strip()]
        system_chunks.append(_official_action_system_prompt(available_tools))
        out: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(x for x in system_chunks if x)}]

        agent_history_idx = 0
        for msg in messages:
            if msg.sender == self.mods.RoleType.SYSTEM and msg.recipient == self.mods.RoleType.AGENT:
                out.append({"role": "system", "content": msg.content})
            elif msg.sender == self.mods.RoleType.USER and msg.recipient == self.mods.RoleType.AGENT:
                out.append({"role": "user", "content": msg.content})
            elif msg.sender == self.mods.RoleType.EXECUTION_ENVIRONMENT and msg.recipient == self.mods.RoleType.AGENT:
                name = msg.openai_function_name or "tool"
                out.append({"role": "user", "content": f"Tool result from {name}: {msg.content}"})
            elif msg.sender == self.mods.RoleType.AGENT:
                content = msg.content
                reasoning = ""
                if agent_history_idx < len(self.records):
                    previous = self.records[agent_history_idx]
                    content = previous.answer or content
                    reasoning = previous.cot
                assistant = {"role": "assistant", "content": content or ""}
                if reasoning:
                    assistant["reasoning_content"] = reasoning
                out.append(assistant)
                agent_history_idx += 1
        return out

    def _message_from_action(self, parsed: ParsedOfficialAction, available_tools: dict[str, Callable[..., Any]]) -> Any:
        if parsed.kind == "tool" and parsed.tool_name in available_tools:
            mapping = self.mods.get_current_context().get_agent_to_execution_facing_tool_name()
            execution_name = mapping.get(parsed.tool_name, parsed.tool_name)
            tool_call_id = f"call_{uuid.uuid4().hex[:12]}"
            code = official_tool_call_to_python_code(parsed, execution_name, tool_call_id=tool_call_id)
            return self.mods.Message(
                sender=self.mods.RoleType.AGENT,
                recipient=self.mods.RoleType.EXECUTION_ENVIRONMENT,
                content=code,
                openai_tool_call_id=tool_call_id,
                openai_function_name=parsed.tool_name,
            )
        if parsed.kind == "tool":
            parsed.kind = "invalid_tool"
            parsed.invalid_reason = f"unknown_tool:{parsed.tool_name}"
        content = parsed.content or parsed.raw or "I need more information to continue."
        return self.mods.Message(
            sender=self.mods.RoleType.AGENT,
            recipient=self.mods.RoleType.USER,
            content=content,
        )


class DeterministicToolSandboxUser:
    """Small offline user simulator for official scenarios.

    It reads the official user-side hidden task instructions, answers simple
    clarification questions, and calls ``end_conversation`` once the agent appears
    done. This avoids requiring an OpenAI user-simulator key for local PT runs.
    """

    model_name = "deterministic_tool_sandbox_user"

    def __init__(self, *, upstream_path: Optional[str | Path] = None, max_agent_tries: int = 5):
        self.mods = ensure_official_toolsandbox(upstream_path)
        self.role_type = self.mods.RoleType.USER
        self.max_agent_tries = max_agent_tries
        self.agent_messages_seen = 0

    def respond(self, ending_index: Optional[int] = None) -> None:
        messages = _get_messages(self.mods, ending_index=ending_index)
        _validate_recipient(messages, self.role_type)
        visible = _filter_messages(messages, self.role_type)
        if visible and visible[-1].sender == self.mods.RoleType.SYSTEM:
            return
        last = visible[-1]
        if last.sender == self.mods.RoleType.EXECUTION_ENVIRONMENT:
            return

        task = _latest_user_task(visible)
        content = str(last.content or "")
        self.agent_messages_seen += 1
        if self._should_end(content):
            _add_messages(self.mods, [self._end_message()])
            return
        answer = _answer_user_question(content, task)
        if self.agent_messages_seen >= self.max_agent_tries and not _is_question(content):
            _add_messages(self.mods, [self._end_message()])
            return
        _add_messages(
            self.mods,
            [
                self.mods.Message(
                    sender=self.mods.RoleType.USER,
                    recipient=self.mods.RoleType.AGENT,
                    content=answer,
                )
            ],
        )

    def teardown(self) -> None:
        return None

    def _should_end(self, agent_content: str) -> bool:
        lower = agent_content.lower()
        if not lower.strip():
            return False
        if _is_question(agent_content):
            return False
        done_markers = (
            "sent",
            "success",
            "completed",
            "done",
            "updated",
            "removed",
            "added",
            "created",
            "set",
            "turned",
            "found",
            "could not complete",
            "can't complete",
            "cannot complete",
        )
        return any(marker in lower for marker in done_markers)

    def _end_message(self) -> Any:
        return self.mods.Message(
            sender=self.mods.RoleType.USER,
            recipient=self.mods.RoleType.EXECUTION_ENVIRONMENT,
            content="end_conversation()",
        )


def split_official_generation(raw: str, *, thinking_enabled: bool = True) -> tuple[str, str, bool, bool]:
    ext = extract(raw)
    if ext.had_explicit_cot or not thinking_enabled:
        return _clean_thinking_text(ext.cot), _strip_stray_thinking(ext.answer), ext.had_explicit_cot, False
    span = _official_action_span(raw or "")
    if span is None:
        return "", _strip_stray_thinking(ext.answer), ext.had_explicit_cot, False
    start, _end, action = span
    cot = _clean_thinking_text((raw or "")[:start])
    if not cot:
        return "", _strip_stray_thinking(action), ext.had_explicit_cot, False
    return cot, _strip_stray_thinking(action), ext.had_explicit_cot, True


def _clean_thinking_text(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned[len("<think>") :]
    if cleaned.endswith("</think>"):
        cleaned = cleaned[: -len("</think>")]
    return cleaned.strip()


def _strip_stray_thinking(text: str) -> str:
    cleaned = (text or "").strip()
    if "<think>" not in cleaned:
        return cleaned
    return cleaned.split("<think>", 1)[0].strip()


def parse_official_agent_action(text: str, available_tool_names: Optional[set[str]] = None) -> ParsedOfficialAction:
    raw = _strip_code_fences(text or "").strip()
    match = _last_prefixed_action(raw)
    prefix = None
    body = raw
    if match:
        prefix = match.group("kind").upper()
        body = match.group("body").strip()

    if prefix == "FINAL":
        return ParsedOfficialAction(kind="final", raw=raw, content=body)
    if prefix == "ASK_USER":
        return ParsedOfficialAction(kind="ask_user", raw=raw, content=body)
    if prefix == "TOOL":
        return _parse_tool_body(body, raw=raw, available_tool_names=available_tool_names)

    parsed_json = _try_json(raw)
    if isinstance(parsed_json, dict) and ("tool_name" in parsed_json or "name" in parsed_json):
        name = str(parsed_json.get("tool_name") or parsed_json.get("name"))
        args = parsed_json.get("arguments") or parsed_json.get("args") or {}
        if isinstance(args, dict):
            return _validate_tool(name, args, raw=raw, available_tool_names=available_tool_names)

    call_like = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", raw, re.S)
    if call_like:
        return _parse_tool_body(raw, raw=raw, available_tool_names=available_tool_names)
    if _is_question(raw):
        return ParsedOfficialAction(kind="ask_user", raw=raw, content=_strip_role_prefix(raw))
    return ParsedOfficialAction(kind="message", raw=raw, content=raw)


def official_tool_call_to_python_code(
    parsed: ParsedOfficialAction,
    execution_tool_name: str,
    *,
    tool_call_id: str = "call_0",
) -> str:
    args = parsed.args if parsed.args is not None else {}
    return (
        f"{tool_call_id}_parameters = {args!r}\n"
        f"{tool_call_id}_response = {execution_tool_name}(**{tool_call_id}_parameters)\n"
        f"print(repr({tool_call_id}_response))"
    )


def _parse_tool_body(
    body: str,
    *,
    raw: str,
    available_tool_names: Optional[set[str]],
) -> ParsedOfficialAction:
    match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", body, re.S)
    if not match:
        return ParsedOfficialAction(
            kind="invalid_tool",
            raw=raw,
            content=body,
            invalid_reason="malformed_tool_call",
        )
    name = match.group(1)
    arg_text = match.group(2).strip()
    if not arg_text:
        return _validate_tool(name, {}, raw=raw, available_tool_names=available_tool_names)
    parsed_json = _try_json(arg_text)
    if isinstance(parsed_json, dict):
        return _validate_tool(name, parsed_json, raw=raw, available_tool_names=available_tool_names)
    try:
        call = ast.parse(f"f({arg_text})", mode="eval").body
        if isinstance(call, ast.Call):
            if len(call.args) == 1 and isinstance(ast.literal_eval(call.args[0]), dict):
                return _validate_tool(
                    name,
                    ast.literal_eval(call.args[0]),
                    raw=raw,
                    available_tool_names=available_tool_names,
                )
            if not call.args:
                kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
                return _validate_tool(name, kwargs, raw=raw, available_tool_names=available_tool_names)
    except Exception:
        pass
    return _validate_tool(
        name,
        None,
        raw=raw,
        available_tool_names=available_tool_names,
        raw_arguments=arg_text,
    )


def _validate_tool(
    name: str,
    args: Optional[dict[str, Any]],
    *,
    raw: str,
    available_tool_names: Optional[set[str]],
    raw_arguments: str = "",
) -> ParsedOfficialAction:
    if available_tool_names is not None and name not in available_tool_names:
        return ParsedOfficialAction(
            kind="invalid_tool",
            raw=raw,
            tool_name=name,
            args=args,
            raw_arguments=raw_arguments,
            invalid_reason=f"unknown_tool:{name}",
        )
    return ParsedOfficialAction(
        kind="tool",
        raw=raw,
        tool_name=name,
        args=args,
        raw_arguments=raw_arguments,
    )


def _prepare_official_context(scenario: Any, roles: dict[Any, Any], scenario_name: str, mods: OfficialModules) -> None:
    execution_context = copy.deepcopy(scenario.starting_context)
    mods.set_current_context(execution_context)
    sandbox_db = execution_context.get_database(
        mods.DatabaseNamespace.SANDBOX,
        drop_sandbox_message_index=False,
        get_all_history_snapshots=True,
    )
    max_sandbox_message_index = execution_context.max_sandbox_message_index
    for message_index in range(max_sandbox_message_index + 1):
        if (
            sandbox_db["recipient"][message_index] == mods.RoleType.EXECUTION_ENVIRONMENT
            and sandbox_db["sender"][message_index] == mods.RoleType.SYSTEM
        ):
            roles[sandbox_db["recipient"][message_index]].respond(ending_index=message_index)
    assert mods.get_current_context().max_sandbox_message_index == max_sandbox_message_index, scenario_name


def _official_action_system_prompt(available_tools: dict[str, Callable[..., Any]]) -> str:
    tools = "\n".join(_format_tool(name, tool) for name, tool in sorted(available_tools.items()))
    return (
        f"{OFFICIAL_PROMPT_MARKER}\n"
        "You are the ToolSandbox agent. You may either call exactly one tool, ask the user "
        "for missing information, or send a final user-facing message.\n"
        "Return exactly one of these forms, with no Markdown:\n"
        "TOOL: tool_name({\"arg\": value})\n"
        "ASK_USER: short clarification question\n"
        "FINAL: short completion message\n\n"
        "Available tools:\n"
        f"{tools if tools else '- none'}"
    )


def _format_tool(agent_name: str, tool: Callable[..., Any]) -> str:
    try:
        signature = str(inspect.signature(tool))
    except Exception:
        signature = "(...)"
    doc = inspect.getdoc(tool) or ""
    doc = " ".join(line.strip() for line in doc.splitlines()[:5] if line.strip())
    if len(doc) > 420:
        doc = doc[:417] + "..."
    return f"- {agent_name}{signature}: {doc}"


def _get_messages(mods: OfficialModules, ending_index: Optional[int] = None) -> list[Any]:
    current_context = mods.get_current_context()
    sandbox_database = current_context.get_database(
        namespace=mods.DatabaseNamespace.SANDBOX,
        get_all_history_snapshots=True,
        drop_sandbox_message_index=False,
    )
    if ending_index is not None:
        import polars as pl

        sandbox_database = sandbox_database.filter(pl.col("sandbox_message_index") <= ending_index)
    return [
        mods.Message(**row)
        for row in sandbox_database.drop("sandbox_message_index").to_dicts()
    ]


def _add_messages(mods: OfficialModules, messages: list[Any]) -> None:
    import attrs

    mods.get_current_context().add_to_database(
        namespace=mods.DatabaseNamespace.SANDBOX,
        rows=[attrs.asdict(message) for message in messages],
    )


def _validate_recipient(messages: list[Any], role_type: Any) -> None:
    if messages[-1].recipient != role_type:
        raise KeyError(f"Expected last message for {role_type}, got {messages[-1].recipient}")


def _filter_messages(messages: list[Any], role_type: Any) -> list[Any]:
    return [message for message in messages if role_type in message.visible_to]


def _available_tools(mods: OfficialModules, role_type: Any, *, scrambling_allowed: bool) -> dict[str, Callable[..., Any]]:
    name_to_tool = mods.get_current_context().get_available_tools(scrambling_allowed=scrambling_allowed)
    return {
        name: tool
        for name, tool in name_to_tool.items()
        if role_type in getattr(tool, "visible_to", (mods.RoleType.AGENT,))
    }


def _condition_chat_template_kwargs(base_kwargs: dict, condition: str) -> dict:
    out = dict(base_kwargs or {})
    out.setdefault("enable_thinking", True)
    out["preserve_thinking"] = condition == "preserve_thinking"
    return out


def _last_prompt_text(fn: Optional[Callable]) -> str:
    owner = getattr(fn, "__self__", None)
    prompt = getattr(owner, "last_prompt_text", "")
    return prompt if isinstance(prompt, str) else ""


def _prompt_diagnostics(
    prompt: str,
    messages: list[dict[str, Any]],
    chat_template_kwargs: dict,
    token_counter: Callable[[str], int],
    usage: dict[str, Any],
) -> dict[str, Any]:
    diagnostics = preserved_reasoning_diagnostics(
        prompt,
        messages,
        preserve=bool((chat_template_kwargs or {}).get("preserve_thinking")),
        token_counter=token_counter,
    )
    for key in (
        "prompt_reasoning_tokens",
        "prompt_reasoning_messages",
        "prompt_reasoning_expected_messages",
        "prompt_contains_preserved_reasoning",
        "prompt_template_fallback_applied",
    ):
        if key in usage:
            diagnostics[key] = usage[key]
    diagnostics.setdefault("prompt_template_fallback_applied", False)
    return diagnostics


def _render_messages(messages: list[dict[str, Any]], chat_template_kwargs: dict) -> str:
    preserve = bool((chat_template_kwargs or {}).get("preserve_thinking"))
    lines = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant" and preserve and msg.get("reasoning_content"):
            content = f"<think>\n{msg['reasoning_content']}\n</think>\n\n{content}"
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _action_answer_for_record(parsed: ParsedOfficialAction) -> str:
    if parsed.kind == "tool" and parsed.tool_name:
        if parsed.args is not None:
            return f"TOOL: {parsed.tool_name}({json.dumps(parsed.args, ensure_ascii=False)})"
        return f"TOOL: {parsed.tool_name}({parsed.raw_arguments})"
    if parsed.kind == "ask_user":
        return f"ASK_USER: {parsed.content}"
    if parsed.kind == "final":
        return f"FINAL: {parsed.content}"
    return parsed.content or parsed.raw


def _official_action_span(text: str) -> Optional[tuple[int, int, str]]:
    matches = list(re.finditer(
        r"(?im)^\s*(?:assistant\s*:\s*)?(TOOL|FINAL|ASK_USER)\s*:\s*.+$",
        text or "",
    ))
    if not matches:
        return None
    match = matches[-1]
    return match.start(), match.end(), match.group(0).strip()


def _last_prefixed_action(text: str):
    matches = list(re.finditer(
        r"(?im)^\s*(?:assistant\s*:\s*)?(?P<kind>TOOL|FINAL|ASK_USER)\s*:\s*(?P<body>.+?)\s*$",
        text or "",
    ))
    return matches[-1] if matches else None


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _strip_role_prefix(text: str) -> str:
    return re.sub(r"(?im)^\s*assistant\s*:\s*", "", text or "").strip()


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return None


def _normalize_list(value: Optional[Sequence[str] | str]) -> Optional[list[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        out = [part.strip() for part in value.split(",") if part.strip()]
    else:
        out = [str(part).strip() for part in value if str(part).strip()]
    return out or None


def _normalize_category_names(value: Optional[Sequence[str] | str]) -> set[str]:
    names = _normalize_list(value) or []
    return {name.upper().replace("-", "_") for name in names}


def _scenario_category_names(scenario: Any) -> set[str]:
    return {getattr(category, "name", str(category)).upper() for category in scenario.categories}


def _latest_user_task(messages: list[Any]) -> str:
    for message in reversed(messages):
        if "Answer User B's questions given the following task" in str(message.content):
            text = str(message.content)
            marker = "Answer User B's questions given the following task you (User A) want User B to complete:"
            return text.split(marker, 1)[-1].strip()
    return ""


def _answer_user_question(question: str, task: str) -> str:
    q = question.lower()
    if any(token in q for token in ("confirm", "look good", "ok?", "okay?", "right?")):
        return "Yep"
    if "phone" in q:
        phone = re.search(r"\+\d[\d\s-]+", task)
        return phone.group(0).strip() if phone else "I don't know the phone number."
    if any(token in q for token in ("who", "recipient", "contact", "person", "send to", "message to", "name")):
        name = _extract_contact_name(task)
        if name:
            return name
    if any(token in q for token in ("say", "content", "message", "text")):
        content = _extract_message_content(task)
        if content:
            return content
    if "where" in q or "city" in q or "location" in q:
        return "I don't know."
    return "I don't have more information. Please use the tools if possible."


def _extract_contact_name(task: str) -> str:
    patterns = [
        r"(?:send|message).*?\bto\s+([A-Z][A-Za-z' -]+?)(?:\s+saying|\s+that|[.,]|$)",
        r"(?:contact|person).*?\b([A-Z][A-Za-z' -]+?)(?:[.,]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, task)
        if match:
            return match.group(1).strip().strip('"')
    return ""


def _extract_message_content(task: str) -> str:
    match = re.search(r"saying:\s*\"?(.+?)(?:\"?\s+You only|\"?\s*$)", task, re.S)
    if match:
        return match.group(1).strip().strip('"')
    return ""


def _is_question(text: str) -> bool:
    lower = text.lower()
    return "?" in text or any(
        lower.strip().startswith(prefix)
        for prefix in ("who", "what", "which", "where", "when", "could you", "can you", "please provide")
    )


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _wordcount(text: str) -> int:
    return max(1, len(str(text).split()))
