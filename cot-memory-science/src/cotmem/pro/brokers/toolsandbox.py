"""Built-in ToolSandbox broker: official scorer when installed, real fixture loop otherwise."""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from ...tasks import tool_sandbox_official as official
from ...tasks.tool_sandbox import (
    ToolSandboxEnv,
    extract_tool_sandbox_action,
    load_tool_sandbox,
)
from ..adapters import AdapterCapabilities, PreparedGroup
from ..schema import CellResult, ExperimentCell, FidelityCheck, ModelCallStat
from .common import (
    CompressionEngine,
    GenerationSettings,
    ResearchModelClient,
    broker_url_from_context,
    memory_messages,
    runtime_benchmark_path,
    verify_template_canary,
)


SYSTEM_PROMPT = """You are running ToolSandbox. Think privately if useful.
Return exactly one visible action line and no markdown:
TOOL: tool_name({"argument": "value"})
ASK_USER: one concise clarification
FINAL: one concise completion message
Never invent tool results or unavailable user details."""


class ToolSandboxProAdapter:
    def __init__(self, *, task_ids: Sequence[str], context: Mapping[str, Any]):
        self._task_ids = tuple(task_ids)
        self.context = dict(context)
        self.settings = GenerationSettings.from_context(context)
        self.strategy_spec = dict(dict(context.get("cell") or {}).get("strategy") or {})
        self.base_url = broker_url_from_context(context)
        self.capabilities = AdapterCapabilities(
            benchmark="tool_sandbox_official",
            installed=True,
            synthetic=False,
            supports_message_history_v3=True,
            supports_native_reasoning=True,
            supports_frozen_first_turn=True,
            official_grader=True,
            pt_supported=True,
            hook="cotmem.pro.brokers.toolsandbox:make_adapter",
            details={
                "model_endpoint": self.base_url,
                "official_when_checkout_present": True,
                "fixture_fallback_is_diagnostic": True,
                "template_gate": "control_plane_real_run_preflight",
            },
        )

    def list_tasks(self) -> Sequence[str]:
        return self._task_ids

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup:
        canary = verify_template_canary(self.context)
        if self._official_available():
            prepared = self._prepare_official(cell)
        else:
            prepared = self._prepare_fixture(cell)
        return PreparedGroup(
            group_id=prepared.group_id,
            benchmark=prepared.benchmark,
            task_id=prepared.task_id,
            seed=prepared.seed,
            first_turn_trace_hash=prepared.first_turn_trace_hash,
            payload={**dict(prepared.payload), "template_canary": canary},
        )

    def run_cell(self, cell, prepared, *, emit=None) -> CellResult:
        if bool(prepared.payload.get("fixture_mode")):
            return self._run_fixture(cell, prepared, emit=emit)
        return self._run_official(cell, prepared, emit=emit)

    def _prepare_official(self, cell: ExperimentCell) -> PreparedGroup:
        task = self._official_task(cell.task_id)
        client = self._client(cell, next_turn_index=0)
        config = self._official_config(cell, client, condition="visible_history")
        trace = official.freeze_official_first_turn(task, config)
        if not trace.valid or not client.responses:
            raise RuntimeError(
                "ToolSandbox turn 0 could not be frozen: " + "; ".join(trace.invalid_reasons)
            )
        response = client.responses[-1]
        request_hash = str(response.get("request_hash") or "")
        if not request_hash:
            raise RuntimeError("model broker did not return request_hash for ToolSandbox turn 0")
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=request_hash,
            payload={
                "fixture_mode": False,
                "first_response": response,
                "first_call": asdict(client.calls[-1]),
                "official_trace": asdict(trace),
                "scenario_name": task.name,
            },
        )

    def _run_official(self, cell, prepared, *, emit=None) -> CellResult:
        task = self._official_task(cell.task_id)
        client = self._client(cell, next_turn_index=1)
        engine = CompressionEngine(
            client=client,
            strategy_spec=self.strategy_spec,
            settings=self.settings,
        )
        config = self._official_config(cell, client, condition=cell.strategy)
        trace = official.OfficialFirstTurnTrace(**dict(prepared.payload["official_trace"]))
        output_dir = Path(dict(self.context.get("cell") or {}).get("artifact_dir") or ".")
        started = time.perf_counter()
        with _pro_memory_patch(engine, strategy=cell.strategy):
            outcome = official.run_official_scenario(
                task,
                config,
                base_trace=trace,
                output_directory=output_dir,
                max_messages=self.settings.max_turns,
            )
        first_call = ModelCallStat.from_dict(dict(prepared.payload["first_call"]))
        calls = (first_call, *client.calls)
        turns = []
        for record in outcome.records:
            row = {
                "turn_idx": record.turn_idx,
                "action_type": record.action_type,
                "action": record.answer,
                "reasoning": record.cot,
                "tool_name": record.tool_name,
                "invalid_action": record.invalid_action,
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": record.completion_tokens,
                "reasoning_reinjected": record.prompt_contains_preserved_reasoning,
                "reasoning_leak_messages": record.prompt_reasoning_leak_messages,
            }
            turns.append(row)
            if emit:
                emit("turn_completed", {key: value for key, value in row.items() if key != "reasoning"})
        metrics = dict(outcome.metrics or {})
        exception = outcome.exception_type or metrics.get("exception_type")
        score = float(metrics.get("similarity") or 0.0)
        success = score >= official.OFFICIAL_SUCCESS_THRESHOLD
        prior_records = outcome.records[1:]
        expected = _expects_reasoning(cell.strategy)
        observed = (
            all(record.prompt_contains_preserved_reasoning for record in prior_records)
            if expected and prior_records
            else (not expected)
        )
        leaks = sum(record.prompt_reasoning_leak_messages for record in prior_records)
        fidelity = FidelityCheck(
            template_verified=bool(prepared.payload.get("template_canary", {}).get("ok")),
            first_turn_match=True,
            reasoning_leak=bool(leaks),
            expected_reasoning=expected,
            observed_reasoning=observed,
            first_turn_trace_hash=prepared.first_turn_trace_hash,
            blocker=str(exception or ""),
        )
        return CellResult(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            strategy=cell.strategy,
            seed=cell.seed,
            status="error" if exception else "ok",
            fidelity=fidelity,
            success=None if exception else success,
            score=None if exception else score,
            official_score=None if exception else score,
            calls=tuple(calls),
            turns=tuple(turns),
            turn_count=len(turns),
            step_count=len(turns),
            invalid_action_count=sum(record.invalid_action for record in outcome.records),
            repeated_action_count=0,
            loop_detected=False,
            timeout=not exception and not success and len(turns) >= self.settings.max_turns,
            compression_calls=engine.call_count,
            compression_input_tokens=engine.input_tokens,
            compression_output_tokens=engine.output_tokens,
            compression_latency_ms=engine.latency_ms,
            compression_fallback_count=engine.fallback_count,
            peak_context_tokens=max((call.context_tokens or 0 for call in calls), default=0),
            wall_time_ms=sum(call.total_ms or 0.0 for call in calls)
            or (time.perf_counter() - started) * 1000.0,
            error_type=str(exception or ""),
            error_message=str(outcome.traceback or ""),
            artifacts={
                "conversation_path": outcome.conversation_path,
                "pretty_print_path": outcome.pretty_print_path,
                "output_directory": outcome.output_directory,
            },
            metadata={
                "fixture_mode": False,
                "scientific_evidence": True,
                "grader": "official_toolsandbox_similarity",
                "milestone_similarity": metrics.get("milestone_similarity"),
                "minefield_similarity": metrics.get("minefield_similarity"),
                "categories": task.categories,
                "first_turn_replayed": bool(
                    dict(prepared.payload.get("first_response") or {}).get("replayed")
                ),
                "template_gate_source": "control_plane_real_run_preflight",
            },
        )

    def _prepare_fixture(self, cell: ExperimentCell) -> PreparedGroup:
        env = self._fixture_env(cell.task_id)
        initial = env.initial(seed=cell.seed)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": initial},
        ]
        client = self._client(cell, next_turn_index=0)
        response = client.chat(
            messages,
            turn_index=0,
            actor="agent",
            seed=cell.seed,
            think=True,
            freeze_first_turn=True,
        )
        request_hash = str(response.get("request_hash") or "")
        if not request_hash:
            raise RuntimeError("model broker did not return request_hash for fixture turn 0")
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=request_hash,
            payload={
                "fixture_mode": True,
                "first_response": response,
                "first_call": asdict(client.calls[-1]),
                "initial_prompt": initial,
                "actual_task_id": env.task_id,
            },
        )

    def _run_fixture(self, cell, prepared, *, emit=None) -> CellResult:
        env = self._fixture_env(cell.task_id)
        initial = env.initial(seed=cell.seed)
        if initial != prepared.payload.get("initial_prompt"):
            raise RuntimeError("ToolSandbox fixture initial prompt changed after freeze")
        client = self._client(cell, next_turn_index=1)
        engine = CompressionEngine(
            client=client,
            strategy_spec=self.strategy_spec,
            settings=self.settings,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": initial},
        ]
        response = dict(prepared.payload["first_response"])
        turns = []
        success: Optional[bool] = None
        invalid_count = repeated_count = 0
        expected = _expects_reasoning(cell.strategy)
        observed_checks: list[bool] = []
        reasoning_leak = False
        seen_actions: set[str] = set()
        error: Optional[Exception] = None
        started = time.perf_counter()
        for turn_index in range(self.settings.max_turns):
            if turn_index > 0:
                has_reasoning = any(
                    message.get("role") == "assistant" and message.get("reasoning_content")
                    for message in messages
                )
                observed_checks.append(bool(has_reasoning) == expected)
                reasoning_leak = reasoning_leak or (not expected and bool(has_reasoning))
                response = client.chat(
                    messages,
                    actor="agent",
                    turn_index=turn_index,
                    seed=cell.seed + turn_index,
                    think=True,
                    freeze_first_turn=False,
                )
            content = str(response.get("content") or "")
            reasoning = str(response.get("reasoning") or "")
            action = extract_tool_sandbox_action(content)
            step = env.step(action)
            repeated = action in seen_actions
            seen_actions.add(action)
            invalid_count += int(step.invalid_action)
            repeated_count += int(repeated or step.repeated_tool)
            turn = {
                "turn_idx": turn_index,
                "action_type": step.action_type,
                "action": action,
                "reasoning": reasoning,
                "visible_content": content,
                "feedback": step.feedback,
                "correct": step.correct,
                "milestone_score": step.milestone_score,
                "invalid_action": step.invalid_action,
                "repeated_action": repeated or step.repeated_tool,
                "terminal_reason": step.terminal_reason,
            }
            turns.append(turn)
            if emit:
                emit("turn_completed", {key: value for key, value in turn.items() if key != "reasoning"})
            if step.done:
                success = bool(step.correct)
                break
            try:
                messages.extend(
                    memory_messages(
                        [{"role": "assistant", "content": content, "reasoning_content": reasoning}],
                        engine=engine,
                    )
                )
            except Exception as exc:
                error = exc
                break
            messages.append({"role": "user", "content": step.feedback})
        if success is None and error is None:
            success = False
        first_call = ModelCallStat.from_dict(dict(prepared.payload["first_call"]))
        calls = (first_call, *client.calls)
        score = turns[-1]["milestone_score"] if turns else 0.0
        observed = all(observed_checks) if observed_checks else (not expected or bool(response.get("reasoning")))
        fidelity = FidelityCheck(
            template_verified=bool(prepared.payload.get("template_canary", {}).get("ok")),
            first_turn_match=True,
            reasoning_leak=reasoning_leak,
            expected_reasoning=expected,
            observed_reasoning=observed if expected else False,
            first_turn_trace_hash=prepared.first_turn_trace_hash,
            blocker=str(error or ""),
        )
        return CellResult(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            strategy=cell.strategy,
            seed=cell.seed,
            status="error" if error else "ok",
            fidelity=fidelity,
            success=None if error else success,
            score=None if error else float(score),
            official_score=None,
            calls=tuple(calls),
            turns=tuple(turns),
            turn_count=len(turns),
            step_count=len(turns),
            invalid_action_count=invalid_count,
            repeated_action_count=repeated_count,
            loop_detected=repeated_count >= 2,
            timeout=not success and len(turns) >= self.settings.max_turns,
            compression_calls=engine.call_count,
            compression_input_tokens=engine.input_tokens,
            compression_output_tokens=engine.output_tokens,
            compression_latency_ms=engine.latency_ms,
            compression_fallback_count=engine.fallback_count,
            peak_context_tokens=max((call.context_tokens or 0 for call in calls), default=0),
            wall_time_ms=sum(call.total_ms or 0.0 for call in calls)
            or (time.perf_counter() - started) * 1000.0,
            error_type=type(error).__name__ if error else "",
            error_message=str(error or ""),
            metadata={
                "fixture_mode": True,
                "scientific_evidence": False,
                "actual_task_id": prepared.payload.get("actual_task_id"),
                "grader": "local_milestone_fixture",
                "first_turn_replayed": bool(
                    dict(prepared.payload.get("first_response") or {}).get("replayed")
                ),
                "template_gate_source": "control_plane_real_run_preflight",
            },
        )

    def _official_config(self, cell, client, *, condition: str):
        return SimpleNamespace(
            condition=condition,
            model_call=client,
            token_counter=lambda text: max(1, len(str(text).split())),
            system_prompt=SYSTEM_PROMPT,
            seed=cell.seed,
            chat_template_kwargs={"enable_thinking": True},
            pt_inject_into_content=False,
        )

    def _client(self, cell: ExperimentCell, *, next_turn_index: int) -> ResearchModelClient:
        return ResearchModelClient(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            strategy_id=cell.strategy,
            settings=self.settings,
            next_turn_index=next_turn_index,
            base_url=self.base_url,
        )

    def _official_available(self) -> bool:
        path = runtime_benchmark_path("tool_sandbox_official")
        return (path / "tool_sandbox").is_dir()

    def _official_task(self, task_id: str):
        name = task_id.removeprefix("tool-sandbox-official/")
        return official.load_tool_sandbox_official(
            n=1,
            path=runtime_benchmark_path("tool_sandbox_official"),
            scenario_names=[name],
            exclude_external_api=True,
        )[0]

    def _fixture_env(self, task_id: str) -> ToolSandboxEnv:
        aliases = {"cellular_off": "tool-sandbox-state-message"}
        wanted = aliases.get(task_id, task_id)
        for env in load_tool_sandbox():
            if env.task_id == wanted:
                return env
        raise FileNotFoundError(
            f"Official ToolSandbox checkout is absent and {task_id!r} has no real-loop fixture"
        )


@contextlib.contextmanager
def _pro_memory_patch(engine: CompressionEngine, *, strategy: str):
    original_apply = official.apply_memory_policy
    original_kwargs = official.chat_template_kwargs_for_policy

    def apply(messages, *, memory_policy, inject_into_content=False):
        del memory_policy, inject_into_content
        return memory_messages(messages, engine=engine)

    def template_kwargs(base, memory_policy):
        del memory_policy
        out = dict(base or {})
        out["enable_thinking"] = True
        out["preserve_thinking"] = _expects_reasoning(strategy)
        return out

    official.apply_memory_policy = apply
    official.chat_template_kwargs_for_policy = template_kwargs
    try:
        yield
    finally:
        official.apply_memory_policy = original_apply
        official.chat_template_kwargs_for_policy = original_kwargs


def make_adapter(*, benchmark: str, task_ids: Sequence[str], context=None):
    if benchmark != "tool_sandbox_official":
        raise ValueError(f"ToolSandbox broker cannot run {benchmark}")
    return ToolSandboxProAdapter(task_ids=task_ids, context=dict(context or {}))


def _expects_reasoning(strategy: str) -> bool:
    return strategy not in {"answer_only", "discard"}
