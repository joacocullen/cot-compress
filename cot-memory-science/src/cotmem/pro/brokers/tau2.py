"""Built-in tau2-bench broker for the pinned, isolated Python 3.12 worker.

The upstream runner and evaluator remain authoritative.  Only its two LLM
participants are replaced: the agent and the user simulator both call the
control-plane model broker, which serializes access to the single local model.
The first user transition is captured once per paired group and replayed in
every arm; the first agent request is additionally frozen by the control
plane's group hash gate.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from ..adapters import AdapterBlocked, AdapterCapabilities, PreparedGroup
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


PINNED_COMMIT = "d8e915f7f46b56af9b14d5d0544ccc9fd5d71009"
DEFAULT_DOMAIN = "airline"
DEFAULT_SPLIT = "base"
MODEL_ALIAS = "qwen3.6-35b-a3b-ud-q3-k-xl"
_REGISTRATION_COUNTER = 0


@dataclass
class _AgentState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    turn_index: int = 0


@dataclass
class _UserState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    call_index: int = 0


@dataclass(frozen=True)
class _RuntimeProbe:
    ready: bool
    checkout: Path
    python: str
    commit: str = ""
    blocker: str = ""


class Tau2ProAdapter:
    """Run official tau2 tasks while controlling native reasoning memory."""

    def __init__(self, *, task_ids: Sequence[str], context: Mapping[str, Any]):
        self._task_ids = tuple(_plain_task_id(task_id) for task_id in task_ids)
        self.context = dict(context)
        self.settings = GenerationSettings.from_context(context)
        self.strategy_spec = dict(dict(context.get("cell") or {}).get("strategy") or {})
        self.base_url = broker_url_from_context(context)
        self.domain = str(
            self.strategy_spec.get("domain")
            or dict(context.get("cell") or {}).get("domain")
            or DEFAULT_DOMAIN
        )
        self.split = str(
            self.strategy_spec.get("task_split")
            or dict(context.get("cell") or {}).get("task_split")
            or DEFAULT_SPLIT
        )
        probe = probe_runtime()
        if not probe.ready:
            raise AdapterBlocked(probe.blocker)
        self.checkout = probe.checkout
        self.mods = _load_upstream(self.checkout)
        self.capabilities = AdapterCapabilities(
            benchmark="tau2_bench",
            installed=True,
            synthetic=False,
            supports_message_history_v3=True,
            supports_native_reasoning=True,
            supports_frozen_first_turn=True,
            official_grader=True,
            pt_supported=True,
            hook="cotmem.pro.brokers.tau2:make_adapter",
            details={
                "builtin": True,
                "checkout": str(self.checkout),
                "upstream_commit": PINNED_COMMIT,
                "python": probe.python,
                "domain": self.domain,
                "task_split": self.split,
                "model_endpoint": self.base_url,
                "agent_actor": "agent",
                "user_sim_actor": "user_sim",
                "official_runner": "tau2.runner.run_single_task",
                "official_grader": "SimulationRun.reward_info.reward",
                "template_gate": "control_plane_real_run_preflight",
            },
        )

    def list_tasks(self) -> Sequence[str]:
        return self._task_ids

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup:
        """Freeze the initial user transition and the first agent request."""

        canary = verify_template_canary(self.context)
        frozen_path = self._prepared_group_path(cell)
        if frozen_path is not None and frozen_path.is_file():
            frozen = _load_frozen_group(frozen_path)
            _validate_frozen_group(frozen, cell=cell)
            return PreparedGroup(
                group_id=cell.group_id,
                benchmark=cell.benchmark,
                task_id=cell.task_id,
                seed=cell.seed,
                first_turn_trace_hash=str(frozen["first_turn_trace_hash"]),
                payload={
                    **dict(frozen["payload"]),
                    "template_canary": canary,
                    "frozen_group_path": str(frozen_path),
                },
            )
        task = self._task(cell.task_id)
        agent_client = self._client(cell, next_turn_index=0)
        user_client = self._client(cell, next_turn_index=0)
        agent_records: list[dict[str, Any]] = []
        replayed_user_messages: list[dict[str, Any]] = []
        agent_cls, user_cls = _participant_classes(
            self.mods,
            agent_client=agent_client,
            user_client=user_client,
            engine=None,
            replay_user_messages=(),
            replay_capture=replayed_user_messages,
            agent_records=agent_records,
            seed=cell.seed,
        )
        config = self._register_and_configure(cell, agent_cls=agent_cls, user_cls=user_cls)
        orchestrator = self.mods["build_text_orchestrator"](
            config,
            task,
            seed=cell.seed,
        )
        try:
            orchestrator._run_start_time = self.mods["get_now"]()
            orchestrator._run_start_perf = time.perf_counter()
            orchestrator.initialize()
            safety_steps = 0
            while not agent_client.responses and not orchestrator.done:
                orchestrator.step()
                orchestrator._check_termination()
                safety_steps += 1
                if safety_steps > min(12, self.settings.max_turns):
                    raise AdapterBlocked(
                        "tau2 initial transition did not reach the first agent call within 12 steps"
                    )
        finally:
            orchestrator._cleanup()
        if not agent_client.responses or not agent_client.calls:
            raise AdapterBlocked("tau2 did not produce a first agent model call")
        response = agent_client.responses[0]
        request_hash = str(response.get("request_hash") or "")
        if not request_hash:
            raise AdapterBlocked("model broker did not return request_hash for tau2 turn 0")
        if not replayed_user_messages:
            raise AdapterBlocked("tau2 initial transition did not contain a user-simulator response")
        payload = {
            "domain": self.domain,
            "task_split": self.split,
            "actual_task_id": str(task.id),
            "replay_user_messages": replayed_user_messages,
            "replay_user_calls": [asdict(call) for call in user_client.calls],
            "first_agent_content": str(response.get("content") or ""),
            "first_agent_reasoning_sha256": _text_digest(str(response.get("reasoning") or "")),
            "initial_transition_steps": safety_steps,
            "template_canary": canary,
            "upstream_commit": PINNED_COMMIT,
            "frozen_group_path": str(frozen_path) if frozen_path is not None else "",
        }
        if frozen_path is not None:
            _write_frozen_group(
                frozen_path,
                {
                    "schema_version": 1,
                    "run_id": cell.run_id,
                    "group_id": cell.group_id,
                    "benchmark": cell.benchmark,
                    "task_id": cell.task_id,
                    "seed": cell.seed,
                    "first_turn_trace_hash": request_hash,
                    "upstream_commit": PINNED_COMMIT,
                    "payload": {key: value for key, value in payload.items() if key != "template_canary"},
                },
            )
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=request_hash,
            payload=payload,
        )

    def run_cell(
        self,
        cell: ExperimentCell,
        prepared: PreparedGroup,
        *,
        emit: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    ) -> CellResult:
        if prepared.group_id != cell.group_id:
            raise AdapterBlocked("tau2 prepared group does not match the cell")
        if str(prepared.payload.get("upstream_commit")) != PINNED_COMMIT:
            raise AdapterBlocked("tau2 prepared group was produced by a different upstream commit")
        task = self._task(cell.task_id)
        if str(task.id) != str(prepared.payload.get("actual_task_id")):
            raise AdapterBlocked("tau2 task changed after the paired group was frozen")

        agent_client = self._client(cell, next_turn_index=0)
        user_client = self._client(cell, next_turn_index=0)
        judge_client = self._client(cell, next_turn_index=0)
        engine = CompressionEngine(
            client=agent_client,
            strategy_spec=self.strategy_spec,
            settings=self.settings,
        )
        agent_records: list[dict[str, Any]] = []
        agent_cls, user_cls = _participant_classes(
            self.mods,
            agent_client=agent_client,
            user_client=user_client,
            engine=engine,
            replay_user_messages=tuple(prepared.payload.get("replay_user_messages") or ()),
            replay_capture=None,
            agent_records=agent_records,
            seed=cell.seed,
        )
        config = self._register_and_configure(cell, agent_cls=agent_cls, user_cls=user_cls)
        output_dir = Path(dict(self.context.get("cell") or {}).get("artifact_dir") or ".")
        started = time.perf_counter()
        restore_nl_judge = _install_nl_assertion_broker(
            self.mods,
            task=task,
            client=judge_client,
            seed=cell.seed,
        )
        try:
            simulation = self.mods["run_single_task"](
                config,
                task,
                seed=cell.seed,
                save_dir=output_dir,
                verbose_logs=True,
            )
        finally:
            restore_nl_judge()
        if not agent_records:
            raise AdapterBlocked("tau2 official run completed without an agent model call")
        first_hash = str(agent_records[0].get("request_hash") or "")
        if first_hash != prepared.first_turn_trace_hash:
            raise AdapterBlocked(
                "tau2 first-turn hash differs from the frozen paired transition "
                f"({first_hash[:12]} != {prepared.first_turn_trace_hash[:12]})"
            )
        if str(agent_records[0].get("content") or "") != str(
            prepared.payload.get("first_agent_content") or ""
        ):
            raise AdapterBlocked("tau2 frozen first-agent visible response changed between arms")
        if str(agent_records[0].get("reasoning_sha256") or "") != str(
            prepared.payload.get("first_agent_reasoning_sha256") or ""
        ):
            raise AdapterBlocked("tau2 frozen first-agent reasoning changed between arms")

        reward_info = getattr(simulation, "reward_info", None)
        reward = getattr(reward_info, "reward", None)
        termination = _enum_text(getattr(simulation, "termination_reason", ""))
        infrastructure_error = termination in {
            "infrastructure_error",
            "unexpected_error",
            "context_window_exceeded",
        }
        if reward is None:
            infrastructure_error = True
        score = None if infrastructure_error else float(reward)
        success = None if score is None else bool(self.mods["is_successful"](score))

        turns = _simulation_turns(simulation)
        if emit:
            for turn in turns:
                emit(
                    "turn_completed",
                    {
                        key: value
                        for key, value in turn.items()
                        if key not in {"reasoning", "raw_data"}
                    },
                )

        replay_calls = tuple(
            ModelCallStat.from_dict(dict(row))
            for row in prepared.payload.get("replay_user_calls") or ()
        )
        calls = (
            *replay_calls,
            *agent_client.calls,
            *user_client.calls,
            *judge_client.calls,
        )
        expected = _expects_reasoning(cell.strategy)
        later_agent_records = agent_records[1:]
        has_observation = bool(later_agent_records)
        observed = any(record["prompt_has_reasoning"] for record in later_agent_records)
        reasoning_leak = (not expected) and observed
        fidelity_blocker = ""
        if expected and not has_observation:
            fidelity_blocker = (
                "tau2 task ended before a second agent inference could verify reasoning reinjection"
            )
        elif expected and not observed:
            fidelity_blocker = "tau2 agent prompt did not contain expected native reasoning"
        elif not expected and observed:
            fidelity_blocker = "tau2 reasoning leaked into an answer_only/discard agent prompt"
        fidelity = FidelityCheck(
            template_verified=bool(prepared.payload.get("template_canary", {}).get("ok")),
            first_turn_match=True,
            reasoning_leak=reasoning_leak,
            expected_reasoning=expected,
            observed_reasoning=observed if has_observation else False,
            first_turn_trace_hash=prepared.first_turn_trace_hash,
            blocker=fidelity_blocker,
        )
        error_type = "tau2_infrastructure_error" if infrastructure_error else ""
        error_message = (
            f"official tau2 run ended with {termination or 'missing reward_info'}"
            if infrastructure_error
            else ""
        )
        status = "error" if infrastructure_error else "ok"
        wall_time_ms = sum(call.total_ms or 0.0 for call in calls)
        if not wall_time_ms:
            wall_time_ms = (time.perf_counter() - started) * 1000.0
        user_sim_model = _model_id(self.context)
        return CellResult(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            strategy=cell.strategy,
            seed=cell.seed,
            status=status,
            fidelity=fidelity,
            success=success,
            score=score,
            official_score=score,
            calls=tuple(calls),
            turns=tuple(turns),
            turn_count=len(turns),
            step_count=int(getattr(simulation, "step_count", 0) or len(turns)),
            invalid_action_count=_invalid_action_count(simulation),
            repeated_action_count=0,
            loop_detected=False,
            timeout=termination in {"max_steps", "timeout"},
            compression_calls=engine.call_count,
            compression_input_tokens=engine.input_tokens,
            compression_output_tokens=engine.output_tokens,
            compression_latency_ms=engine.latency_ms,
            compression_fallback_count=engine.fallback_count,
            peak_context_tokens=max((call.context_tokens or 0 for call in calls), default=0),
            wall_time_ms=wall_time_ms,
            error_type=error_type,
            error_message=error_message,
            artifacts={
                "output_directory": str(output_dir),
                "simulation_id": str(getattr(simulation, "id", "")),
            },
            metadata={
                "fixture_mode": False,
                "synthetic": False,
                "scientific_evidence": True,
                "grader": "official_tau2_reward",
                "reward_info": _jsonable(reward_info),
                "termination_reason": termination,
                "domain": self.domain,
                "task_split": self.split,
                "user_sim_model": user_sim_model,
                "user_sim_actor": "user_sim",
                "user_sim_serialized_with_agent": True,
                "nl_assertion_judge_model": user_sim_model if judge_client.calls else None,
                "nl_assertion_judge_actor": "judge" if judge_client.calls else None,
                "upstream_commit": PINNED_COMMIT,
                "first_turn_replayed": bool(agent_records[0].get("replayed")),
                "initial_user_transition_replayed": True,
                "initial_transition_steps": prepared.payload.get("initial_transition_steps"),
                "frozen_group_path": prepared.payload.get("frozen_group_path"),
                "template_gate_source": "control_plane_real_run_preflight",
            },
        )

    def _task(self, task_id: str):
        actual = _plain_task_id(task_id)
        tasks = self.mods["get_tasks"](
            self.domain,
            task_split_name=self.split,
            task_ids=[actual],
        )
        if len(tasks) != 1:
            raise AdapterBlocked(f"tau2 task {actual!r} was not resolved uniquely")
        task = tasks[0]
        return task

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

    def _prepared_group_path(self, cell: ExperimentCell) -> Optional[Path]:
        raw = str(self.context.get("out_dir") or "").strip()
        if not raw:
            return None
        return Path(raw).expanduser().resolve() / "groups" / cell.group_id / "tau2-initial.json"

    def _register_and_configure(self, cell, *, agent_cls, user_cls):
        global _REGISTRATION_COUNTER
        _REGISTRATION_COUNTER += 1
        suffix = f"{os.getpid()}_{_REGISTRATION_COUNTER}"
        agent_name = f"cotcompress_pro_agent_{suffix}"
        user_name = f"cotcompress_pro_user_{suffix}"

        def agent_factory(tools, domain_policy, **_kwargs):
            return agent_cls(tools=tools, domain_policy=domain_policy)

        self.mods["registry"].register_agent_factory(agent_factory, agent_name)
        self.mods["registry"].register_user(user_cls, user_name)
        return self.mods["TextRunConfig"](
            domain=self.domain,
            task_set_name=self.domain,
            task_split_name=self.split,
            task_ids=[_plain_task_id(cell.task_id)],
            agent=agent_name,
            user=user_name,
            llm_agent=MODEL_ALIAS,
            llm_user=MODEL_ALIAS,
            llm_args_agent={},
            llm_args_user={},
            max_steps=self.settings.max_turns,
            max_errors=10,
            timeout=None,
            seed=cell.seed,
            enforce_communication_protocol=True,
            verbose_logs=True,
            max_concurrency=1,
            num_trials=1,
            max_retries=0,
            hallucination_retries=0,
        )


def probe_runtime() -> _RuntimeProbe:
    checkout = runtime_benchmark_path("tau2_bench")
    python = sys.version.split()[0]
    if not ((3, 12) <= sys.version_info[:2] < (3, 14)):
        return _RuntimeProbe(
            False,
            checkout,
            python,
            blocker=(
                "tau2 Pro must run in its isolated Python >=3.12,<3.14 worker; "
                f"current interpreter is {python}"
            ),
        )
    if not (checkout / ".git").is_dir() or not (checkout / "src" / "tau2").is_dir():
        return _RuntimeProbe(
            False,
            checkout,
            python,
            blocker=(
                f"pinned tau2 checkout is missing at {checkout}; run the tau2 setup from /setup"
            ),
        )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=checkout,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return _RuntimeProbe(
            False,
            checkout,
            python,
            blocker=f"cannot verify tau2 checkout commit at {checkout}: {exc}",
        )
    if commit != PINNED_COMMIT:
        return _RuntimeProbe(
            False,
            checkout,
            python,
            commit=commit,
            blocker=f"tau2 checkout is {commit}; expected pinned commit {PINNED_COMMIT}",
        )
    return _RuntimeProbe(True, checkout, python, commit=commit)


def runtime_capability() -> AdapterCapabilities:
    probe = probe_runtime()
    return AdapterCapabilities(
        benchmark="tau2_bench",
        installed=probe.ready,
        synthetic=False,
        supports_message_history_v3=True,
        supports_native_reasoning=True,
        supports_frozen_first_turn=True,
        official_grader=True,
        pt_supported=True,
        hook="cotmem.pro.brokers.tau2:make_adapter",
        blocker=probe.blocker,
        details={
            "builtin": True,
            "checkout": str(probe.checkout),
            "upstream_commit": probe.commit or PINNED_COMMIT,
            "python": probe.python,
            "requires_isolated_python_3_12": True,
            "same_model_for_agent_and_user_sim": True,
        },
    )


def make_adapter(*, benchmark: str, task_ids: Sequence[str], context=None):
    if benchmark != "tau2_bench":
        raise ValueError(f"tau2 broker cannot run {benchmark}")
    return Tau2ProAdapter(task_ids=task_ids, context=dict(context or {}))


def _load_upstream(checkout: Path) -> dict[str, Any]:
    src = (checkout / "src").resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        import tau2  # type: ignore
        from tau2.agent.llm_agent import LLMAgent  # type: ignore
        from tau2.data_model.message import (  # type: ignore
            AssistantMessage,
            MultiToolMessage,
            SystemMessage,
            ToolCall,
            ToolMessage,
            UserMessage,
        )
        from tau2.data_model.simulation import TextRunConfig  # type: ignore
        from tau2.data_model.simulation import NLAssertionCheck  # type: ignore
        from tau2.evaluator.evaluator_nl_assertions import (  # type: ignore
            NLAssertionsEvaluator,
        )
        from tau2.metrics.agent_metrics import is_successful  # type: ignore
        from tau2.registry import registry  # type: ignore
        from tau2.runner import get_tasks, run_single_task  # type: ignore
        from tau2.runner.build import build_text_orchestrator  # type: ignore
        from tau2.user.user_simulator import UserSimulator  # type: ignore
        from tau2.utils.utils import get_now  # type: ignore
    except Exception as exc:
        raise AdapterBlocked(
            "tau2 dependencies are not importable in the isolated worker; rerun benchmark setup: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    module_path = Path(tau2.__file__).resolve()
    try:
        module_path.relative_to(src)
    except ValueError as exc:
        raise AdapterBlocked(
            f"imported tau2 from {module_path}, outside pinned checkout {src}"
        ) from exc
    return {
        "LLMAgent": LLMAgent,
        "UserSimulator": UserSimulator,
        "AssistantMessage": AssistantMessage,
        "UserMessage": UserMessage,
        "ToolMessage": ToolMessage,
        "MultiToolMessage": MultiToolMessage,
        "SystemMessage": SystemMessage,
        "ToolCall": ToolCall,
        "TextRunConfig": TextRunConfig,
        "NLAssertionCheck": NLAssertionCheck,
        "NLAssertionsEvaluator": NLAssertionsEvaluator,
        "registry": registry,
        "get_tasks": get_tasks,
        "run_single_task": run_single_task,
        "build_text_orchestrator": build_text_orchestrator,
        "is_successful": is_successful,
        "get_now": get_now,
    }


def _participant_classes(
    mods: Mapping[str, Any],
    *,
    agent_client: ResearchModelClient,
    user_client: ResearchModelClient,
    engine: Optional[CompressionEngine],
    replay_user_messages: Sequence[Mapping[str, Any]],
    replay_capture: Optional[list[dict[str, Any]]],
    agent_records: list[dict[str, Any]],
    seed: int,
):
    assistant_cls = mods["AssistantMessage"]
    user_message_cls = mods["UserMessage"]
    tool_call_cls = mods["ToolCall"]
    multi_tool_cls = mods["MultiToolMessage"]
    llm_agent_cls = mods["LLMAgent"]
    user_simulator_cls = mods["UserSimulator"]
    replay_queue = [copy.deepcopy(dict(row)) for row in replay_user_messages]

    class BrokerAgent(llm_agent_cls):
        def __init__(self, tools, domain_policy):
            super().__init__(
                tools=tools,
                domain_policy=domain_policy,
                llm=MODEL_ALIAS,
                llm_args={},
            )

        def get_init_state(self, message_history=None):
            messages = [_agent_history_message(msg) for msg in (message_history or [])]
            return _AgentState(messages=[row for row in messages if row is not None])

        def generate_next_message(self, message, state):
            if isinstance(message, multi_tool_cls):
                state.messages.extend(_tool_message_to_chat(item) for item in message.tool_messages)
            else:
                converted = _agent_input_message(message)
                if converted is not None:
                    state.messages.append(converted)
            prompt_messages = [
                {"role": "system", "content": self.system_prompt},
                *copy.deepcopy(state.messages),
            ]
            prompt_has_reasoning = any(
                row.get("role") == "assistant" and bool(row.get("reasoning_content"))
                for row in prompt_messages
            )
            response = agent_client.chat(
                prompt_messages,
                actor="agent",
                turn_index=state.turn_index,
                seed=seed + state.turn_index,
                think=True,
                freeze_first_turn=state.turn_index == 0,
                tools=[tool.openai_schema for tool in self.tools],
            )
            upstream, chat = _assistant_from_response(
                response,
                assistant_cls=assistant_cls,
                tool_call_cls=tool_call_cls,
            )
            agent_records.append(
                {
                    "turn_index": state.turn_index,
                    "request_hash": str(response.get("request_hash") or ""),
                    "replayed": bool(response.get("replayed")),
                    "prompt_has_reasoning": prompt_has_reasoning,
                    "reasoning_present": bool(response.get("reasoning")),
                    "content": str(response.get("content") or ""),
                    "reasoning_sha256": _text_digest(str(response.get("reasoning") or "")),
                }
            )
            if engine is not None:
                state.messages.extend(memory_messages([chat], engine=engine))
            else:
                state.messages.append(chat)
            state.turn_index += 1
            return upstream, state

    class BrokerUser(user_simulator_cls):
        def __init__(self, llm, instructions=None, tools=None, llm_args=None, persona_config=None):
            super().__init__(
                llm=llm or MODEL_ALIAS,
                instructions=instructions,
                tools=tools,
                llm_args=llm_args or {},
                persona_config=persona_config,
            )
            self._replay = copy.deepcopy(replay_queue)

        def get_init_state(self, message_history=None):
            messages = [_user_history_message(msg) for msg in (message_history or [])]
            return _UserState(messages=[row for row in messages if row is not None])

        def generate_next_message(self, message, state):
            if isinstance(message, multi_tool_cls):
                state.messages.extend(_tool_message_to_chat(item) for item in message.tool_messages)
            else:
                converted = _user_input_message(message)
                if converted is not None:
                    state.messages.append(converted)
            if self._replay:
                stored = self._replay.pop(0)
                upstream = _user_message_from_dict(
                    stored,
                    user_message_cls=user_message_cls,
                    tool_call_cls=tool_call_cls,
                )
                chat = _participant_message_to_chat(upstream, role="assistant")
            else:
                response = user_client.chat(
                    [
                        {"role": "system", "content": self.system_prompt},
                        *copy.deepcopy(state.messages),
                    ],
                    actor="user_sim",
                    turn_index=state.call_index,
                    seed=seed + 100_000 + state.call_index,
                    think=True,
                    freeze_first_turn=False,
                    tools=[tool.openai_schema for tool in (self.tools or [])] or None,
                )
                upstream, chat = _user_from_response(
                    response,
                    user_message_cls=user_message_cls,
                    tool_call_cls=tool_call_cls,
                )
                if replay_capture is not None:
                    replay_capture.append(upstream.model_dump(mode="json"))
            state.messages.append(chat)
            state.call_index += 1
            return upstream, state

    return BrokerAgent, BrokerUser


def _install_nl_assertion_broker(
    mods: Mapping[str, Any],
    *,
    task: Any,
    client: ResearchModelClient,
    seed: int,
):
    """Route τ²'s optional LLM judge through the same serialized Qwen broker."""

    criteria = getattr(task, "evaluation_criteria", None)
    reward_basis = {
        _enum_text(item).upper()
        for item in (getattr(criteria, "reward_basis", None) or ())
    }
    evaluator = mods.get("NLAssertionsEvaluator")
    check_cls = mods.get("NLAssertionCheck")
    if "NL_ASSERTION" not in reward_basis:
        return lambda: None
    if evaluator is None or check_cls is None:
        raise AdapterBlocked("tau2 NL-assertion evaluator is not importable")

    original = evaluator.__dict__["evaluate_nl_assertions"]

    def evaluate(_cls, trajectory, nl_assertions):
        assertions = [str(value) for value in nl_assertions]
        trajectory_text = "\n".join(
            f"{getattr(message, 'role', '')}: {getattr(message, 'content', '')}"
            for message in trajectory
        )
        schema = {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "expectedOutcome": {"type": "string"},
                            "reasoning": {"type": "string"},
                            "metExpectation": {"type": "boolean"},
                        },
                        "required": ["expectedOutcome", "reasoning", "metExpectation"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["results"],
            "additionalProperties": False,
        }
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Evaluá cada expectativa contra la conversación. Devolvé exactamente "
                        "un resultado por expectativa, copiando expectedOutcome literalmente."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "conversation": trajectory_text,
                            "expectedOutcomes": assertions,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            actor="judge",
            turn_index=len(client.calls),
            seed=seed + 200_000 + len(client.calls),
            temperature=0.0,
            max_tokens=min(2048, client.settings.max_tokens),
            think=False,
            freeze_first_turn=False,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "tau2_nl_assertions",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
        try:
            payload = json.loads(str(response.get("content") or ""))
        except json.JSONDecodeError as exc:
            raise AdapterBlocked("tau2 NL judge returned invalid JSON") from exc
        rows = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(rows, list):
            raise AdapterBlocked("tau2 NL judge omitted results")
        indexed: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise AdapterBlocked("tau2 NL judge returned a malformed result")
            expected = str(row.get("expectedOutcome") or "")
            if expected in indexed:
                raise AdapterBlocked("tau2 NL judge duplicated an expectedOutcome")
            indexed[expected] = row
        if set(indexed) != set(assertions):
            raise AdapterBlocked("tau2 NL judge changed or omitted expectedOutcome values")
        checks = []
        for assertion in assertions:
            row = indexed[assertion]
            met = row.get("metExpectation")
            reasoning = row.get("reasoning")
            if not isinstance(met, bool) or not isinstance(reasoning, str):
                raise AdapterBlocked("tau2 NL judge returned invalid field types")
            checks.append(
                check_cls(
                    nl_assertion=assertion,
                    met=met,
                    justification=reasoning,
                )
            )
        return checks

    evaluator.evaluate_nl_assertions = classmethod(evaluate)

    def restore() -> None:
        evaluator.evaluate_nl_assertions = original

    return restore


def _assistant_from_response(response, *, assistant_cls, tool_call_cls):
    calls = _tool_calls(response, requestor="assistant", tool_call_cls=tool_call_cls)
    content = None if calls else str(response.get("content") or "").strip()
    if not calls and not content:
        raise AdapterBlocked("tau2 agent returned neither visible content nor a tool call")
    usage = dict(response.get("logical_usage") or {})
    message = assistant_cls(
        role="assistant",
        content=content,
        tool_calls=calls or None,
        usage=usage,
        raw_data={
            "reasoning_content": str(response.get("reasoning") or ""),
            "request_hash": response.get("request_hash"),
            "replayed": bool(response.get("replayed")),
        },
        generation_time_seconds=float(response.get("latency_ms") or 0.0) / 1000.0,
    )
    chat = _participant_message_to_chat(message, role="assistant")
    reasoning = str(response.get("reasoning") or "")
    if reasoning:
        chat["reasoning_content"] = reasoning
    return message, chat


def _user_from_response(response, *, user_message_cls, tool_call_cls):
    calls = _tool_calls(response, requestor="user", tool_call_cls=tool_call_cls)
    content = None if calls else str(response.get("content") or "").strip()
    if not calls and not content:
        raise AdapterBlocked("tau2 user simulator returned neither content nor a tool call")
    usage = dict(response.get("logical_usage") or {})
    message = user_message_cls(
        role="user",
        content=content,
        tool_calls=calls or None,
        usage=usage,
        raw_data={
            "reasoning_content": str(response.get("reasoning") or ""),
            "request_hash": response.get("request_hash"),
        },
        generation_time_seconds=float(response.get("latency_ms") or 0.0) / 1000.0,
    )
    return message, _participant_message_to_chat(message, role="assistant")


def _tool_calls(response, *, requestor: str, tool_call_cls) -> list[Any]:
    out = []
    for index, row in enumerate(response.get("tool_calls") or []):
        function = dict(row.get("function") or {})
        name = str(function.get("name") or row.get("name") or "")
        arguments = function.get("arguments", row.get("arguments") or {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise AdapterBlocked(f"tau2 model returned invalid tool JSON: {arguments!r}") from exc
        if not name or not isinstance(arguments, Mapping):
            raise AdapterBlocked("tau2 model returned a malformed native tool call")
        out.append(
            tool_call_cls(
                id=str(row.get("id") or f"{requestor}_call_{index}"),
                name=name,
                arguments=dict(arguments),
                requestor=requestor,
            )
        )
    return out


def _participant_message_to_chat(message, *, role: str) -> dict[str, Any]:
    row: dict[str, Any] = {"role": role, "content": message.content}
    if getattr(message, "tool_calls", None):
        row["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, sort_keys=True),
                },
            }
            for call in message.tool_calls
        ]
    return row


def _tool_message_to_chat(message) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": str(message.id),
        "content": str(message.content or ""),
    }


def _agent_input_message(message) -> Optional[dict[str, Any]]:
    role = getattr(message, "role", "")
    if role == "user":
        return _participant_message_to_chat(message, role="user")
    if role == "tool":
        return _tool_message_to_chat(message)
    return None


def _user_input_message(message) -> Optional[dict[str, Any]]:
    role = getattr(message, "role", "")
    if role == "assistant" and not getattr(message, "tool_calls", None):
        return _participant_message_to_chat(message, role="user")
    if role == "tool":
        return _tool_message_to_chat(message)
    return None


def _agent_history_message(message) -> Optional[dict[str, Any]]:
    role = getattr(message, "role", "")
    if role == "assistant":
        return _participant_message_to_chat(message, role="assistant")
    return _agent_input_message(message)


def _user_history_message(message) -> Optional[dict[str, Any]]:
    role = getattr(message, "role", "")
    if role == "user":
        return _participant_message_to_chat(message, role="assistant")
    if role == "assistant" and not getattr(message, "tool_calls", None):
        return _participant_message_to_chat(message, role="user")
    if role == "tool" and getattr(message, "requestor", "") == "user":
        return _tool_message_to_chat(message)
    return None


def _user_message_from_dict(data, *, user_message_cls, tool_call_cls):
    calls = []
    for row in data.get("tool_calls") or []:
        calls.append(
            tool_call_cls(
                id=str(row.get("id") or ""),
                name=str(row.get("name") or ""),
                arguments=dict(row.get("arguments") or {}),
                requestor="user",
            )
        )
    return user_message_cls(
        role="user",
        content=data.get("content"),
        tool_calls=calls or None,
        usage=dict(data.get("usage") or {}),
        raw_data=dict(data.get("raw_data") or {}),
        generation_time_seconds=data.get("generation_time_seconds"),
    )


def _simulation_turns(simulation) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    messages = list(getattr(simulation, "messages", None) or [])
    for index, message in enumerate(messages):
        role = str(getattr(message, "role", "") or "")
        raw_data = dict(getattr(message, "raw_data", None) or {})
        tool_calls = getattr(message, "tool_calls", None) or []
        usage = dict(getattr(message, "usage", None) or {})
        if role == "tool":
            action_type = "tool_result"
        elif tool_calls:
            action_type = "tool_call"
        else:
            action_type = "message"
        turns.append(
            {
                "turn_idx": index,
                "role": role,
                "action_type": action_type,
                "content": str(getattr(message, "content", "") or ""),
                "reasoning": str(raw_data.get("reasoning_content") or ""),
                "tool_calls": [
                    {
                        "id": str(call.id),
                        "name": str(call.name),
                        "arguments": dict(call.arguments),
                        "requestor": str(call.requestor),
                    }
                    for call in tool_calls
                ],
                "tool_call_id": str(getattr(message, "id", "") or ""),
                "tool_error": bool(getattr(message, "error", False)),
                "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "completion_tokens": int(
                    usage.get("completion_tokens") or usage.get("output_tokens") or 0
                ),
                "raw_data": raw_data,
            }
        )
    return turns


def _invalid_action_count(simulation) -> int:
    messages = list(getattr(simulation, "messages", None) or [])
    return sum(
        1
        for message in messages
        if getattr(message, "role", "") == "tool" and bool(getattr(message, "error", False))
    )


def _plain_task_id(task_id: str) -> str:
    value = str(task_id)
    if value.startswith("tau2/"):
        value = value.rsplit("/", 1)[-1]
    return value


def _expects_reasoning(strategy: str) -> bool:
    return strategy not in {"answer_only", "discard"}


def _model_id(context: Mapping[str, Any]) -> str:
    model = dict(dict(context.get("manifest") or {}).get("model") or {})
    return str(model.get("model_id") or model.get("id") or MODEL_ALIAS)


def _text_digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_frozen_group(path: Path, data: Mapping[str, Any]) -> None:
    payload = copy.deepcopy(dict(data))
    payload["payload_sha256"] = _text_digest(_stable_json(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        existing = _load_frozen_group(path)
        if existing != payload:
            raise AdapterBlocked(f"tau2 paired group already exists with different data: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(_stable_json(payload) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_frozen_group(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterBlocked(f"cannot read frozen tau2 paired group {path}: {exc}") from exc
    if not isinstance(data, dict) or int(data.get("schema_version") or 0) != 1:
        raise AdapterBlocked(f"invalid frozen tau2 paired-group schema at {path}")
    expected = str(data.get("payload_sha256") or "")
    unsigned = {key: value for key, value in data.items() if key != "payload_sha256"}
    actual = _text_digest(_stable_json(unsigned))
    if not expected or expected != actual:
        raise AdapterBlocked(f"frozen tau2 paired-group digest mismatch at {path}")
    return data


def _validate_frozen_group(data: Mapping[str, Any], *, cell: ExperimentCell) -> None:
    expected = {
        "run_id": cell.run_id,
        "group_id": cell.group_id,
        "benchmark": cell.benchmark,
        "task_id": cell.task_id,
        "seed": cell.seed,
        "upstream_commit": PINNED_COMMIT,
    }
    mismatches = {
        key: {"expected": value, "found": data.get(key)}
        for key, value in expected.items()
        if data.get(key) != value
    }
    if mismatches:
        raise AdapterBlocked(f"frozen tau2 paired group does not match cell: {mismatches}")
    payload = data.get("payload")
    if not isinstance(payload, Mapping):
        raise AdapterBlocked("frozen tau2 paired group is missing payload")
    if not data.get("first_turn_trace_hash"):
        raise AdapterBlocked("frozen tau2 paired group is missing first-turn hash")


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    return str(value)


def _enum_text(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "")
