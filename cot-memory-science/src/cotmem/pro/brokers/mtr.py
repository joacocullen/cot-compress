"""Built-in real MTR broker using the control-plane model endpoint."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ...tasks.mtr_bench import (
    MTR_ACTION_ONLY_SUFFIX,
    _extract_mtr_action,
    load_mtr_bench,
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


SYSTEM_PROMPT = (
    "You are running MTR-Bench. Think privately if useful. Return exactly one concrete "
    "MTR action line in the format required by the task and no extra visible prose."
)
FIXTURE_PATH = Path(__file__).resolve().parents[4] / "data" / "mtr_bench" / "fixture" / "mtr_fixture.jsonl"


class FixtureBitQueryEnv:
    """Schema-compatible smoke loop; diagnostic, never labeled official."""

    def __init__(self, question: Mapping[str, Any]):
        self.question = dict(question)
        self.task_id = str(self.question["question_id"])
        self.reference_answer = str(self.question.get("answer") or "")
        self.hidden = [int(char) for char in self.reference_answer if char.isdigit()]
        self._queries = 0

    def initial(self, *, seed: Optional[int] = None) -> str:
        del seed
        self._queries = 0
        return str(self.question["prompt"]) + MTR_ACTION_ONLY_SUFFIX

    def step(self, action: str):
        answer = re.match(r"(?i)^My\s+Answer\s*:\s*(.*)$", action.strip())
        if answer:
            guess = "".join(re.findall(r"\d", answer.group(1)))
            correct = guess == "".join(str(value) for value in self.hidden)
            return ("Correct." if correct else "Incorrect final answer.", True, correct)
        query = re.match(
            r"(?i)^My\s+Query\s*:\s*(AND|OR|XOR)\s+(\d+)\s+(\d+)\s*$",
            action.strip(),
        )
        if not query:
            return "Invalid MTR action.", True, False
        operation, left_raw, right_raw = query.groups()
        left, right = int(left_raw) - 1, int(right_raw) - 1
        if left not in range(len(self.hidden)) or right not in range(len(self.hidden)):
            return "Invalid query indices.", True, False
        a, b = self.hidden[left], self.hidden[right]
        value = {"AND": a & b, "OR": a | b, "XOR": a ^ b}[operation.upper()]
        self._queries += 1
        return f"Environment feedback: {operation.upper()}({left + 1},{right + 1}) = {value}", False, None


class MTRProAdapter:
    def __init__(self, *, task_ids: Sequence[str], context: Mapping[str, Any]):
        self._task_ids = tuple(task_ids)
        self.context = dict(context)
        self.settings = GenerationSettings.from_context(context)
        self.strategy_spec = dict(dict(context.get("cell") or {}).get("strategy") or {})
        self.base_url = broker_url_from_context(context)
        self.capabilities = AdapterCapabilities(
            benchmark="mtr_bench",
            installed=True,
            synthetic=False,
            supports_message_history_v3=True,
            supports_native_reasoning=True,
            supports_frozen_first_turn=True,
            official_grader=True,
            pt_supported=True,
            hook="cotmem.pro.brokers.mtr:make_adapter",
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
        env, fixture = self._load_env(cell.task_id)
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
            raise RuntimeError("model broker did not return request_hash for frozen turn 0")
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=request_hash,
            payload={
                "first_response": response,
                "first_call": asdict(client.calls[-1]),
                "initial_prompt": initial,
                "actual_task_id": env.task_id,
                "fixture_mode": fixture,
                "template_canary": canary,
            },
        )

    def run_cell(self, cell, prepared, *, emit=None) -> CellResult:
        env, fixture = self._load_env(cell.task_id)
        initial = env.initial(seed=cell.seed)
        if initial != prepared.payload.get("initial_prompt"):
            raise RuntimeError("MTR initial prompt changed after the group was frozen")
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
        turns: list[dict[str, Any]] = []
        first_response = dict(prepared.payload["first_response"])
        response = first_response
        success: Optional[bool] = None
        invalid_count = 0
        repeated_count = 0
        seen_actions: set[str] = set()
        reasoning_opportunities = 0
        reasoning_observed = 0
        reasoning_leak = False
        error: Optional[Exception] = None
        started = time.perf_counter()
        for turn_index in range(self.settings.max_turns):
            if turn_index > 0:
                has_reasoning = any(
                    message.get("role") == "assistant" and message.get("reasoning_content")
                    for message in messages
                )
                expected = _expects_reasoning(cell.strategy)
                reasoning_opportunities += 1
                reasoning_observed += int(bool(has_reasoning) == expected)
                if not expected and has_reasoning:
                    reasoning_leak = True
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
            action = _extract_mtr_action(content)
            feedback, done, correct = env.step(action)
            invalid = not bool(action) or (done and correct is False and "invalid" in str(feedback).lower())
            repeated = action in seen_actions
            seen_actions.add(action)
            invalid_count += int(invalid)
            repeated_count += int(repeated)
            turn = {
                "turn_idx": turn_index,
                "action_type": _action_type(action),
                "action": action,
                "reasoning": reasoning,
                "visible_content": content,
                "feedback": feedback,
                "correct": correct,
                "invalid_action": invalid,
                "repeated_action": repeated,
                "terminal_reason": "success" if done and correct else ("invalid_action" if invalid else ("stopped_without_success" if done else "not_terminal")),
            }
            turns.append(turn)
            if emit:
                emit("turn_completed", {key: value for key, value in turn.items() if key != "reasoning"})
            if done:
                success = bool(correct)
                break
            raw_assistant = {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            }
            try:
                messages.extend(memory_messages([raw_assistant], engine=engine))
            except Exception as exc:
                error = exc
                break
            messages.append({"role": "user", "content": str(feedback)})
        if success is None and error is None:
            success = False
        first_call = ModelCallStat.from_dict(dict(prepared.payload["first_call"]))
        calls = (first_call, *client.calls)
        expected_reasoning = _expects_reasoning(cell.strategy)
        observed = (
            reasoning_observed == reasoning_opportunities
            if reasoning_opportunities
            else (expected_reasoning == bool(first_response.get("reasoning")))
        )
        fidelity = FidelityCheck(
            template_verified=bool(prepared.payload.get("template_canary", {}).get("ok")),
            first_turn_match=True,
            reasoning_leak=reasoning_leak,
            expected_reasoning=expected_reasoning,
            observed_reasoning=observed if expected_reasoning else False,
            first_turn_trace_hash=prepared.first_turn_trace_hash,
            blocker=str(error or ""),
        )
        score = 1.0 if success else 0.0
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
            score=None if error else score,
            official_score=(None if fixture or error else score),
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
                "fixture_mode": fixture,
                "scientific_evidence": not fixture,
                "actual_task_id": prepared.payload.get("actual_task_id"),
                "grader": "fixture_reference" if fixture else "official_mtr_handler",
                "first_turn_replayed": bool(first_response.get("replayed")),
                "template_gate_source": "control_plane_real_run_preflight",
            },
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

    def _load_env(self, task_id: str):
        runtime = runtime_benchmark_path("mtr_bench")
        if runtime.exists() and (runtime / "game_handlers.py").exists():
            category = "information_query" if task_id.startswith("information_query:") else None
            envs = load_mtr_bench(path=str(runtime), categories=category)
            envs = sorted(envs, key=lambda item: item.task_id)
            if task_id.startswith("information_query:"):
                index = max(0, int(task_id.rsplit(":", 1)[1]) - 1)
                if index >= len(envs):
                    raise KeyError(f"MTR alias {task_id} exceeds installed category size")
                return envs[index], False
            for env in envs:
                qid = str(getattr(env, "question", {}).get("question_id") or "")
                if task_id in {env.task_id, qid}:
                    return env, False
            raise KeyError(f"MTR task {task_id!r} not found in pinned checkout")
        rows = [json.loads(line) for line in FIXTURE_PATH.read_text().splitlines() if line.strip()]
        for row in rows:
            if str(row.get("question_id")) == task_id:
                if str(row.get("title")) != "BitQuery":
                    raise RuntimeError(f"Fixture task {task_id} has no built-in smoke handler")
                return FixtureBitQueryEnv(row), True
        raise FileNotFoundError(
            f"MTR pinned checkout is absent and {task_id!r} is not a supported fixture"
        )


def make_adapter(*, benchmark: str, task_ids: Sequence[str], context=None):
    if benchmark != "mtr_bench":
        raise ValueError(f"MTR broker cannot run {benchmark}")
    return MTRProAdapter(task_ids=task_ids, context=dict(context or {}))


def _expects_reasoning(strategy: str) -> bool:
    return strategy not in {"answer_only", "discard"}


def _action_type(action: str) -> str:
    match = re.match(r"(?i)^My\s+(Query|Answer|Choice|Guess|Move|Operation)\s*:", action or "")
    return match.group(1).lower() if match else "invalid"
