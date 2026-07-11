"""Verified JSONL broker bridge for benchmark-specific Python environments.

The control plane cannot import four mutually incompatible benchmark stacks in
one interpreter.  Each factory below points to a benchmark-owned broker command
through an environment variable.  The broker must prove the Pro capabilities
at handshake time and returns native :class:`CellResult` rows.  Legacy runners
that only support ``visible_history/preserve_thinking`` fail this handshake.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import asdict
from typing import Any, Callable, Mapping, Optional, Sequence

from .adapters import AdapterBlocked, AdapterCapabilities, PreparedGroup
from .schema import CellResult, ExperimentCell


ENV_BY_BENCHMARK = {
    "mtr_bench": "COTMEM_PRO_MTR_BROKER",
    "tool_sandbox_official": "COTMEM_PRO_TOOL_SANDBOX_OFFICIAL_BROKER",
    "terminal_bench": "COTMEM_PRO_TERMINAL_BENCH_BROKER",
}


class JsonlBrokerAdapter:
    def __init__(self, *, benchmark: str, task_ids: Sequence[str], command: Sequence[str]):
        self.benchmark = benchmark
        self._task_ids = tuple(task_ids)
        self.command = tuple(command)
        if not self.command:
            raise AdapterBlocked("Empty benchmark broker command")
        response = self._single_request(
            {"type": "capabilities", "benchmark": benchmark, "protocol_version": 2}
        )
        payload = dict(response.get("payload") or response.get("capabilities") or {})
        self.capabilities = AdapterCapabilities(
            benchmark=benchmark,
            installed=bool(payload.get("installed", True)),
            synthetic=bool(payload.get("synthetic", False)),
            supports_message_history_v3=bool(payload.get("supports_message_history_v3", False)),
            supports_native_reasoning=bool(payload.get("supports_native_reasoning", False)),
            supports_frozen_first_turn=bool(payload.get("supports_frozen_first_turn", False)),
            official_grader=bool(payload.get("official_grader", False)),
            pt_supported=bool(payload.get("pt_supported", False)),
            hook=" ".join(self.command),
            blocker=str(payload.get("blocker") or ""),
            details=dict(payload.get("details") or {}),
        )
        if not self.capabilities.pro_ready:
            raise AdapterBlocked(
                self.capabilities.blocker
                or f"{benchmark} broker did not prove the complete Pro capability contract"
            )

    def list_tasks(self) -> Sequence[str]:
        return self._task_ids

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup:
        response = self._single_request(
            {
                "type": "prepare_group",
                "protocol_version": 2,
                "cell": cell.to_dict(),
            }
        )
        payload = dict(response.get("payload") or {})
        prepared = PreparedGroup(
            group_id=str(payload.get("group_id") or cell.group_id),
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=str(payload.get("first_turn_trace_hash") or ""),
            payload=dict(payload.get("prepared") or {}),
        )
        if not prepared.first_turn_trace_hash:
            raise AdapterBlocked("Broker did not freeze and hash the first turn")
        return prepared

    def run_cell(
        self,
        cell: ExperimentCell,
        prepared: PreparedGroup,
        *,
        emit: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    ) -> CellResult:
        request = {
            "type": "run_cell",
            "protocol_version": 2,
            "message_history_protocol": "message_history_v3",
            "cell": cell.to_dict(),
            "prepared_group": asdict(prepared),
        }
        process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert process.stdin is not None
        assert process.stdout is not None
        process.stdin.write(json.dumps(request, sort_keys=True) + "\n")
        process.stdin.close()
        final: Optional[Mapping[str, Any]] = None
        for line in process.stdout:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                process.kill()
                raise AdapterBlocked(f"Broker wrote non-JSON stdout: {line[:200]!r}") from exc
            event_type = str(event.get("type") or "")
            if event_type == "cell_result":
                final = event.get("result") or (event.get("payload") or {}).get("result")
            elif emit and event_type in {
                "turn_completed",
                "model_call_completed",
                "warning",
                "log",
            }:
                emit(event_type, dict(event.get("payload") or {}))
        stderr = process.stderr.read() if process.stderr is not None else ""
        return_code = process.wait(timeout=_timeout_seconds())
        if return_code != 0:
            raise AdapterBlocked(f"Broker exited {return_code}: {stderr[-2000:]}")
        if not isinstance(final, Mapping):
            raise AdapterBlocked("Broker ended without a cell_result")
        result = CellResult.from_dict(final)
        if result.cell_id != cell.cell_id:
            raise AdapterBlocked("Broker returned a result for a different cell")
        if result.fidelity.first_turn_trace_hash != prepared.first_turn_trace_hash:
            raise AdapterBlocked("Broker result first-turn hash differs from frozen group")
        return result

    def _single_request(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            completed = subprocess.run(
                self.command,
                input=json.dumps(request, sort_keys=True) + "\n",
                text=True,
                capture_output=True,
                timeout=min(120, _timeout_seconds()),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdapterBlocked(f"Benchmark broker unavailable: {exc}") from exc
        if completed.returncode != 0:
            raise AdapterBlocked(
                f"Benchmark broker exited {completed.returncode}: {completed.stderr[-2000:]}"
            )
        rows = [line for line in completed.stdout.splitlines() if line.strip()]
        if not rows:
            raise AdapterBlocked("Benchmark broker returned no JSON")
        try:
            response = json.loads(rows[-1])
        except json.JSONDecodeError as exc:
            raise AdapterBlocked("Benchmark broker final line is not JSON") from exc
        if not isinstance(response, Mapping):
            raise AdapterBlocked("Benchmark broker response must be an object")
        return response


def make_mtr_adapter(*, benchmark: str, task_ids: Sequence[str]):
    return _from_env(benchmark, task_ids)


def make_toolsandbox_adapter(*, benchmark: str, task_ids: Sequence[str]):
    return _from_env(benchmark, task_ids)


def make_tau2_adapter(
    *,
    benchmark: str,
    task_ids: Sequence[str],
    context: Optional[Mapping[str, Any]] = None,
):
    """Use the built-in verified tau2 broker; no shell command is required."""

    from .brokers.tau2 import make_adapter

    return make_adapter(
        benchmark=benchmark,
        task_ids=task_ids,
        context=dict(context or {}),
    )


def make_terminal_adapter(
    *,
    benchmark: str,
    task_ids: Sequence[str],
    context: Optional[Mapping[str, Any]] = None,
):
    """Compatibility factory for the built-in official import-hook adapter."""

    from .brokers.terminal import make_adapter

    return make_adapter(
        benchmark=benchmark,
        task_ids=task_ids,
        context=dict(context or {}),
    )


def _from_env(benchmark: str, task_ids: Sequence[str]) -> JsonlBrokerAdapter:
    env_name = ENV_BY_BENCHMARK.get(benchmark)
    if not env_name:
        raise AdapterBlocked(f"No broker contract for {benchmark}")
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        legacy = {
            "mtr_bench": "cotmem.preserve_thinking:run_preserve_mtr",
            "tool_sandbox_official": "cotmem.agentic.adapters.tool_sandbox_official:run_tool_sandbox_official_agentic",
            "tau2_bench": "cotmem.agentic.adapters.tau2_bench:run_tau2_agentic",
            "terminal_bench": "cotmem.agentic.adapters.terminal_bench:run_terminal_bench_agentic",
        }.get(benchmark, "")
        raise AdapterBlocked(
            f"{env_name} is not configured. Legacy hook {legacy or 'none'} does not satisfy message_history_v3."
        )
    return JsonlBrokerAdapter(benchmark=benchmark, task_ids=task_ids, command=shlex.split(raw))


def _timeout_seconds() -> int:
    try:
        return max(1, int(os.environ.get("COTMEM_PRO_BROKER_TIMEOUT_SECONDS", "7200")))
    except ValueError:
        return 7200
