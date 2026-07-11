"""Built-in real adapter for the pinned official Terminal-Bench harness.

One cell launches one official ``tb run`` subprocess with Docker and the custom
agent from :mod:`cotmem.pro.brokers.terminal_agent`.  The official pytest
parser remains the sole task grader; the adapter only validates provenance,
memory fidelity and converts the resulting artifacts to ``CellResult``.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import yaml

from ..adapters import AdapterBlocked, AdapterCapabilities, PreparedGroup
from ..schema import CellResult, ExperimentCell, FidelityCheck, ModelCallStat
from .common import (
    GenerationSettings,
    broker_url_from_context,
    runtime_benchmark_path,
    verify_template_canary,
)
from .terminal_agent import (
    AGENT_IMPORT_PATH,
    HOOK_CONTRACT_VERSION,
    expected_first_request_hash,
)


PINNED_COMMIT = "1a6ffa9674b571da0ed040c470cb40c4d85f9b9b"
BENCHMARK_ID = "terminal_bench"


@dataclass(frozen=True)
class ProcessOutcome:
    returncode: int
    timed_out: bool
    wall_time_ms: float
    cleanup_verified: bool
    cleanup_message: str = ""


def runtime_capability(
    context: Optional[Mapping[str, Any]] = None,
    *,
    python_executable: Optional[str] = None,
) -> AdapterCapabilities:
    """Probe the checkout, exact commit, Docker daemon and official import hook."""

    context = dict(context or {})
    checkout = _checkout_from_context(context)
    python = python_executable or str(
        context.get("python_executable") or sys.executable
    )
    details: dict[str, Any] = {
        "builtin": True,
        "checkout": str(checkout),
        "required_commit": PINNED_COMMIT,
        "python": python,
        "agent_import_path": AGENT_IMPORT_PATH,
        "hook_contract_version": HOOK_CONTRACT_VERSION,
        "message_history_protocol": "message_history_v3",
        "reset_per_arm": "official_docker_compose_down",
    }
    blockers: list[str] = []
    checkout_ok = (
        checkout / "terminal_bench" / "agents" / "agent_factory.py"
    ).is_file()
    tasks_ok = (checkout / "original-tasks" / "hello-world" / "task.yaml").is_file()
    details["checkout_present"] = checkout_ok
    details["smoke_task_present"] = tasks_ok
    if not checkout_ok:
        blockers.append(f"pinned Terminal-Bench checkout is absent at {checkout}")
    if checkout_ok and not tasks_ok:
        blockers.append("official hello-world smoke task is absent from original-tasks")

    actual_commit = _git_head(checkout) if checkout_ok else ""
    details["actual_commit"] = actual_commit
    commit_ok = actual_commit == PINNED_COMMIT
    details["commit_verified"] = commit_ok
    if checkout_ok and not commit_ok:
        blockers.append(
            "Terminal-Bench checkout commit mismatch "
            f"({actual_commit or 'unknown'} != {PINNED_COMMIT})"
        )

    docker_ok, docker_detail = _docker_available()
    details["docker_available"] = docker_ok
    details["docker"] = docker_detail
    if not docker_ok:
        blockers.append("Docker daemon is unavailable: " + docker_detail)

    hook_ok = False
    hook_proof: dict[str, Any] = {}
    if checkout_ok and commit_ok:
        hook_ok, hook_proof = _verify_official_hook(checkout, python=python)
        if not hook_ok:
            blockers.append(
                "official --agent-import-path hook verification failed: "
                + str(hook_proof.get("error") or "unknown error")
            )
    details["custom_agent_hook_verified"] = hook_ok
    details["hook_proof"] = hook_proof

    installed = checkout_ok and tasks_ok
    blocker = "; ".join(blockers)
    return AdapterCapabilities(
        benchmark=BENCHMARK_ID,
        installed=installed,
        synthetic=False,
        supports_message_history_v3=hook_ok,
        supports_native_reasoning=hook_ok,
        supports_frozen_first_turn=hook_ok,
        official_grader=checkout_ok and tasks_ok and commit_ok,
        pt_supported=hook_ok,
        hook="cotmem.pro.brokers.terminal:make_adapter",
        blocker=blocker,
        details=details,
    )


class TerminalBenchProAdapter:
    def __init__(self, *, task_ids: Sequence[str], context: Mapping[str, Any]):
        self._task_ids = tuple(task_ids)
        self.context = dict(context)
        self.settings = GenerationSettings.from_context(context)
        self.strategy_spec = dict(dict(context.get("cell") or {}).get("strategy") or {})
        self.base_url = broker_url_from_context(context)
        self.checkout = _checkout_from_context(context)
        self.python = str(context.get("python_executable") or sys.executable)
        self.capabilities = runtime_capability(context, python_executable=self.python)
        if not self.capabilities.pro_ready:
            raise AdapterBlocked(
                self.capabilities.blocker or "Terminal-Bench runtime is not ready"
            )
        missing = [
            task for task in self._task_ids if not self._task_path(task).is_dir()
        ]
        if missing:
            raise AdapterBlocked(
                "Terminal-Bench task IDs are absent: " + ", ".join(missing)
            )

    def list_tasks(self) -> Sequence[str]:
        return self._task_ids

    def prepare_group(self, cell: ExperimentCell) -> PreparedGroup:
        canary = verify_template_canary(self.context)
        instruction = self._load_instruction(cell.task_id)
        first_hash = expected_first_request_hash(
            instruction,
            seed=cell.seed,
            settings=self.settings,
        )
        return PreparedGroup(
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            seed=cell.seed,
            first_turn_trace_hash=first_hash,
            payload={
                "instruction_sha256": _sha256_text(instruction),
                "template_canary": canary,
                "expected_first_turn_hash": first_hash,
                "official_task_path": str(self._task_path(cell.task_id)),
            },
        )

    def run_cell(
        self,
        cell: ExperimentCell,
        prepared: PreparedGroup,
        *,
        emit: Optional[Callable[[str, Mapping[str, Any]], None]] = None,
    ) -> CellResult:
        if prepared.group_id != cell.group_id:
            raise AdapterBlocked(
                "prepared Terminal-Bench group does not match the cell"
            )
        instruction = self._load_instruction(cell.task_id)
        if _sha256_text(instruction) != prepared.payload.get("instruction_sha256"):
            raise AdapterBlocked(
                "Terminal-Bench instruction changed after the group was frozen"
            )

        cell_context = dict(self.context.get("cell") or {})
        artifact_root = Path(str(cell_context.get("artifact_dir") or ".")).resolve()
        work = artifact_root / "terminal_bench_official"
        work.mkdir(parents=True, exist_ok=True)
        trace_path = work / "cotcompress_agent_trace.json"
        spec_path = work / "cotcompress_agent_spec.json"
        tb_output = work / "tb_runs"
        run_id = _safe_run_id(cell.cell_id)
        strategy = dict(self.strategy_spec)
        strategy.setdefault("id", cell.strategy)
        _atomic_json(
            spec_path,
            {
                "schema_version": 1,
                "protocol": "message_history_v3",
                "run_id": cell.run_id,
                "cell_id": cell.cell_id,
                "group_id": cell.group_id,
                "task_id": cell.task_id,
                "strategy": strategy,
                "seed": cell.seed,
                "model_broker_url": self.base_url,
                "generation_settings": asdict(self.settings),
                "expected_first_turn_hash": prepared.first_turn_trace_hash,
                "trace_path": str(trace_path),
            },
        )
        command = self._command(
            cell=cell,
            run_id=run_id,
            output_path=tb_output,
            spec_path=spec_path,
        )
        if emit:
            emit(
                "log",
                {
                    "message": "Starting pinned official Terminal-Bench Docker cell",
                    "task_id": cell.task_id,
                    "run_id": run_id,
                    "agent_import_path": AGENT_IMPORT_PATH,
                },
            )
        outcome = _run_process(
            command,
            cwd=self.checkout,
            env=self._environment(spec_path),
            stdout_path=work / "terminal_bench.stdout.log",
            stderr_path=work / "terminal_bench.stderr.log",
            timeout_seconds=self._process_timeout_seconds(),
            cleanup=lambda: _cleanup_docker_cell(
                task_path=self._task_path(cell.task_id),
                task_id=cell.task_id,
                run_id=run_id,
            ),
        )

        results_path = tb_output / run_id / "results.json"
        official_row, result_error = _read_official_result(
            results_path, task_id=cell.task_id
        )
        trace, trace_error = _read_json_object(trace_path)
        error_parts = [part for part in (result_error, trace_error) if part]
        if outcome.timed_out:
            error_parts.append("Terminal-Bench subprocess timed out")
        elif outcome.returncode != 0:
            error_parts.append(f"Terminal-Bench subprocess exited {outcome.returncode}")
            stderr_tail = _tail_text(work / "terminal_bench.stderr.log")
            if stderr_tail:
                error_parts.append("stderr: " + stderr_tail)
        if not outcome.cleanup_verified:
            error_parts.append(
                "Docker cleanup could not be verified"
                + (f": {outcome.cleanup_message}" if outcome.cleanup_message else "")
            )

        first_hash = str(trace.get("first_turn_trace_hash") or "")
        first_match = bool(first_hash and first_hash == prepared.first_turn_trace_hash)
        expected_reasoning = cell.strategy not in {"answer_only", "discard"}
        observed_reasoning = bool(trace.get("reasoning_observed"))
        reasoning_leak = bool(trace.get("reasoning_leak"))
        pt_supported = bool(trace.get("pt_supported"))
        if not first_match:
            error_parts.append("first-turn trace hash differs from the frozen group")
        if bool(trace) and expected_reasoning != observed_reasoning:
            error_parts.append(
                "reasoning presence differs from message_history_v3 arm semantics"
            )
        if reasoning_leak:
            error_parts.append("reasoning leaked into answer_only/discard")
        if not pt_supported:
            error_parts.append(
                "custom agent did not prove pt_supported=true for this cell"
            )
        trace_error_text = str(trace.get("error") or "")
        if trace_error_text:
            error_parts.append(trace_error_text)
        if bool(trace.get("timeout")):
            error_parts.append(
                "custom agent exhausted max_turns before verified completion"
            )

        failure_mode = str(official_row.get("failure_mode") or "")
        if failure_mode not in {"", "unset", "none"}:
            error_parts.append(f"official harness failure_mode={failure_mode}")
        blocker = "; ".join(dict.fromkeys(error_parts))
        fidelity = FidelityCheck(
            template_verified=bool(
                dict(prepared.payload.get("template_canary") or {}).get("ok")
            ),
            first_turn_match=first_match,
            reasoning_leak=reasoning_leak,
            expected_reasoning=expected_reasoning,
            observed_reasoning=observed_reasoning,
            first_turn_trace_hash=first_hash,
            blocker=blocker,
        )
        status = "error" if blocker or not fidelity.passed else "ok"
        resolved_raw = official_row.get("is_resolved")
        resolved = resolved_raw if isinstance(resolved_raw, bool) else None
        score = float(resolved) if status == "ok" and resolved is not None else None
        calls = tuple(ModelCallStat.from_dict(row) for row in trace.get("calls") or ())
        turns = tuple(dict(row) for row in trace.get("turns") or ())
        for turn in turns:
            if emit:
                emit(
                    "turn_completed",
                    {
                        key: value
                        for key, value in turn.items()
                        if key not in {"reasoning", "terminal_output"}
                    },
                )
        result = CellResult(
            run_id=cell.run_id,
            cell_id=cell.cell_id,
            group_id=cell.group_id,
            benchmark=cell.benchmark,
            task_id=cell.task_id,
            strategy=cell.strategy,
            seed=cell.seed,
            status=status,
            fidelity=fidelity,
            success=resolved if status == "ok" else None,
            score=score,
            official_score=score,
            calls=calls,
            turns=turns,
            turn_count=len(turns),
            step_count=sum(len(turn.get("actions") or ()) for turn in turns),
            invalid_action_count=int(trace.get("invalid_action_count") or 0),
            repeated_action_count=int(trace.get("repeated_action_count") or 0),
            loop_detected=int(trace.get("repeated_action_count") or 0) >= 2,
            timeout=bool(outcome.timed_out or trace.get("timeout")),
            compression_calls=int(trace.get("compression_calls") or 0),
            compression_input_tokens=int(trace.get("compression_input_tokens") or 0),
            compression_output_tokens=int(trace.get("compression_output_tokens") or 0),
            compression_latency_ms=float(trace.get("compression_latency_ms") or 0.0),
            compression_fallback_count=int(
                trace.get("compression_fallback_count") or 0
            ),
            peak_context_tokens=max(
                (call.context_tokens or 0 for call in calls), default=0
            ),
            wall_time_ms=outcome.wall_time_ms,
            error_type=_error_type(outcome, blocker) if status != "ok" else "",
            error_message=blocker if status != "ok" else "",
            artifacts={
                "official_results": str(results_path),
                "official_run": str(tb_output / run_id),
                "agent_trace": str(trace_path),
                "stdout": str(work / "terminal_bench.stdout.log"),
                "stderr": str(work / "terminal_bench.stderr.log"),
            },
            metadata={
                "synthetic": False,
                "fixture_mode": False,
                "scientific_evidence": status == "ok",
                "official_grader": "terminal_bench_pytest_parser",
                "terminal_bench_commit": PINNED_COMMIT,
                "agent_import_path": AGENT_IMPORT_PATH,
                "custom_agent_hook_verified": bool(
                    self.capabilities.details.get("custom_agent_hook_verified")
                ),
                "pt_supported": pt_supported,
                "first_turn_replayed": bool(trace.get("first_turn_replayed")),
                "environment_reset_per_arm": True,
                "docker_cleanup_verified": outcome.cleanup_verified,
                "docker_cleanup_message": outcome.cleanup_message,
                "official_failure_mode": failure_mode,
                "template_gate_source": "control_plane_real_run_preflight",
            },
        )
        result.validate()
        return result

    def _command(
        self,
        *,
        cell: ExperimentCell,
        run_id: str,
        output_path: Path,
        spec_path: Path,
    ) -> list[str]:
        generation = dict(dict(self.context.get("cell") or {}).get("generation") or {})
        agent_timeout = float(generation.get("agent_timeout_seconds") or 1800)
        test_timeout = float(generation.get("test_timeout_seconds") or 300)
        return [
            self.python,
            "-m",
            "terminal_bench.cli.tb.main",
            "run",
            "--output-path",
            str(output_path),
            "--run-id",
            run_id,
            "--dataset-path",
            str(self.checkout / "original-tasks"),
            "--task-id",
            cell.task_id,
            "--agent-import-path",
            AGENT_IMPORT_PATH,
            "--agent-kwarg",
            f"spec_path={spec_path}",
            "--n-concurrent",
            "1",
            "--n-attempts",
            "1",
            "--global-agent-timeout-sec",
            str(agent_timeout),
            "--global-test-timeout-sec",
            str(test_timeout),
            "--no-cleanup",
        ]

    def _environment(self, spec_path: Path) -> dict[str, str]:
        env = os.environ.copy()
        science_src = Path(__file__).resolve().parents[3]
        paths = [str(science_src), str(self.checkout)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env["COTMEM_TERMINAL_AGENT_SPEC"] = str(spec_path)
        env["COTCOMPRESS_PRO_API_BASE_URL"] = self.base_url
        env["PYTHONHASHSEED"] = "0"
        return env

    def _task_path(self, task_id: str) -> Path:
        return self.checkout / "original-tasks" / task_id

    def _load_instruction(self, task_id: str) -> str:
        task_path = self._task_path(task_id) / "task.yaml"
        try:
            payload = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AdapterBlocked(
                f"Cannot read official Terminal-Bench task {task_id}: {exc}"
            ) from exc
        instruction = str(dict(payload or {}).get("instruction") or "").strip()
        if not instruction:
            raise AdapterBlocked(
                f"Official Terminal-Bench task {task_id} has no instruction"
            )
        return instruction

    def _process_timeout_seconds(self) -> float:
        generation = dict(dict(self.context.get("cell") or {}).get("generation") or {})
        agent = float(generation.get("agent_timeout_seconds") or 1800)
        test = float(generation.get("test_timeout_seconds") or 300)
        build_margin = float(generation.get("docker_build_margin_seconds") or 900)
        return max(60.0, agent + test + build_margin)


def make_adapter(
    *,
    benchmark: str,
    task_ids: Sequence[str],
    context: Optional[Mapping[str, Any]] = None,
) -> TerminalBenchProAdapter:
    if benchmark != BENCHMARK_ID:
        raise AdapterBlocked(f"Terminal adapter cannot run benchmark {benchmark}")
    return TerminalBenchProAdapter(task_ids=task_ids, context=dict(context or {}))


def _checkout_from_context(context: Mapping[str, Any]) -> Path:
    explicit = str(
        context.get("checkout")
        or os.environ.get("COTCOMPRESS_TERMINAL_BENCH_PATH")
        or ""
    ).strip()
    return (
        Path(explicit).expanduser().resolve()
        if explicit
        else runtime_benchmark_path(BENCHMARK_ID)
    )


def _git_head(checkout: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _docker_available() -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    detail = (
        completed.stdout.strip()
        or completed.stderr.strip()
        or f"exit {completed.returncode}"
    )
    server_version = completed.stdout.strip()
    healthy = completed.returncode == 0 and bool(
        re.fullmatch(
            r"v?\d+(?:\.\d+){1,3}(?:[-+][0-9A-Za-z.-]+)?",
            server_version,
        )
    )
    return healthy, detail[-1000:]


def _verify_official_hook(
    checkout: Path, *, python: str
) -> tuple[bool, dict[str, Any]]:
    script = (
        "import json; "
        "from terminal_bench.agents.agent_factory import AgentFactory; "
        f"cls=AgentFactory.get_agent_from_import_path({AGENT_IMPORT_PATH!r}); "
        "proof=cls.verify_hook_contract(); "
        "assert cls.PROTOCOL == 'message_history_v3'; "
        "assert proof.get('passed') is True; "
        "print(json.dumps({'class': cls.__name__, 'proof': proof}, sort_keys=True))"
    )
    env = os.environ.copy()
    science_src = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join(
        [str(science_src), str(checkout), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    try:
        completed = subprocess.run(
            [python, "-c", script],
            cwd=checkout,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, {"error": str(exc)}
    if completed.returncode != 0:
        return False, {
            "error": completed.stderr[-2000:] or f"exit {completed.returncode}"
        }
    try:
        proof = json.loads(completed.stdout.splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        return False, {"error": f"hook proof was not JSON: {exc}"}
    return True, dict(proof)


def _run_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_seconds: float,
    cleanup: Callable[[], tuple[bool, str]],
) -> ProcessOutcome:
    started = time.perf_counter()
    timed_out = False
    returncode = -1
    cleanup_ok = False
    cleanup_message = "cleanup did not run"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            try:
                process = subprocess.Popen(
                    list(command),
                    cwd=cwd,
                    env=dict(env),
                    stdout=stdout,
                    stderr=stderr,
                    text=True,
                    start_new_session=True,
                )
            except OSError as exc:
                stderr.write(f"Failed to start Terminal-Bench: {exc}\n")
                returncode = 127
            else:
                previous_sigterm = None
                if threading.current_thread() is threading.main_thread():
                    previous_sigterm = signal.getsignal(signal.SIGTERM)

                    def cancel_handler(_signum: int, _frame: Any) -> None:
                        _terminate_process_group(process, grace_seconds=1.0)
                        raise KeyboardInterrupt("Terminal-Bench worker cancelled")

                    signal.signal(signal.SIGTERM, cancel_handler)
                try:
                    returncode = process.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _terminate_process_group(process)
                    returncode = (
                        process.returncode
                        if process.returncode is not None
                        else -signal.SIGKILL
                    )
                except BaseException:
                    _terminate_process_group(process)
                    raise
                finally:
                    if previous_sigterm is not None:
                        signal.signal(signal.SIGTERM, previous_sigterm)
    finally:
        cleanup_ok, cleanup_message = cleanup()
    return ProcessOutcome(
        returncode=returncode,
        timed_out=timed_out,
        wall_time_ms=(time.perf_counter() - started) * 1000.0,
        cleanup_verified=cleanup_ok,
        cleanup_message=cleanup_message,
    )


def _terminate_process_group(
    process: subprocess.Popen[Any], *, grace_seconds: float = 2.0
) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_seconds)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def _cleanup_docker_cell(
    *, task_path: Path, task_id: str, run_id: str
) -> tuple[bool, str]:
    project = f"{task_id}.1-of-1.{run_id}".replace(".", "-")
    compose = task_path / "docker-compose.yaml"
    messages: list[str] = []
    if compose.is_file():
        try:
            completed = subprocess.run(
                [
                    "docker",
                    "compose",
                    "-p",
                    project,
                    "-f",
                    str(compose),
                    "down",
                    "--remove-orphans",
                    "--volumes",
                ],
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            messages.append(completed.stderr.strip() or completed.stdout.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            messages.append(str(exc))
    try:
        remaining = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"name={project}"],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, "; ".join(filter(None, [*messages, str(exc)]))
    ids = [item for item in remaining.stdout.splitlines() if item.strip()]
    if ids:
        try:
            removed = subprocess.run(
                ["docker", "rm", "-f", *ids],
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )
            messages.append(removed.stderr.strip() or removed.stdout.strip())
        except (OSError, subprocess.TimeoutExpired) as exc:
            messages.append(str(exc))
    try:
        verify = subprocess.run(
            ["docker", "ps", "-aq", "--filter", f"name={project}"],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, "; ".join(filter(None, [*messages, str(exc)]))
    ok = verify.returncode == 0 and not verify.stdout.strip()
    return ok, "; ".join(filter(None, messages))[-2000:]


def _read_official_result(path: Path, *, task_id: str) -> tuple[dict[str, Any], str]:
    payload, error = _read_json_object(path)
    if error:
        return {}, error
    rows = payload.get("results") or []
    if not isinstance(rows, list):
        return {}, "official results.json does not contain a results list"
    for row in rows:
        if isinstance(row, Mapping) and str(row.get("task_id") or "") == task_id:
            return dict(row), ""
    return {}, f"official results.json has no row for task {task_id}"


def _read_json_object(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        return {}, f"missing artifact: {path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, f"invalid JSON artifact {path}: {exc}"
    if not isinstance(payload, Mapping):
        return {}, f"JSON artifact is not an object: {path}"
    return dict(payload), ""


def _tail_text(path: Path, *, max_chars: int = 2000) -> str:
    try:
        value = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return value[-max_chars:].strip()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _safe_run_id(cell_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", cell_id).strip("-")
    return "cotmem-" + (cleaned[:48] or "cell")


def _sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _error_type(outcome: ProcessOutcome, blocker: str) -> str:
    if outcome.timed_out:
        return "terminal_bench_timeout"
    if outcome.returncode != 0:
        return "terminal_bench_process_error"
    if "fidelity" in blocker or "reasoning" in blocker or "first-turn" in blocker:
        return "terminal_bench_fidelity_error"
    return "terminal_bench_invalid_result"
