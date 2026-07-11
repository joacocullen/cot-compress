from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from cotmem.pro.adapters import AdapterCapabilities, PreparedGroup
from cotmem.pro.brokers import terminal as terminal_broker
from cotmem.pro.brokers.common import GenerationSettings
from cotmem.pro.brokers.terminal import ProcessOutcome, TerminalBenchProAdapter
from cotmem.pro.brokers.terminal_agent import (
    TerminalAgentCore,
    TERMINAL_RESPONSE_FORMAT,
    expected_first_request_hash,
    initial_messages,
    parse_shell_response,
    verify_memory_contract,
)
from cotmem.pro.schema import ExperimentCell, ModelCallStat


class _FakeClient:
    def __init__(self, request_hash: str):
        self.request_hash = request_hash
        self.messages = []
        self.next_turn_index = 0
        self.calls = []

    def chat(self, messages, *, actor, turn_index, **_kwargs):
        self.messages.append([dict(row) for row in messages])
        self.calls.append(
            ModelCallStat(
                actor=actor,
                prompt_tokens=10 + turn_index,
                completion_tokens=4,
                call_id=f"call-{turn_index}",
            )
        )
        if turn_index == 0:
            return {
                "content": json.dumps(
                    {
                        "state_analysis": "create file",
                        "commands": [
                            {
                                "keystrokes": "printf 'Hello, world!' > /app/hello.txt",
                                "is_blocking": True,
                                "timeout_sec": 10,
                            }
                        ],
                        "is_task_complete": True,
                    }
                ),
                "reasoning": "Remember that the target text is Hello, world!",
                "request_hash": self.request_hash,
                "replayed": False,
            }
        return {
            "content": json.dumps(
                {
                    "state_analysis": "verified",
                    "commands": [],
                    "is_task_complete": True,
                }
            ),
            "reasoning": "The file now has the requested contents.",
            "request_hash": "later",
            "replayed": False,
        }


class _FakeEngine:
    def __init__(self, strategy: str):
        self.effective_strategy = strategy
        self.call_count = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms = 0.0
        self.fallback_count = 0

    def compress(self, reasoning: str, *_args):
        self.call_count += 1
        return "COMPRESSED " + reasoning


class _FakeSession:
    def __init__(self):
        self.commands = []

    def send_keys(self, keys, **_kwargs):
        self.commands.append(keys)

    def get_incremental_output(self):
        return "root@container:/app# command completed"

    def capture_pane(self):
        return "root@container:/app#"


@pytest.mark.parametrize(
    ("strategy", "reasoning_expected"),
    [
        ("full_cot", True),
        ("structured", True),
        ("summary", True),
        ("caveman", True),
        ("answer_only", False),
        ("discard", False),
    ],
)
def test_terminal_agent_reintegrates_exact_message_history_arm(
    strategy, reasoning_expected
):
    instruction = "Create /app/hello.txt."
    settings = GenerationSettings(max_tokens=256, max_turns=3, temperature=0.0)
    first_hash = expected_first_request_hash(instruction, seed=7, settings=settings)
    client = _FakeClient(first_hash)
    core = TerminalAgentCore(
        {
            "run_id": "run",
            "cell_id": "cell",
            "group_id": "group",
            "strategy": {"id": strategy},
            "seed": 7,
            "generation_settings": {
                "max_tokens": 256,
                "max_turns": 3,
                "temperature": 0.0,
                "compression_timeout_seconds": 180,
            },
            "expected_first_turn_hash": first_hash,
        },
        client=client,
        engine=_FakeEngine(strategy),
    )
    trace = core.run(instruction, _FakeSession())

    second_prompt = client.messages[1]
    injected = [
        row.get("reasoning_content")
        for row in second_prompt
        if row.get("role") == "assistant" and row.get("reasoning_content")
    ]
    assert bool(injected) is reasoning_expected
    assert trace["reasoning_observed"] is reasoning_expected
    assert trace["pt_supported"] is True
    assert trace["first_turn_match"] is True
    assert [row["content"] for row in second_prompt if row["role"] == "user"][
        -1
    ].startswith("root@container")


def test_terminal_first_request_hash_matches_control_plane_algorithm():
    settings = GenerationSettings(max_tokens=100, max_turns=2, temperature=0.0)
    payload = {
        "messages": initial_messages("Do the task."),
        "tools": None,
        "tool_choice": None,
        "response_format": TERMINAL_RESPONSE_FORMAT,
        "seed": 3,
        "temperature": 0.0,
        "max_tokens": 100,
        "think": True,
    }
    expected = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    assert (
        expected_first_request_hash("Do the task.", seed=3, settings=settings)
        == expected
    )


def test_terminal_hook_contract_covers_all_canonical_strategies():
    proof = verify_memory_contract()
    assert proof["passed"] is True
    assert proof["protocol"] == "message_history_v3"
    assert set(proof["strategies"]) == {
        "full_cot",
        "structured",
        "summary",
        "caveman",
        "answer_only",
        "discard",
    }


def test_terminal_parser_rejects_non_json_and_bounds_timeout():
    with pytest.raises(ValueError, match="not a JSON"):
        parse_shell_response("run rm -rf /")
    actions, complete = parse_shell_response(
        '{"commands":[{"keystrokes":"pwd","timeout_sec":999}],"is_task_complete":false}'
    )
    assert complete is False
    assert actions[0].timeout_sec == 180.0


def test_terminal_runtime_probe_blocks_without_checkout_or_docker(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        terminal_broker, "_checkout_from_context", lambda _context: tmp_path
    )
    monkeypatch.setattr(
        terminal_broker, "_docker_available", lambda: (False, "daemon down")
    )
    capability = terminal_broker.runtime_capability()
    assert capability.pro_ready is False
    assert capability.pt_supported is False
    assert capability.details["custom_agent_hook_verified"] is False
    assert "checkout is absent" in capability.blocker
    assert "Docker daemon is unavailable" in capability.blocker


def test_terminal_runtime_probe_only_claims_pt_after_exact_hook_proof(
    tmp_path, monkeypatch
):
    checkout = tmp_path / "checkout"
    (checkout / "terminal_bench" / "agents").mkdir(parents=True)
    (checkout / "terminal_bench" / "agents" / "agent_factory.py").write_text(
        "# official hook fixture\n", encoding="utf-8"
    )
    smoke = checkout / "original-tasks" / "hello-world"
    smoke.mkdir(parents=True)
    (smoke / "task.yaml").write_text("instruction: hi\n", encoding="utf-8")
    monkeypatch.setattr(
        terminal_broker, "_checkout_from_context", lambda _context: checkout
    )
    monkeypatch.setattr(
        terminal_broker, "_git_head", lambda _checkout: terminal_broker.PINNED_COMMIT
    )
    monkeypatch.setattr(terminal_broker, "_docker_available", lambda: (True, "27.0"))
    monkeypatch.setattr(
        terminal_broker,
        "_verify_official_hook",
        lambda _checkout, python: (
            True,
            {"proof": {"passed": True}, "python": python},
        ),
    )
    capability = terminal_broker.runtime_capability(python_executable=sys.executable)
    assert capability.pro_ready is True
    assert capability.pt_supported is True
    assert capability.details["commit_verified"] is True
    assert capability.details["custom_agent_hook_verified"] is True


def test_docker_probe_rejects_cli_error_even_if_cli_returns_zero(monkeypatch):
    class Completed:
        returncode = 0
        stdout = "permission denied while trying to connect to the Docker daemon"
        stderr = ""

    monkeypatch.setattr(
        terminal_broker.subprocess, "run", lambda *_args, **_kwargs: Completed()
    )
    ready, detail = terminal_broker._docker_available()
    assert ready is False
    assert "permission denied" in detail


def test_official_import_hook_verification_uses_agent_factory_contract(tmp_path):
    checkout = tmp_path / "terminal-checkout"
    agents = checkout / "terminal_bench" / "agents"
    agents.mkdir(parents=True)
    (checkout / "terminal_bench" / "__init__.py").write_text("", encoding="utf-8")
    (agents / "__init__.py").write_text("", encoding="utf-8")
    (agents / "base_agent.py").write_text(
        "class BaseAgent:\n"
        "    def __init__(self, **kwargs): pass\n"
        "class AgentResult:\n"
        "    def __init__(self, **kwargs): self.__dict__.update(kwargs)\n",
        encoding="utf-8",
    )
    (agents / "failure_mode.py").write_text(
        "from enum import Enum\nclass FailureMode(Enum):\n    NONE='none'\n",
        encoding="utf-8",
    )
    (agents / "agent_factory.py").write_text(
        "import importlib\n"
        "from .base_agent import BaseAgent\n"
        "class AgentFactory:\n"
        "    @staticmethod\n"
        "    def get_agent_from_import_path(path):\n"
        "        module, name = path.split(':', 1)\n"
        "        cls = getattr(importlib.import_module(module), name)\n"
        "        assert issubclass(cls, BaseAgent)\n"
        "        return cls\n",
        encoding="utf-8",
    )
    ok, proof = terminal_broker._verify_official_hook(checkout, python=sys.executable)
    assert ok is True
    assert proof["class"] == "CoTCompressTerminalAgent"
    assert proof["proof"]["passed"] is True


def test_terminal_process_timeout_terminates_tree_and_always_cleans(
    tmp_path, monkeypatch
):
    cleanup_calls = []
    terminated = []

    class FakeProcess:
        pid = 12345
        returncode = None

        def wait(self, timeout):
            raise subprocess.TimeoutExpired("tb", timeout)

    monkeypatch.setattr(
        terminal_broker.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FakeProcess(),
    )

    def fake_terminate(process):
        terminated.append(process.pid)
        process.returncode = -9

    monkeypatch.setattr(terminal_broker, "_terminate_process_group", fake_terminate)
    outcome = terminal_broker._run_process(
        ["tb", "run"],
        cwd=tmp_path,
        env={},
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
        timeout_seconds=0.1,
        cleanup=lambda: (cleanup_calls.append(True) or True, "clean"),
    )
    assert outcome.timed_out is True
    assert outcome.returncode == -9
    assert outcome.cleanup_verified is True
    assert terminated == [12345]
    assert cleanup_calls == [True]


def test_terminal_official_command_uses_import_hook_not_builtin_agent(tmp_path):
    adapter = object.__new__(TerminalBenchProAdapter)
    adapter.python = "/venv/bin/python"
    adapter.checkout = tmp_path / "checkout"
    adapter.context = {"cell": {"generation": {}}}
    cell = _cell()
    command = adapter._command(
        cell=cell,
        run_id="cotmem-cell",
        output_path=tmp_path / "runs",
        spec_path=tmp_path / "spec.json",
    )
    assert "--agent-import-path" in command
    assert "cotmem.pro.brokers.terminal_agent:CoTCompressTerminalAgent" in command
    assert "--agent" not in command
    assert command[command.index("--n-concurrent") + 1] == "1"


def test_terminal_adapter_accepts_only_official_score_with_verified_trace(
    tmp_path, monkeypatch
):
    adapter = object.__new__(TerminalBenchProAdapter)
    adapter._task_ids = ("hello-world",)
    adapter.context = {"cell": {"artifact_dir": str(tmp_path), "generation": {}}}
    adapter.settings = GenerationSettings(max_tokens=128, max_turns=3, temperature=0.0)
    adapter.strategy_spec = {"id": "full_cot", "kind": "canonical"}
    adapter.base_url = "http://127.0.0.1:8010"
    adapter.checkout = tmp_path / "checkout"
    adapter.python = "/venv/bin/python"
    adapter.capabilities = AdapterCapabilities(
        benchmark="terminal_bench",
        installed=True,
        synthetic=False,
        supports_message_history_v3=True,
        supports_native_reasoning=True,
        supports_frozen_first_turn=True,
        official_grader=True,
        pt_supported=True,
        details={"custom_agent_hook_verified": True},
    )
    task = adapter.checkout / "original-tasks" / "hello-world"
    task.mkdir(parents=True)
    (task / "task.yaml").write_text(
        "instruction: Create /app/hello.txt.\n", encoding="utf-8"
    )
    (task / "docker-compose.yaml").write_text("services: {}\n", encoding="utf-8")
    cell = _cell()
    first_hash = expected_first_request_hash(
        "Create /app/hello.txt.", seed=cell.seed, settings=adapter.settings
    )
    prepared = PreparedGroup(
        group_id=cell.group_id,
        benchmark=cell.benchmark,
        task_id=cell.task_id,
        seed=cell.seed,
        first_turn_trace_hash=first_hash,
        payload={
            "instruction_sha256": terminal_broker._sha256_text(
                "Create /app/hello.txt."
            ),
            "template_canary": {"ok": True},
        },
    )

    def fake_run_process(_command, **kwargs):
        work = tmp_path / "terminal_bench_official"
        trace_path = work / "cotcompress_agent_trace.json"
        trace_path.write_text(
            json.dumps(
                {
                    "first_turn_trace_hash": first_hash,
                    "first_turn_replayed": True,
                    "reasoning_observed": True,
                    "reasoning_leak": False,
                    "pt_supported": True,
                    "turns": [{"turn_idx": 0, "actions": [{"keystrokes": "touch x"}]}],
                    "calls": [
                        {
                            "actor": "agent",
                            "prompt_tokens": 12,
                            "completion_tokens": 5,
                            "call_id": "first",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        output = work / "tb_runs" / "cotmem-cell" / "results.json"
        output.parent.mkdir(parents=True)
        output.write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "task_id": "hello-world",
                            "is_resolved": True,
                            "failure_mode": "unset",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return ProcessOutcome(0, False, 1234.0, True, "")

    monkeypatch.setattr(terminal_broker, "_run_process", fake_run_process)
    result = adapter.run_cell(cell, prepared)
    assert result.status == "ok"
    assert result.official_score == 1.0
    assert result.fidelity.passed is True
    assert result.metadata["pt_supported"] is True
    assert result.metadata["custom_agent_hook_verified"] is True
    assert result.metadata["docker_cleanup_verified"] is True


def _cell() -> ExperimentCell:
    return ExperimentCell(
        run_id="run",
        cell_id="cell",
        group_id="group",
        benchmark="terminal_bench",
        task_id="hello-world",
        strategy="full_cot",
        seed=0,
        ordinal=0,
        arm_order=0,
    )
