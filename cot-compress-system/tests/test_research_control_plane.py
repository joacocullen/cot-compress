import asyncio
import hashlib
import io
import json
import os
import platform
import sqlite3
import stat
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from cotcompress.api.server import SPAStaticFiles, app
from cotcompress.compression.custom_strategy import validate_custom_strategy_fixture
from cotcompress.research.artifacts import atomic_write_json
from cotcompress.research import api as research_api
from cotcompress.research.broker import ModelBroker
from cotcompress.research.catalog import (
    DEFAULT_MODEL_PROFILE_ID,
    MODEL_PROFILE,
    MODEL_PROFILES,
    catalog_payload,
)
from cotcompress.research.metrics import aggregate_run
from cotcompress.research.runtime import (
    MemoryProbe,
    RuntimeManager,
    SetupManager,
    _adapter_readiness,
    _clear_hidden_pth_files,
    _docker_status,
    build_readiness,
    _python312_status,
)
from cotcompress.research.scheduler import ResearchScheduler, _fatal_scientific_error
from cotcompress.research.tool_payload import normalize_openai_tool_arguments
from cotcompress.research.schemas import (
    BenchmarkSelection,
    BrokerChatRequest,
    ExperimentConfig,
    ModelDownloadRequest,
)
from cotcompress.research.service import ResearchService, _eta_range, reset_research_service_for_tests
from cotcompress.research.settings import ResearchSettings
from cotcompress.research.storage import ResearchStore


def _settings(tmp_path: Path) -> ResearchSettings:
    return ResearchSettings(
        runtime_dir=tmp_path / "runtime",
        artifact_root=tmp_path / "results",
        database_path=tmp_path / "runtime" / "research.sqlite3",
        memory_load_min_gb=0,
        memory_cell_min_gb=0,
        memory_terminal_min_gb=0,
        memory_critical_gb=0,
    )


def _config(**overrides) -> ExperimentConfig:
    value = {
        "name": "Research smoke",
        "hypothesis": "Preservar razonamiento ayuda.",
        "baseline": "answer_only",
        "seeds": [0],
        "benchmarks": [{"id": "mtr_bench", "preset": "smoke"}],
        "strategies": [{"id": "answer_only"}, {"id": "full_cot"}],
        "execution_mode": "fake",
    }
    value.update(overrides)
    return ExperimentConfig.model_validate(value)


def _wait(service: ResearchService, run_id: str, states, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = service.get_run(run_id)
        if run["state"] in states:
            return run
        time.sleep(0.02)
    raise AssertionError(f"run no llegó a {states}: {service.get_run(run_id)}")


def test_sqlite_schema_is_versioned_wal_and_json_roundtrips(tmp_path):
    store = ResearchStore(tmp_path / "research.sqlite3")
    assert isinstance(store.engine, Engine)
    config = _config().model_dump(mode="json")
    created = store.create_experiment("exp", config)
    assert created["config_json"]["baseline"] == "answer_only"

    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_catalog_pins_exact_model_and_frontend_contract():
    catalog = catalog_payload()
    assert catalog["protocol_version"] == "message_history_v3"
    assert catalog["model_profile"]["context_size"] == 65536
    assert MODEL_PROFILE["expected_size_bytes"] == 16_845_511_648
    assert MODEL_PROFILE["sha256"] == "a832b9689925f1bd335bbe985cdfb06c36bf2cf268f4f8f6eceafa3ceb515617"
    assert catalog["default_model_profile_id"] == DEFAULT_MODEL_PROFILE_ID
    assert catalog["model_profile"] == MODEL_PROFILES[DEFAULT_MODEL_PROFILE_ID]
    assert {profile["id"] for profile in catalog["model_profiles"]} == set(MODEL_PROFILES)
    default = MODEL_PROFILES[DEFAULT_MODEL_PROFILE_ID]
    assert default["chat_template"] == {
        "mode": "pinned",
        "filename": "qwen3_6_35b_preserve_thinking.jinja",
        "sha256": "36c9923d1e54b43471049b9ee2f9ac928e745caed72659e8847ea83ca7550dc6",
        "source_embedded_sha256": (
            "55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c"
        ),
        "patches": ["preserve_thinking_tristate"],
    }
    dense = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    assert dense["expected_size_bytes"] == 16_540_267_968
    assert dense["sha256"] == "050c89b0ff28bd17f60a204bb4b4035fda04717dcdb9271ebb71dad0e822fc82"
    assert dense["active_parameters_billions"] == 27
    assert dense["recommended"] is True
    assert dense["reasoning_format"] == "deepseek"
    assert dense["chat_template"]["mode"] == "pinned"
    assert dense["chat_template"]["sha256"] == (
        "ac17c4ee9a6255d1db097e18c65140e10cbd3849a8fe7f71c5df7f1d4c9cf73c"
    )
    assert all(isinstance(benchmark["presets"], list) for benchmark in catalog["benchmarks"])
    assert all("default_selected" in strategy for strategy in catalog["strategies"])


def test_model_download_request_accepts_only_registry_profile_or_exact_legacy_pair():
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    modern = ModelDownloadRequest(profile_id=profile["id"])
    assert modern.profile_id == profile["id"]
    legacy = ModelDownloadRequest(
        url=profile["download_url"],
        filename=profile["filename"],
    )
    assert legacy.profile_id == profile["id"]
    with pytest.raises(ValueError, match="no coinciden"):
        ModelDownloadRequest(
            url="https://attacker.invalid/model.gguf",
            filename=profile["filename"],
        )


def test_custom_strategy_launch_fixture_uses_stub_and_rejects_invalid_output():
    assert validate_custom_strategy_fixture(
        "def compress(reasoning: str) -> str:\n"
        "    return llm_call('Anotá solo lo importante')\n"
    ) is None
    error = validate_custom_strategy_fixture(
        "def compress(reasoning: str) -> str:\n"
        "    return 123\n"
    )
    assert error and "debe devolver str" in error


def test_dynamic_sample_freezes_discovered_ids_and_seed(tmp_path, monkeypatch):
    service = ResearchService(_settings(tmp_path))
    try:
        monkeypatch.setattr(
            service,
            "_discover_tasks",
            lambda benchmark, selector: ["a", "b", "c", "d"],
        )
        selection = BenchmarkSelection(
            id="mtr_bench",
            preset="sample",
            n_tasks=2,
            sample_seed=19,
        )
        first = service._expand_tasks(selection, execution_mode="real")
        second = service._expand_tasks(selection, execution_mode="real")
        assert first == second
        assert len(first) == 2
        assert set(first) <= {"a", "b", "c", "d"}
    finally:
        service.shutdown()


def test_eta_range_starts_after_three_completed_cells():
    assert _eta_range([10, 20], 4) == (None, None)
    low, high = _eta_range([10, 20, 30], 4)
    assert low == 60
    assert high == 100


def test_metrics_exclude_fixture_rows_from_headline():
    run = {
        "id": "run",
        "state": "completed",
        "manifest_json": {
            "experiment": {"baseline": "answer_only", "execution_mode": "real"}
        },
    }
    cells = [
        {
            "state": "ok",
            "summary_json": {
                "status": "ok",
                "benchmark": "mtr_bench",
                "task_id": "fixture",
                "strategy_id": "answer_only",
                "seed": 0,
                "score": 1,
                "success": True,
                "fidelity_pass": True,
                "scientific_evidence": False,
            },
        }
    ]
    metrics = aggregate_run(run, cells)
    assert metrics["n_ok"] == 0
    assert metrics["gate"]["status"] == "diagnostic"
    assert any("fixture" in reason for reason in metrics["gate"]["reasons"])


def test_spa_static_fallback_preserves_deep_links_but_not_missing_assets(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>research app</html>")
    static_app = FastAPI()
    static_app.mount("/", SPAStaticFiles(directory=dist, html=True))
    client = TestClient(static_app)
    assert client.get("/runs/demo/results").text == "<html>research app</html>"
    assert client.get("/assets/missing.js").status_code == 404


def test_runtime_command_is_metal_only_and_capability_driven(tmp_path):
    runtime = RuntimeManager(_settings(tmp_path))
    flags = {
        "gpu_layers": "-ngl",
        "context": "-c",
        "parallel": "-np",
        "flash_attention": "--flash-attn",
        "cache_k": "-ctk",
        "cache_v": "-ctv",
        "prompt_cache_ram": "--cache-ram",
        "jinja": "--jinja",
        "chat_template_file": "--chat-template-file",
        "reasoning_format": "--reasoning-format",
        "metrics": "--metrics",
        "slots": "--slots",
        "model_alias": "--alias",
    }
    command = runtime.build_command(
        binary="/tmp/llama-server",
        model_path=Path("/tmp/model.gguf"),
        capabilities={"ok": True, "flags": flags},
    )
    joined = " ".join(command)
    assert "--n-cpu-moe" not in joined
    assert "-ngl 99" in joined
    assert "-c 65536" in joined
    assert "-np 1" in joined
    assert "--cache-ram 2048" in joined
    assert f"--alias {MODEL_PROFILE['id']}" in joined
    assert "--reasoning-format none" in joined
    assert "--chat-template-file" in joined
    default_template_path = Path(command[command.index("--chat-template-file") + 1])
    assert default_template_path.name == MODEL_PROFILE["chat_template"]["filename"]
    assert hashlib.sha256(default_template_path.read_bytes()).hexdigest() == (
        MODEL_PROFILE["chat_template"]["sha256"]
    )

    dense = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    dense_command = runtime.build_command(
        binary="/tmp/llama-server",
        model_path=Path("/tmp/model-27b.gguf"),
        capabilities={"ok": True, "flags": flags},
        profile=dense,
    )
    dense_joined = " ".join(dense_command)
    assert f"--alias {dense['id']}" in dense_joined
    assert "--reasoning-format deepseek" in dense_joined
    assert "--chat-template-file" in dense_joined
    template_path = Path(dense_command[dense_command.index("--chat-template-file") + 1])
    assert template_path.name == dense["chat_template"]["filename"]
    assert hashlib.sha256(template_path.read_bytes()).hexdigest() == (
        dense["chat_template"]["sha256"]
    )


def test_pinned_35b_template_is_exact_embedded_snapshot_plus_tristate_patch():
    profile = MODEL_PROFILES[DEFAULT_MODEL_PROFILE_ID]
    template_path = (
        Path(__file__).parents[1]
        / "src/cotcompress/research/chat_templates"
        / profile["chat_template"]["filename"]
    )
    patched = template_path.read_text().rstrip("\n")
    new_condition = (
        "{%- if (preserve_thinking is defined and preserve_thinking is true) or "
        "(preserve_thinking is not defined and loop.index0 > ns.last_query_index) %}"
    )
    embedded_condition = (
        "{%- if (preserve_thinking is defined and preserve_thinking is true) or "
        "(loop.index0 > ns.last_query_index) %}"
    )
    generation_prompt = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}"""

    assert patched.count(new_condition) == 1
    assert patched.count(generation_prompt) == 1
    restored = patched.replace(new_condition, embedded_condition)
    assert hashlib.sha256(restored.encode()).hexdigest() == (
        profile["chat_template"]["source_embedded_sha256"]
    )


def test_pinned_27b_template_is_exact_embedded_snapshot_plus_two_patches():
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    template_path = (
        Path(__file__).parents[1]
        / "src/cotcompress/research/chat_templates"
        / profile["chat_template"]["filename"]
    )
    patched = template_path.read_text()
    new_condition = (
        "{%- if (preserve_thinking is defined and preserve_thinking is true) or "
        "(preserve_thinking is not defined and loop.index0 > ns.last_query_index) %}"
    )
    old_condition = "{%- if loop.index0 > ns.last_query_index %}"
    new_generation_prompt = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}
"""
    embedded_generation_prompt = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant
<think>
' }}
{%- endif %}"""

    assert patched.count(new_condition) == 1
    assert patched.count(new_generation_prompt) == 1
    restored = patched.replace(new_condition, old_condition).replace(
        new_generation_prompt, embedded_generation_prompt
    )
    assert hashlib.sha256(restored.encode()).hexdigest() == (
        profile["chat_template"]["source_embedded_sha256"]
    )


@pytest.mark.parametrize(("wrap_keep", "expected_ok"), [(True, True), (False, False)])
def test_runtime_template_gate_checks_tristate_tools_and_think_false(
    tmp_path, monkeypatch, wrap_keep, expected_ok
):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    calls = []

    class Response:
        def __init__(self, prompt):
            self.prompt = prompt

        def raise_for_status(self):
            return None

        def json(self):
            return {"prompt": self.prompt}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, _url, json):
            calls.append(json)
            kwargs = json["chat_template_kwargs"]
            preserve = kwargs.get("preserve_thinking")
            is_tool_chain = any(message.get("tool_calls") for message in json["messages"])
            reasonings = [
                message["reasoning_content"]
                for message in json["messages"]
                if message.get("reasoning_content")
            ]
            include_reasoning = preserve is True or (
                "preserve_thinking" not in kwargs and is_tool_chain
            )
            prompt = "\n".join(
                str(message.get("content") or "") for message in json["messages"]
            )
            for message in json["messages"]:
                for tool_call in message.get("tool_calls") or []:
                    prompt += "\n" + str(tool_call["function"]["arguments"])
            if include_reasoning:
                for reasoning in reasonings:
                    if preserve is True and not is_tool_chain and not wrap_keep:
                        prompt += f"\nraw::{reasoning}"
                    else:
                        prompt += f"\n<think>\n{reasoning}\n</think>"
            prompt += "\n<|im_start|>assistant\n"
            if kwargs["enable_thinking"]:
                prompt += "<think>\n"
            else:
                prompt += "<think>\n\n</think>\n\n"
            return Response(prompt)

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    result = runtime.validate_reasoning_template(profile)

    assert result["ok"] is expected_ok
    assert result["preserve_false_absent"] is True
    assert result["tool_preserve_false_absent"] is True
    assert result["tool_default_preserved"] is True
    assert result["tool_argument_preserved_true"] is True
    assert result["tool_argument_preserved_false"] is True
    assert result["thinking_enabled_open"] is True
    assert result["thinking_disabled_closed"] is True
    assert len(calls) == 6

    ordinary = [call for call in calls if not call.get("tools") and len(call["messages"]) == 3]
    assert len(ordinary) == 2
    assert ordinary[0]["messages"] == ordinary[1]["messages"]
    assert {
        call["chat_template_kwargs"]["preserve_thinking"] for call in ordinary
    } == {True, False}

    tool_calls = [call for call in calls if call.get("tools")]
    assert len(tool_calls) == 3
    assert tool_calls[0]["messages"] == tool_calls[1]["messages"] == tool_calls[2]["messages"]
    assert all(
        call["messages"][1]["tool_calls"][0]["function"]["arguments"]
        == {"query": "COTCOMPRESS_TOOL_ARGUMENT_SENTINEL_6B4D"}
        for call in tool_calls
    )
    assert any(
        call["chat_template_kwargs"].get("preserve_thinking") is False
        for call in tool_calls
    )
    assert any(
        "preserve_thinking" not in call["chat_template_kwargs"]
        for call in tool_calls
    )


def test_worker_python_readiness_checks_python312_binary_not_control_plane(monkeypatch):
    class Completed:
        returncode = 0
        stdout = "3.12.13\n"
        stderr = ""

    monkeypatch.setattr(
        "cotcompress.research.runtime.shutil.which",
        lambda name: "/opt/python3.12" if name == "python3.12" else None,
    )
    monkeypatch.setattr(
        "cotcompress.research.runtime.subprocess.run", lambda *args, **kwargs: Completed()
    )
    status = _python312_status()
    assert status["ready"] is True
    assert "3.12.13" in status["detail"]
    assert "/opt/python3.12" in status["detail"]


def test_docker_readiness_requires_a_nonempty_server_version(monkeypatch):
    class Completed:
        returncode = 0
        stdout = "\n"
        stderr = "Cannot connect to the Docker daemon\n"

    monkeypatch.setattr("cotcompress.research.runtime.shutil.which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        "cotcompress.research.runtime.subprocess.run", lambda *args, **kwargs: Completed()
    )
    status = _docker_status()
    assert status["ready"] is False
    assert "Cannot connect" in status["detail"]


@pytest.mark.skipif(platform.system() != "Darwin", reason="UF_HIDDEN es específico de macOS")
def test_setup_clears_hidden_flag_from_editable_pth_files(tmp_path):
    site_packages = tmp_path / "env" / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    pth = site_packages / "editable.pth"
    pth.write_text("/tmp/project/src\n")
    os.chflags(pth, pth.stat().st_flags | stat.UF_HIDDEN)
    assert pth.stat().st_flags & stat.UF_HIDDEN
    _clear_hidden_pth_files(tmp_path / "env")
    assert not (pth.stat().st_flags & stat.UF_HIDDEN)


@pytest.mark.parametrize(
    ("benchmark", "module"),
    [
        ("tau2_bench", "cotmem.pro.brokers.tau2"),
        ("terminal_bench", "cotmem.pro.brokers.terminal"),
    ],
)
def test_readiness_uses_builtin_pro_adapters_without_env_broker(
    tmp_path, monkeypatch, benchmark, module
):
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    commands = []

    class Completed:
        returncode = 0
        stdout = '{"ready": true, "blocker": "", "details": {"builtin": true}}\n'
        stderr = ""

    def run(command, **kwargs):
        commands.append((command, kwargs))
        return Completed()

    monkeypatch.setattr("cotcompress.research.runtime.subprocess.run", run)
    monkeypatch.delenv("COTMEM_PRO_TAU2_BENCH_BROKER", raising=False)
    monkeypatch.delenv("COTMEM_PRO_TERMINAL_BENCH_BROKER", raising=False)
    status = _adapter_readiness(
        benchmark,
        python,
        checkout=tmp_path / "checkout",
        runtime_dir=tmp_path / "runtime",
    )
    assert status == {"ready": True, "detail": "adapter Pro built-in verificado"}
    assert module in commands[0][0][-1]
    assert commands[0][1]["env"]["COTCOMPRESS_RUNTIME_DIR"] == str(
        tmp_path / "runtime"
    )


def test_external_server_inspection_rejects_wrong_slots_or_context(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if url.endswith("/props"):
                return Response({"n_ctx": 32768, "model_path": "/tmp/model.gguf"})
            if url.endswith("/v1/models"):
                return Response({"data": [{"id": MODEL_PROFILE["id"]}]})
            return Response([{"id": 0}, {"id": 1}])

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    result = runtime.inspect_server(expected_model_path=Path("/tmp/model.gguf"))
    assert result["compatible"] is False
    assert any("slots=2" in reason for reason in result["reasons"])
    assert any("contexto=32768" in reason for reason in result["reasons"])


def test_status_adopts_verified_external_27b_and_syncs_alias(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    model = tmp_path / "external-27b.gguf"
    model.write_bytes(b"fixture")
    template_path = (
        Path(__file__).parents[1]
        / "src/cotcompress/research/chat_templates"
        / profile["chat_template"]["filename"]
    )
    verified = []

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if url.endswith("/props"):
                return Response(
                    {
                        "n_ctx": 65536,
                        "model_path": str(model),
                        # llama.cpp b9950 omite el newline final en `/props`.
                        "chat_template": template_path.read_text().rstrip("\n"),
                    }
                )
            if url.endswith("/v1/models"):
                return Response({"data": [{"id": profile["id"]}]})
            return Response(
                [
                    {
                        "id": 0,
                        "n_ctx": 65536,
                        "params": {"reasoning_format": "deepseek"},
                    }
                ]
            )

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    monkeypatch.setattr(runtime, "_health", lambda: True)
    monkeypatch.setattr(
        runtime,
        "_verify_model",
        lambda path, selected: verified.append((path, selected["id"])),
    )
    monkeypatch.setattr(
        runtime, "validate_reasoning_template", lambda *_args: {"ok": True}
    )

    status = runtime.status()
    assert status["state"] == "external"
    assert status["healthy"] is True
    assert status["managed"] is False
    assert status["profile"]["id"] == profile["id"]
    assert status["compatibility"]["chat_template_sha256"] == (
        hashlib.sha256(template_path.read_text().rstrip("\n").encode()).hexdigest()
    )
    assert status["compatibility"]["reasoning_format"] == "deepseek"
    assert verified == [(model.resolve(), profile["id"])]
    assert os.environ["COTCOMPRESS_LLAMA_MODEL"] == profile["id"]
    with pytest.raises(RuntimeError, match="externo"):
        runtime.stop()


def test_external_27b_rejects_wrong_template_or_reasoning_format(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    model = tmp_path / "external-27b.gguf"
    model.write_bytes(b"fixture")

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if url.endswith("/props"):
                return Response(
                    {
                        "n_ctx": 65536,
                        "model_path": str(model),
                        "chat_template": "tampered template",
                    }
                )
            if url.endswith("/v1/models"):
                return Response({"data": [{"id": profile["id"]}]})
            return Response(
                [
                    {
                        "id": 0,
                        "n_ctx": 65536,
                        "params": {"reasoning_format": "none"},
                    }
                ]
            )

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    monkeypatch.setattr(runtime, "_verify_model", lambda *_args: None)
    result = runtime.inspect_server(
        expected_model_path=model,
        expected_profile=profile,
    )
    assert result["compatible"] is False
    assert any("chat template SHA-256" in reason for reason in result["reasons"])
    assert any("reasoning_format=none" in reason for reason in result["reasons"])


def test_managed_runtime_uses_command_when_slots_omit_reasoning_format(
    tmp_path, monkeypatch
):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    model = tmp_path / "managed-27b.gguf"
    model.write_bytes(b"fixture")
    template_path = (
        Path(__file__).parents[1]
        / "src/cotcompress/research/chat_templates"
        / profile["chat_template"]["filename"]
    )
    runtime._state.update(
        managed=True,
        profile=profile,
        command=["llama-server", "--reasoning-format", "deepseek"],
    )

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if url.endswith("/props"):
                return Response(
                    {
                        "n_ctx": 65536,
                        "model_path": str(model),
                        "chat_template": template_path.read_text(),
                    }
                )
            if url.endswith("/v1/models"):
                return Response({"data": [{"id": profile["id"]}]})
            return Response(
                [{"id": 0, "n_ctx": 65536, "speculative": False, "is_processing": False}]
            )

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    monkeypatch.setattr(runtime, "_verify_model", lambda *_args: None)
    monkeypatch.setattr(runtime, "validate_reasoning_template", lambda *_args: {"ok": True})
    result = runtime.inspect_server(
        expected_model_path=model,
        expected_profile=profile,
    )
    assert result["compatible"] is True
    assert result["reasoning_format"] == "deepseek"
    assert result["reasoning_format_source"] == "managed_command"


def test_status_rejects_external_server_without_verifiable_model_path(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]

    class Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            if url.endswith("/props"):
                return Response({"n_ctx": 65536, "model_path": "/missing/model.gguf"})
            if url.endswith("/v1/models"):
                return Response({"data": [{"id": profile["id"]}]})
            return Response([{"id": 0, "n_ctx": 65536}])

    monkeypatch.setattr("cotcompress.research.runtime.httpx.Client", Client)
    monkeypatch.setattr(runtime, "_health", lambda: True)

    status = runtime.status()
    assert status["state"] == "error"
    assert status["healthy"] is False
    assert status["server_reachable"] is True
    assert status["profile"]["id"] == profile["id"]
    assert "no es accesible" in status["error"]
    with pytest.raises(RuntimeError, match="incompatible"):
        runtime.start(profile_id=profile["id"])


def test_model_download_quarantines_partial_when_hash_fails(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)

    class Download:
        status = 200
        headers = {"Content-Length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            if getattr(self, "done", False):
                return b""
            self.done = True
            return b"abc"

    monkeypatch.setattr(
        "cotcompress.research.runtime.urllib.request.urlopen", lambda *args, **kwargs: Download()
    )
    monkeypatch.setitem(MODEL_PROFILE, "expected_size_bytes", 3)
    monkeypatch.setitem(MODEL_PROFILE, "sha256", "0" * 64)
    job = setup.start_model_download({"profile_id": DEFAULT_MODEL_PROFILE_ID})
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        current = store.get_setup_job(job["id"])
        if current["state"] in {"completed", "failed"}:
            break
        time.sleep(0.01)
    assert current["state"] == "failed"
    target = settings.model_dir / MODEL_PROFILE["filename"]
    assert not target.exists()
    assert not target.with_suffix(target.suffix + ".partial").exists()
    quarantined = list(target.parent.glob(f"{target.name}.partial.invalid-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b"abc"
    assert "SHA-256" in current["error_json"]["message"]


def test_complete_partial_is_verified_and_promoted_without_range_request(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)
    payload = b"abc"
    monkeypatch.setitem(MODEL_PROFILE, "expected_size_bytes", len(payload))
    monkeypatch.setitem(MODEL_PROFILE, "sha256", hashlib.sha256(payload).hexdigest())
    target = settings.model_dir / MODEL_PROFILE["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(target.suffix + ".partial").write_bytes(payload)
    monkeypatch.setattr(
        "cotcompress.research.runtime.urllib.request.urlopen",
        lambda *args, **kwargs: pytest.fail("no debe hacer red para un partial completo"),
    )

    job = setup.start_model_download({"profile_id": DEFAULT_MODEL_PROFILE_ID})
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        current = store.get_setup_job(job["id"])
        if current["state"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert current["state"] == "completed"
    assert target.read_bytes() == payload
    assert not target.with_suffix(target.suffix + ".partial").exists()


def test_resume_rejects_invalid_content_range_and_quarantines_partial(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)
    monkeypatch.setitem(MODEL_PROFILE, "expected_size_bytes", 3)
    target = settings.model_dir / MODEL_PROFILE["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    partial.write_bytes(b"a")

    class Download:
        status = 206
        headers = {"Content-Length": "2", "Content-Range": "bytes 0-1/3"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "cotcompress.research.runtime.urllib.request.urlopen",
        lambda *args, **kwargs: Download(),
    )
    job = setup.start_model_download({"profile_id": DEFAULT_MODEL_PROFILE_ID})
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        current = store.get_setup_job(job["id"])
        if current["state"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert current["state"] == "failed"
    assert "Range inválida" in current["error_json"]["message"]
    assert not partial.exists()
    assert len(list(target.parent.glob(f"{partial.name}.invalid-*"))) == 1


def test_resume_accepts_exact_content_range(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)
    payload = b"abc"
    monkeypatch.setitem(MODEL_PROFILE, "expected_size_bytes", len(payload))
    monkeypatch.setitem(MODEL_PROFILE, "sha256", hashlib.sha256(payload).hexdigest())
    target = settings.model_dir / MODEL_PROFILE["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(target.suffix + ".partial").write_bytes(b"a")

    class Download:
        status = 206
        headers = {"Content-Length": "2", "Content-Range": "bytes 1-2/3"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _size):
            if getattr(self, "done", False):
                return b""
            self.done = True
            return b"bc"

    monkeypatch.setattr(
        "cotcompress.research.runtime.urllib.request.urlopen",
        lambda *args, **kwargs: Download(),
    )
    job = setup.start_model_download({"profile_id": DEFAULT_MODEL_PROFILE_ID})
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        current = store.get_setup_job(job["id"])
        if current["state"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert current["state"] == "completed"
    assert target.read_bytes() == payload


def test_model_download_checks_remaining_disk_before_network(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)
    monkeypatch.setitem(MODEL_PROFILE, "expected_size_bytes", 3)
    target = settings.model_dir / MODEL_PROFILE["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(target.suffix + ".partial").write_bytes(b"a")

    class Usage:
        free = 1

    monkeypatch.setattr("cotcompress.research.runtime.shutil.disk_usage", lambda _path: Usage())
    monkeypatch.setattr(
        "cotcompress.research.runtime.urllib.request.urlopen",
        lambda *args, **kwargs: pytest.fail("no debe abrir red sin espacio suficiente"),
    )
    job = setup.start_model_download({"profile_id": DEFAULT_MODEL_PROFILE_ID})
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        current = store.get_setup_job(job["id"])
        if current["state"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert current["state"] == "failed"
    assert "espacio insuficiente" in current["error_json"]["message"]


def test_model_download_resolves_artifact_from_server_registry(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    setup = SetupManager(settings, store)
    captured = {}

    def no_spawn(resource, job_id, target, request):
        captured.update(resource=resource, job_id=job_id, target=target, request=request)

    monkeypatch.setattr(setup, "_spawn", no_spawn)
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    job = setup.start_model_download(
        {
            "profile_id": profile["id"],
            "url": "https://attacker.invalid/model.gguf",
            "filename": "attacker.gguf",
        }
    )

    assert captured["resource"] == f"model:{profile['id']}"
    assert captured["request"] == {
        "profile_id": profile["id"],
        "url": profile["download_url"],
        "filename": profile["filename"],
    }
    assert job["request_json"] == captured["request"]


def test_readiness_requires_one_verified_profile_not_every_profile(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    runtime = RuntimeManager(settings)
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    payload = b"abc"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(profile, "expected_size_bytes", len(payload))
    monkeypatch.setitem(profile, "sha256", digest)
    target = settings.model_dir / profile["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    atomic_write_json(
        target.with_suffix(target.suffix + ".manifest.json"),
        {
            "profile_id": profile["id"],
            "size_bytes": len(payload),
            "mtime_ns": target.stat().st_mtime_ns,
            "sha256": digest,
        },
    )

    readiness = build_readiness(settings, runtime)
    checks = {check["id"]: check for check in readiness["checks"]}
    assert checks["model"]["status"] == "ready"
    assert checks[f"model:{profile['id']}"]["status"] == "ready"
    assert checks[f"model:{DEFAULT_MODEL_PROFILE_ID}"]["status"] == "warning"
    assert {model["profile_id"] for model in readiness["models"]} == set(MODEL_PROFILES)
    assert not any("ningún GGUF" in blocker for blocker in readiness["blockers"])


def test_readiness_uses_cell_memory_gate_after_model_is_loaded(tmp_path, monkeypatch):
    settings = replace(
        _settings(tmp_path),
        memory_load_min_gb=24,
        memory_cell_min_gb=5,
    )
    runtime = RuntimeManager(settings)
    monkeypatch.setattr(
        MemoryProbe,
        "sample",
        staticmethod(
            lambda: {
                "total_gb": 36.0,
                "available_gb": 10.0,
                "pressure_free_percent": 27.8,
            }
        ),
    )
    runtime._state.update(state="running", managed=True, profile=MODEL_PROFILE)

    loaded = build_readiness(settings, runtime)
    loaded_memory = next(check for check in loaded["checks"] if check["id"] == "memory")
    assert loaded_memory["status"] == "ready"
    assert "mínimo 5 GiB para ejecutar una celda" in loaded_memory["detail"]

    runtime._state.update(state="stopped", managed=False)
    stopped = build_readiness(settings, runtime)
    stopped_memory = next(check for check in stopped["checks"] if check["id"] == "memory")
    assert stopped_memory["status"] == "blocked"
    assert "mínimo 24 GiB para cargar el modelo" in stopped_memory["detail"]


def test_manual_verified_path_survives_stop_and_remains_ready(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    runtime = RuntimeManager(settings)
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    model = tmp_path / "manual" / "renamed.gguf"
    model.parent.mkdir()
    payload = b"manual-model"
    model.write_bytes(payload)
    monkeypatch.setitem(profile, "expected_size_bytes", len(payload))
    monkeypatch.setitem(profile, "sha256", hashlib.sha256(payload).hexdigest())
    runtime._verify_model(model, profile)
    runtime._state.update(
        state="running",
        managed=True,
        pid=987654,
        model_path=str(model),
        profile=profile,
        template_validation={"ok": True},
    )
    monkeypatch.setattr(runtime, "_health", lambda: False)
    monkeypatch.setattr("cotcompress.research.runtime._pid_alive", lambda _pid: False)

    runtime.stop()

    assert runtime.model_path(profile["id"]) == model.resolve()
    readiness = build_readiness(settings, runtime)
    selected = next(item for item in readiness["models"] if item["profile_id"] == profile["id"])
    assert selected["status"] == "ready"
    assert selected["path"] == str(model.resolve())


def test_stale_verification_manifest_rehashes_and_rewrites_identity(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    model = tmp_path / "model.gguf"
    payload = b"verified"
    model.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(profile, "expected_size_bytes", len(payload))
    monkeypatch.setitem(profile, "sha256", digest)
    manifest_path = model.with_suffix(".gguf.manifest.json")
    atomic_write_json(
        manifest_path,
        {
            "path": str(model),
            "size_bytes": len(payload),
            "mtime_ns": model.stat().st_mtime_ns,
            "sha256": digest,
            "profile_id": profile["id"],
            "revision": "stale-revision",
        },
    )
    calls = []

    def hash_file(path):
        calls.append(Path(path))
        return digest

    monkeypatch.setattr("cotcompress.research.runtime.sha256_file", hash_file)
    runtime._verify_model(model, profile)

    rewritten = json.loads(manifest_path.read_text())
    assert calls == [model.resolve()]
    assert rewritten["revision"] == profile["revision"]
    assert rewritten["ctime_ns"] == model.stat().st_ctime_ns
    assert rewritten["st_dev"] == model.stat().st_dev
    assert rewritten["st_ino"] == model.stat().st_ino


def test_broker_uses_runtime_profile_alias_without_restart(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    runtime = RuntimeManager(settings)
    profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    runtime._state["profile"] = profile
    broker = ModelBroker(settings, runtime)
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {"content": "<think>razono</think>respondo"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            }

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            captured["url"] = url
            captured["payload"] = json
            return Response()

    monkeypatch.setattr("cotcompress.research.broker.httpx.AsyncClient", Client)
    result = asyncio.run(
        broker._call_llama(
            BrokerChatRequest(
                actor="playground",
                messages=[
                    {"role": "user", "content": "hola"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"query":"ARG_SENTINEL"}',
                                },
                            }
                        ],
                    },
                    {"role": "tool", "content": "resultado"},
                ],
            )
        )
    )
    assert captured["payload"]["model"] == profile["id"]
    assert captured["payload"]["messages"][1]["tool_calls"][0]["function"][
        "arguments"
    ] == {"query": "ARG_SENTINEL"}
    assert "seed" not in captured["payload"]
    assert result["model_profile_id"] == profile["id"]


def test_broker_rejects_runtime_profile_different_from_run_manifest(tmp_path):
    settings = _settings(tmp_path)
    runtime = RuntimeManager(settings)
    loaded = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    runtime._state["profile"] = loaded
    runtime.status = lambda: {"healthy": True, "profile": loaded}
    broker = ModelBroker(settings, runtime)
    run_dir = settings.artifact_root / "run"
    atomic_write_json(run_dir / "manifest.json", {"model": MODEL_PROFILE})

    with pytest.raises(RuntimeError, match="model mismatch"):
        asyncio.run(
            broker._call_llama(
                BrokerChatRequest(
                    run_id="run",
                    actor="agent",
                    messages=[{"role": "user", "content": "hola"}],
                )
            )
        )


def test_run_manifest_freezes_loaded_profile_not_global_default(tmp_path):
    service = ResearchService(_settings(tmp_path))
    try:
        profile = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
        service.runtime._state["profile"] = profile
        experiment = service.create_experiment(_config())
        launched = service.launch_run(experiment["id"])
        manifest = launched["manifest"]
        assert manifest["model"]["id"] == profile["id"]
        assert manifest["model"]["sha256"] == profile["sha256"]
    finally:
        service.shutdown()


def test_runtime_mutation_is_blocked_while_run_owns_model(monkeypatch):
    class Service:
        def list_runs(self):
            return [{"id": "run-active", "state": "running"}]

    monkeypatch.setattr(research_api, "get_research_service", lambda: Service())
    with pytest.raises(HTTPException) as exc:
        research_api._ensure_runtime_mutable()
    assert exc.value.status_code == 409
    assert "run-active" in str(exc.value.detail)


def test_real_preflight_rejects_model_switched_after_manifest_freeze(tmp_path, monkeypatch):
    runtime = RuntimeManager(_settings(tmp_path))
    dense = MODEL_PROFILES["qwen3.5-27b-claude-opus-q4-k-m"]
    monkeypatch.setattr(
        runtime,
        "status",
        lambda: {
            "healthy": True,
            "profile": dense,
            "model_path": "/tmp/model-27b.gguf",
        },
    )

    class Store:
        def update_run(self, run_id, **values):
            return {"id": run_id, **values}

    scheduler = ResearchScheduler(
        settings=_settings(tmp_path),
        store=Store(),
        runtime=runtime,
        emit=lambda *args: {},
    )
    run = {
        "id": "run",
        "manifest_json": {
            "experiment": {"execution_mode": "real"},
            "model": MODEL_PROFILE,
        },
    }
    with pytest.raises(RuntimeError, match="model mismatch"):
        scheduler._preflight(run)


def test_fake_run_is_incremental_persistent_and_reported(tmp_path):
    service = ResearchService(_settings(tmp_path))
    try:
        experiment = service.create_experiment(_config())
        validation = service.validate_experiment(experiment["id"])
        assert validation.valid
        assert validation.total_cells == 2

        launched = service.launch_run(experiment["id"])
        run = _wait(service, launched["id"], {"completed"})
        assert run["progress"]["fraction"] == 1
        assert {cell["state"] for cell in run["cells"]} == {"ok"}

        artifact = Path(run["artifact_dir"])
        assert (artifact / "manifest.json").exists()
        assert (artifact / "metrics.json").exists()
        assert (artifact / "runs.jsonl").exists()
        assert (artifact / "report.html").exists()
        assert (artifact / "events.jsonl").exists()
        assert len(list((artifact / "figures").glob("*.svg"))) == 6

        metrics = service.metrics(run["id"])
        assert metrics["gate"]["status"] == "diagnostic"
        assert "runner fake" in metrics["gate"]["reasons"][0]
        assert metrics["by_benchmark"]["mtr_bench"]["paired_vs_baseline"]["full_cot"]["n_pairs"] == 1
        assert service.report(run["id"])["ready"] is True

        trace = service.trace(run["id"], run["cells"][0]["id"])
        assert len(trace["turns"]) == 3
        assert trace["record"]["fidelity_pass"] is True
        events = service.store.list_events(run["id"])
        assert events[-1]["type"] == "run_state"
        assert events[-1]["payload"]["state"] == "completed"
    finally:
        service.shutdown()


def test_fidelity_failure_stops_run_before_following_cells(tmp_path):
    service = ResearchService(_settings(tmp_path))
    try:
        config = _config(
            strategies=[
                {"id": "answer_only", "params": {"force_fidelity_failure": True}},
                {"id": "full_cot", "params": {"force_fidelity_failure": True}},
            ]
        )
        experiment = service.create_experiment(config)
        run = service.launch_run(experiment["id"])
        failed = _wait(service, run["id"], {"failed"})
        assert failed["completed_cells"] == 1
        assert failed["total_cells"] == 2
        assert failed["error"]["type"] == "scientific_gate"
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    "result",
    [
        {
            "status": "error",
            "fidelity_pass": False,
            "error_type": "terminal_bench_fidelity_error",
            "error_message": "reasoning leaked into answer_only",
        },
        {
            "status": "error",
            "fidelity_pass": None,
            "error_type": "RuntimeError",
            "error_message": "template canary absent from /apply-template",
        },
    ],
)
def test_fatal_scientific_errors_are_classified(result):
    assert _fatal_scientific_error(result)


def test_ordinary_task_error_is_not_a_fatal_scientific_error():
    assert _fatal_scientific_error(
        {
            "status": "error",
            "fidelity_pass": None,
            "error_type": "tool_timeout",
            "error_message": "single benchmark task timed out",
        }
    ) is None


def test_pause_after_current_cell_then_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("COTCOMPRESS_FAKE_CELL_DELAY", "0.06")
    service = ResearchService(_settings(tmp_path))
    try:
        config = _config(
            benchmarks=[
                {
                    "id": "mtr_bench",
                    "preset": "manual",
                    "task_ids": ["a", "b", "c"],
                }
            ]
        )
        experiment = service.create_experiment(config)
        run = service.launch_run(experiment["id"])
        _wait(service, run["id"], {"running"})
        service.pause_run(run["id"])
        paused = _wait(service, run["id"], {"paused"})
        assert 0 < paused["completed_cells"] < paused["total_cells"]
        service.resume_run(run["id"])
        completed = _wait(service, run["id"], {"completed"})
        assert completed["completed_cells"] == completed["total_cells"]
    finally:
        service.shutdown()


def test_cancel_marks_remaining_cells_without_losing_completed(tmp_path, monkeypatch):
    monkeypatch.setenv("COTCOMPRESS_FAKE_CELL_DELAY", "0.08")
    service = ResearchService(_settings(tmp_path))
    try:
        config = _config(
            benchmarks=[
                {
                    "id": "mtr_bench",
                    "preset": "manual",
                    "task_ids": ["a", "b", "c", "d"],
                }
            ]
        )
        experiment = service.create_experiment(config)
        run = service.launch_run(experiment["id"])
        _wait(service, run["id"], {"running"})
        service.cancel_run(run["id"])
        cancelled = _wait(service, run["id"], {"cancelled"})
        assert cancelled["progress"]["cancelled"] > 0
        assert cancelled["current_cell_id"] is None
    finally:
        service.shutdown()


def test_recovery_requeues_interrupted_cell_and_adopts_atomic_result(tmp_path):
    settings = _settings(tmp_path)
    store = ResearchStore(settings.database_path)
    config = _config().model_dump(mode="json")
    store.create_experiment("exp", config)
    artifact = settings.artifact_root / "run"
    cell_dir = artifact / "cells" / "cell"
    result = {
        "schema_version": 2,
        "status": "ok",
        "benchmark": "mtr_bench",
        "task_id": "fixture-bitquery-1",
        "strategy_id": "answer_only",
        "seed": 0,
        "success": True,
        "score": 1,
        "fidelity_pass": True,
        "turns": [],
    }
    atomic_write_json(cell_dir / "result.json", result)
    manifest = {"experiment": config, "model": MODEL_PROFILE, "protocol": "message_history_v3"}
    store.create_run(
        run={
            "id": "run",
            "experiment_id": "exp",
            "state": "running",
            "manifest_hash": "hash",
            "manifest_json": manifest,
            "artifact_dir": str(artifact),
        },
        cells=[
            {
                "id": "cell",
                "group_id": "group",
                "ordinal": 0,
                "benchmark": "mtr_bench",
                "task_id": "fixture-bitquery-1",
                "strategy_id": "answer_only",
                "seed": 0,
                "state": "running",
                "spec_json": {
                    "strategy": {"id": "answer_only", "kind": "canonical", "params": {}},
                    "execution_mode": "fake",
                    "artifact_dir": str(cell_dir),
                },
            }
        ],
    )
    service = ResearchService(settings)
    try:
        recovered = _wait(service, "run", {"completed"})
        assert recovered["cells"][0]["attempt"] == 1
        warnings = [event for event in service.store.list_events("run") if event["type"] == "warning"]
        assert {event["payload"]["code"] for event in warnings} >= {
            "server_recovery",
            "adopted_atomic_result",
        }
    finally:
        service.shutdown()


def test_broker_freezes_first_turn_replays_and_rejects_mismatch(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    runtime = RuntimeManager(settings)
    broker = ModelBroker(settings, runtime)
    calls = 0

    async def fake_call(request):
        nonlocal calls
        calls += 1
        return {
            "content": "done",
            "reasoning": "reason",
            "logical_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "timings": {},
            "cache_n": 0,
            "prompt_n": 10,
            "latency_ms": 1,
        }

    monkeypatch.setattr(broker, "_call_llama", fake_call)
    request = BrokerChatRequest(
        run_id="run",
        cell_id="cell-a",
        group_id="group",
        actor="agent",
        turn_index=0,
        messages=[{"role": "user", "content": "same"}],
    )
    first = asyncio.run(broker.chat(request))
    replay = asyncio.run(broker.chat(request.model_copy(update={"cell_id": "cell-b"})))
    assert calls == 1
    assert first["replayed"] is False
    assert replay["replayed"] is True
    assert replay["physical_usage"]["total_tokens"] == 0
    assert replay["logical_usage"]["total_tokens"] == 15

    mismatch = request.model_copy(
        update={"cell_id": "cell-c", "messages": [{"role": "user", "content": "different"}]}
    )
    with pytest.raises(RuntimeError, match="fidelity gate"):
        asyncio.run(broker.chat(mismatch))


def test_broker_checks_exact_reasoning_payload_with_apply_template(tmp_path):
    broker = ModelBroker(_settings(tmp_path), RuntimeManager(_settings(tmp_path)))

    class Response:
        def __init__(self, prompt):
            self.prompt = prompt

        def raise_for_status(self):
            return None

        def json(self):
            return {"prompt": self.prompt}

    class Client:
        def __init__(self):
            self.payloads = []

        async def post(self, _url, json):
            self.payloads.append(json)
            reasoning = "\n".join(
                str(message.get("reasoning_content") or "")
                for message in json["messages"]
            )
            arguments = "\n".join(
                str(tool_call["function"]["arguments"])
                for message in json["messages"]
                for tool_call in message.get("tool_calls") or []
            )
            return Response(f"rendered::<think>\n{reasoning}\n</think>\n{arguments}")

    full = BrokerChatRequest(
        run_id="run",
        cell_id="cell",
        group_id="group",
        actor="agent",
        turn_index=1,
        strategy_id="full_cot",
        messages=[
            {"role": "user", "content": "primero"},
            {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "AZUL",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"query":"ARG_SENTINEL"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "resultado"},
            {"role": "user", "content": "¿cuál?"},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )
    client = Client()
    gate = asyncio.run(broker._verify_template_payload(full, client))
    assert gate["ok"] is True
    assert gate["expected_reasoning_blocks"] == 1
    assert client.payloads[0]["tools"] == full.tools
    assert client.payloads[0]["messages"][1]["tool_calls"][0]["function"][
        "arguments"
    ] == {"query": "ARG_SENTINEL"}

    leaked = full.model_copy(update={"strategy_id": "answer_only"})
    with pytest.raises(RuntimeError, match="reasoning_content inesperado"):
        asyncio.run(broker._verify_template_payload(leaked, Client()))

    class UntaggedClient:
        async def post(self, _url, json):
            return Response("rendered::AZUL")

    with pytest.raises(RuntimeError, match="sacó del bloque think"):
        asyncio.run(broker._verify_template_payload(full, UntaggedClient()))


def test_scientific_tool_arguments_reject_invalid_json_without_mutating_input(tmp_path):
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{broken"},
                }
            ],
        }
    ]
    with pytest.raises(RuntimeError, match=r"fidelity tool arguments: .*JSON inválido"):
        normalize_openai_tool_arguments(messages, strict=True)
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == "{broken"

    mapping_messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": {"query": "ARG_SENTINEL"},
                    },
                }
            ],
        }
    ]
    normalized = normalize_openai_tool_arguments(mapping_messages, strict=True)
    assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {
        "query": "ARG_SENTINEL"
    }
    assert mapping_messages[0]["tool_calls"][0]["function"]["arguments"] == {
        "query": "ARG_SENTINEL"
    }

    broker = ModelBroker(_settings(tmp_path), RuntimeManager(_settings(tmp_path)))

    class UnusedClient:
        async def post(self, _url, json):  # pragma: no cover - debe fallar antes
            raise AssertionError(json)

    request = BrokerChatRequest(
        run_id="scientific-run",
        actor="agent",
        strategy_id="full_cot",
        messages=messages,
    )
    with pytest.raises(RuntimeError, match=r"fidelity tool arguments: .*JSON inválido"):
        asyncio.run(broker._verify_template_payload(request, UnusedClient()))


def test_http_api_crud_run_sse_compare_and_report(tmp_path, monkeypatch):
    service = reset_research_service_for_tests(_settings(tmp_path))
    with TestClient(app) as client:
        body = _config().model_dump(mode="json")
        created = client.post("/api/research/experiments", json=body)
        assert created.status_code == 201
        experiment_id = created.json()["id"]
        assert client.patch(
            f"/api/research/experiments/{experiment_id}", json={"notes": "editado"}
        ).json()["config"]["notes"] == "editado"
        validation = client.post(
            f"/api/research/experiments/{experiment_id}/validate"
        ).json()
        assert validation["valid"] is True
        launched = client.post(f"/api/research/experiments/{experiment_id}/runs")
        assert launched.status_code == 202
        run_id = launched.json()["id"]
        _wait(service, run_id, {"completed"})

        detail = client.get(f"/api/research/runs/{run_id}").json()
        assert len(detail["cells"]) == 2
        report_payload = client.get(f"/api/research/runs/{run_id}/report").json()
        assert report_payload["artifacts"]["results_download_url"].endswith(
            "/results?download=true"
        )
        assert report_payload["artifacts"]["html_download_url"].endswith(
            "format=html&download=true"
        )
        artifact_dir = Path(detail["artifact_dir"])
        (artifact_dir / "report.html").unlink()
        assert client.get(f"/api/research/runs/{run_id}/report?format=html").text.startswith(
            "<!doctype html>"
        )
        assert (artifact_dir / "report.html").is_file()

        outside = tmp_path / "outside-secret.txt"
        outside.write_text("esto no pertenece al bundle")
        (artifact_dir / "external-secret.txt").symlink_to(outside)
        export_before_downloads = client.get(f"/api/research/runs/{run_id}/export")
        assert export_before_downloads.status_code == 200

        results_download = client.get(
            f"/api/research/runs/{run_id}/results?download=true"
        )
        assert results_download.status_code == 200
        assert results_download.headers["content-type"].startswith("application/json")
        assert results_download.headers["content-disposition"] == (
            f'attachment; filename="cotcompress-{run_id}-results.json"'
        )
        assert len(results_download.json()["records"]) == 2
        assert "artifact_dir" not in results_download.json()

        html_download = client.get(
            f"/api/research/runs/{run_id}/report?format=html&download=true"
        )
        assert html_download.headers["content-type"].startswith("text/html")
        assert html_download.headers["content-disposition"] == (
            f'attachment; filename="cotcompress-{run_id}-report.html"'
        )
        assert html_download.text.startswith("<!doctype html>")

        markdown_download = client.get(
            f"/api/research/runs/{run_id}/report?format=markdown&download=true"
        )
        assert markdown_download.headers["content-type"].startswith("text/markdown")
        assert markdown_download.headers["content-disposition"] == (
            f'attachment; filename="cotcompress-{run_id}-report.md"'
        )
        assert markdown_download.text.startswith("# CoT-Compress Pro")

        json_download = client.get(
            f"/api/research/runs/{run_id}/report?format=json&download=true"
        )
        assert json_download.headers["content-type"].startswith("application/json")
        assert json_download.headers["content-disposition"] == (
            f'attachment; filename="cotcompress-{run_id}-report.json"'
        )
        assert json_download.json()["run_id"] == run_id
        figure = client.get(
            f"/api/research/runs/{run_id}/artifacts/figures/01_score_ci.svg"
        )
        assert figure.status_code == 200
        assert figure.text.startswith("<svg")
        export_after_downloads = client.get(f"/api/research/runs/{run_id}/export")
        assert export_after_downloads.headers["content-disposition"] == (
            f'attachment; filename="cotcompress-{run_id}.zip"'
        )
        assert hashlib.sha256(export_before_downloads.content).digest() == hashlib.sha256(
            export_after_downloads.content
        ).digest()
        with zipfile.ZipFile(io.BytesIO(export_after_downloads.content)) as archive:
            names = set(archive.namelist())
            bundle_manifest = json.loads(archive.read("bundle_manifest.json"))
            for entry in bundle_manifest["files"]:
                payload = archive.read(entry["path"])
                assert len(payload) == entry["bytes"]
                assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        assert {entry["path"] for entry in bundle_manifest["files"]} == names - {
            "bundle_manifest.json"
        }
        assert {
            "manifest.json",
            "metrics.json",
            "results.json",
            "report.html",
            "report.md",
            "bundle_manifest.json",
        } <= names
        assert "external-secret.txt" not in names

        real_zip_file = zipfile.ZipFile

        class MutatingZipFile(real_zip_file):
            def __enter__(self):
                (artifact_dir / "late.json").write_text('{"late": true}\n')
                (artifact_dir / "metrics.json").write_text('{"mutated": true}\n')
                return super().__enter__()

        with monkeypatch.context() as patch:
            patch.setattr("cotcompress.research.service.zipfile.ZipFile", MutatingZipFile)
            raced_export = client.get(f"/api/research/runs/{run_id}/export")
        assert raced_export.status_code == 200
        with real_zip_file(io.BytesIO(raced_export.content)) as archive:
            raced_names = set(archive.namelist())
            raced_manifest = json.loads(archive.read("bundle_manifest.json"))
            assert {entry["path"] for entry in raced_manifest["files"]} == raced_names - {
                "bundle_manifest.json"
            }
            for entry in raced_manifest["files"]:
                payload = archive.read(entry["path"])
                assert len(payload) == entry["bytes"]
                assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
        assert "late.json" not in raced_names
        with client.stream("GET", f"/api/research/runs/{run_id}/events") as response:
            payload = "".join(response.iter_text())
        assert "event: run_created" in payload
        assert "event: run_state" in payload

        second = client.post(f"/api/research/experiments/{experiment_id}/runs").json()["id"]
        _wait(service, second, {"completed"})
        comparison = client.get(
            "/api/research/compare", params=[("run_id", run_id), ("run_id", second)]
        ).json()
        assert comparison["compatible"] is True
        assert comparison["paired_enabled"] is True

        second_manifest = service.store.get_run(second)["manifest_json"]
        second_manifest["model"]["chat_template"] = {
            **second_manifest["model"]["chat_template"],
            "source_sha256": "different-template",
        }
        with service.store.transaction() as connection:
            connection.execute(
                "UPDATE runs SET manifest_json=? WHERE id=?",
                (json.dumps(second_manifest), second),
            )
        incompatible = client.get(
            "/api/research/compare", params=[("run_id", run_id), ("run_id", second)]
        ).json()
        assert incompatible["paired_enabled"] is False
        assert "chat_template" in incompatible["confounders"]


def test_downloads_wait_for_a_terminal_run(tmp_path, monkeypatch):
    monkeypatch.setenv("COTCOMPRESS_FAKE_CELL_DELAY", "0.08")
    service = reset_research_service_for_tests(_settings(tmp_path))
    with TestClient(app) as client:
        config = _config(
            benchmarks=[
                {
                    "id": "mtr_bench",
                    "preset": "manual",
                    "task_ids": ["a", "b", "c", "d"],
                }
            ]
        )
        experiment = client.post(
            "/api/research/experiments", json=config.model_dump(mode="json")
        ).json()
        run_id = client.post(f"/api/research/experiments/{experiment['id']}/runs").json()["id"]
        _wait(service, run_id, {"running"})

        for endpoint in (
            f"/api/research/runs/{run_id}/results?download=true",
            f"/api/research/runs/{run_id}/report?format=html&download=true",
            f"/api/research/runs/{run_id}/export",
        ):
            response = client.get(endpoint)
            assert response.status_code == 409
            assert "termina la corrida" in response.json()["detail"]

        _wait(service, run_id, {"completed"})
        assert client.get(f"/api/research/runs/{run_id}/export").status_code == 200


def test_import_normalized_bundle_is_retained_as_diagnostic(tmp_path):
    source = tmp_path / "bundle"
    (source / "traces").mkdir(parents=True)
    (source / "manifest.json").write_text(
        json.dumps({"provenance": {"commit": "abc", "protocol_version": 1}})
    )
    (source / "traces" / "runs.json").write_text(
        json.dumps(
            [
                {
                    "benchmark": "tau2-airline",
                    "arm": "preserve",
                    "task_id": "7",
                    "status": "ok",
                    "reward": 1,
                    "success": 1,
                    "memory": {"input_tokens_total": 100, "output_tokens_total": 20},
                    "latency": {"duration_sec": 2.5},
                },
                {
                    "benchmark": "tau2-airline",
                    "arm": "visible_history",
                    "task_id": "7",
                    "status": "truncated",
                    "reward": 0,
                    "success": 0,
                },
            ]
        )
    )
    service = ResearchService(_settings(tmp_path / "service"))
    try:
        run = service.import_bundle(
            {"path": str(source), "label": "Legacy", "benchmark": None, "model": "old", "provenance": {}}
        )
        assert run["state"] == "completed_with_errors"
        assert {cell["strategy_id"] for cell in run["cells"]} == {"full_cot", "answer_only"}
        metrics = service.metrics(run["id"])
        assert metrics["gate"]["status"] == "diagnostic"
        assert any("importada" in reason for reason in metrics["gate"]["reasons"])
        assert service.results(run["id"])["status_counts"] == {"ok": 1, "truncated": 1}
    finally:
        service.shutdown()


def test_optional_narrative_accepts_only_known_metric_ids_and_no_free_numbers(tmp_path, monkeypatch):
    service = ResearchService(_settings(tmp_path))
    try:
        experiment = service.create_experiment(_config())
        run = service.launch_run(experiment["id"])
        _wait(service, run["id"], {"completed"})
        monkeypatch.setattr(service.runtime, "status", lambda *args, **kwargs: {"healthy": True})
        metric_id = next(
            key
            for key in (
                f"{benchmark}.{strategy}.mean_score"
                for benchmark, rows in service.metrics(run["id"])["by_benchmark"].items()
                for strategy in rows["by_strategy"]
            )
        )

        async def good(_request):
            return {
                "content": json.dumps(
                    {
                        "executive_summary": "La corrida muestra diferencias descriptivas.",
                        "findings": [{"metric_id": metric_id, "text": "Este brazo presenta el valor observado más alto."}],
                        "caveats": ["La evidencia es diagnóstica."],
                        "next_steps": ["Repetir con tareas reales."],
                    }
                )
            }

        monkeypatch.setattr(service.broker, "chat", good)
        narrative = asyncio.run(service.generate_narrative(run["id"]))
        assert narrative["findings"][0]["metric_id"] == metric_id
        assert (Path(run["artifact_dir"]) / "narrative.json").exists()

        async def bad(_request):
            return {
                "content": json.dumps(
                    {
                        "executive_summary": "Mejoró un 99 por ciento.",
                        "findings": [{"metric_id": "invented", "text": "Ganó."}],
                        "caveats": [],
                        "next_steps": [],
                    }
                )
            }

        monkeypatch.setattr(service.broker, "chat", bad)
        with pytest.raises(ValueError):
            asyncio.run(service.generate_narrative(run["id"]))
    finally:
        service.shutdown()
