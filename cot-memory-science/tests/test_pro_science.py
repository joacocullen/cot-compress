import hashlib
import http.server
import io
import json
import shlex
import sys
import threading
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import pytest

from cotmem.pro.adapters import AdapterBlocked, load_adapter, probe_adapters
from cotmem.pro.artifacts import ArtifactConflictError, AtomicArtifactStore
from cotmem.pro.catalog import (
    BENCHMARKS,
    VALIDATED_MODEL_PROFILE,
    build_cells,
    compare_manifests,
    get_catalog,
    materialize_preset,
)
from cotmem.pro.message_history import apply_message_history_v3, verify_native_template
from cotmem.pro.metrics import aggregate_pro_metrics, mcnemar_exact_binary
from cotmem.pro.report import build_report_bundle
from cotmem.pro.schema import (
    CellResult,
    CustomStrategySnapshot,
    ExperimentManifest,
    FidelityCheck,
    ModelCallStat,
)
from cotmem.pro.worker import run_cell_spec, run_worker


def _manifest(
    *,
    benchmarks=("mtr_bench",),
    task_ids=None,
    strategies=("answer_only", "full_cot"),
    seeds=(0,),
):
    task_ids = task_ids or {benchmark: (f"{benchmark}-task-1",) for benchmark in benchmarks}
    return ExperimentManifest(
        run_id="run_test_pro",
        experiment_name="Pro scientific test",
        created_at="2026-07-11T00:00:00Z",
        model=dict(VALIDATED_MODEL_PROFILE),
        runtime={
            "backend": "llama.cpp",
            "llama_version": "test",
            "args": ["--ctx-size", "65536", "--parallel", "1"],
        },
        benchmarks=tuple(benchmarks),
        task_ids={key: tuple(value) for key, value in task_ids.items()},
        strategies=tuple(strategies),
        seeds=tuple(seeds),
        git_commit="abc123",
        upstream_commits={
            benchmark: get_catalog()["benchmarks"][BENCHMARKS.index(benchmark)]["upstream_commit"]
            for benchmark in benchmarks
        },
        metadata={"user_sim_model": VALIDATED_MODEL_PROFILE["model_id"]},
    )


def _result(cell, *, score, success, cache_n=80, prompt_n=20, status="ok", synthetic=False):
    expected = cell.strategy not in {"answer_only", "discard"}
    fidelity = FidelityCheck(
        template_verified=True,
        first_turn_match=True,
        reasoning_leak=False,
        expected_reasoning=expected,
        observed_reasoning=expected,
        first_turn_trace_hash="same-first-turn",
    )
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
        success=success if status == "ok" else None,
        score=score if status == "ok" else None,
        official_score=score if status == "ok" else None,
        calls=(
            ModelCallStat(
                actor="agent",
                prompt_tokens=100,
                completion_tokens=20,
                cache_n=cache_n,
                prompt_n=prompt_n,
                ttft_ms=50,
                prefill_ms=40,
                decode_ms=100,
                total_ms=150,
                context_tokens=120,
            ),
        ),
        turns=({"turn_idx": 0, "action_type": "final"},),
        turn_count=1,
        step_count=1,
        peak_context_tokens=120,
        wall_time_ms=200,
        error_type="test_error" if status != "ok" else "",
        error_message="boom" if status != "ok" else "",
        metadata={"synthetic": synthetic},
    )


class _FakeResearchHandler(http.server.BaseHTTPRequestHandler):
    requests = []
    frozen = {}

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/apply-template"):
            preserve = bool((payload.get("chat_template_kwargs") or {}).get("preserve_thinking"))
            rendered = []
            for message in payload.get("messages") or []:
                content = str(message.get("content") or "")
                if preserve and message.get("reasoning_content"):
                    content = str(message["reasoning_content"]) + "\n" + content
                rendered.append(content)
            self._json({"prompt": "\n".join(rendered)})
            return
        type(self).requests.append(payload)
        actor = payload.get("actor")
        if actor == "compressor":
            body = self._response(payload, content="compressed memory", reasoning="")
            self._json(body)
            return
        if actor == "user_sim":
            user_turn = int(payload.get("turn_index") or 0)
            content = {
                0: "I want to cancel reservations XEHM4B and 59XX6W.",
                1: "My user id is daiki_muller_1116.",
            }.get(user_turn, "###STOP###")
            self._json(
                self._response(
                    payload,
                    content=content,
                    reasoning=f"simulate user turn {user_turn}",
                )
            )
            return
        all_text = "\n".join(str(message.get("content") or "") for message in payload["messages"])
        last = str(payload["messages"][-1].get("content") or "")
        if "Bitwise Query Game" in all_text:
            content = "My Answer: 1 2 0" if "Environment feedback:" in last else "My Query: XOR 1 2"
        elif "phone sandbox" in all_text:
            if "cellular_enabled: false" in last and "Initial cellular" not in last:
                content = 'TOOL: set_cellular_service_status({"enabled": true})'
            elif "cellular_enabled set to true" in last:
                content = 'TOOL: search_contacts({"name": "Fredrik Thordendal"})'
            elif last.startswith("contacts:"):
                content = 'TOOL: send_message({"contact_id": "fredrik_thordendal", "content": "How\'s the new album coming along"})'
            elif "message sent" in last:
                content = "FINAL: Message sent."
            else:
                content = "TOOL: get_cellular_service_status({})"
        else:
            content = (
                "Please provide your user id."
                if int(payload.get("turn_index") or 0) == 0
                else "I cannot complete the request without checking the reservations."
            )
        body = self._response(
            payload,
            content=content,
            reasoning=f"remember state turn {payload.get('turn_index', 0)}",
        )
        if payload.get("freeze_first_turn") and payload.get("turn_index") == 0:
            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "messages": payload["messages"],
                        "seed": payload.get("seed"),
                        "temperature": payload.get("temperature"),
                        "max_tokens": payload.get("max_tokens"),
                        "think": payload.get("think"),
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            previous = type(self).frozen.get(payload["group_id"])
            if previous:
                assert previous[0] == fingerprint
                body = {**previous[1], "replayed": True, "physical_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            else:
                type(self).frozen[payload["group_id"]] = (fingerprint, body)
        self._json(body)

    def _response(self, payload, *, content, reasoning):
        prompt_tokens = max(1, sum(len(str(message.get("content") or "").split()) for message in payload["messages"]))
        completion_tokens = max(1, len((content + " " + reasoning).split()))
        request_hash = hashlib.sha256(
            json.dumps(payload.get("messages"), sort_keys=True).encode()
        ).hexdigest()
        return {
            "content": content,
            "reasoning": reasoning,
            "raw_content": content,
            "had_explicit_reasoning": bool(reasoning),
            "logical_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "physical_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": {"prompt_ms": 4, "predicted_ms": 8, "predicted_per_second": 50},
            "cache_n": 5 if payload.get("turn_index") else 0,
            "prompt_n": prompt_tokens,
            "latency_ms": 12,
            "request_hash": request_hash,
            "replayed": False,
        }

    def _json(self, body):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_args):
        return


def _control_manifest(*, run_id, benchmark, tasks, strategies, base_url):
    return {
        "schema_version": 2,
        "run_id": run_id,
        "created_at": "2026-07-11T00:00:00Z",
        "protocol": "message_history_v3",
        "experiment": {
            "name": "Built-in broker smoke",
            "hypothesis": "test",
            "baseline": "answer_only",
            "seeds": [0],
            "benchmarks": [{"id": benchmark, "preset": "smoke"}],
            "strategies": strategies,
            "generation": {
                "max_tokens": 256,
                "max_turns": 8,
                "temperature": 0,
                "context_tokens": 65536,
                "compression_timeout_seconds": 10,
            },
            "execution_mode": "real",
            "protocol": "message_history_v3",
        },
        "expanded_tasks": {benchmark: list(tasks)},
        "model": {
            "id": "qwen3.6-35b-a3b-ud-q3-k-xl",
            "repository": VALIDATED_MODEL_PROFILE["repository"],
            "revision": VALIDATED_MODEL_PROFILE["revision"],
            "sha256": VALIDATED_MODEL_PROFILE["gguf_sha256"],
            "expected_size_bytes": VALIDATED_MODEL_PROFILE["size_bytes"],
            "quantization": VALIDATED_MODEL_PROFILE["quantization"],
            "context_size": 65536,
        },
        "llama_cpp": {
            "base_url": base_url,
            "model_broker_url": base_url + "/api/research/internal/model/chat",
            "command": ["llama-server"],
            "capabilities": {"ok": True},
        },
        "benchmarks": {
            benchmark: {
                "commit": get_catalog()["benchmarks"][BENCHMARKS.index(benchmark)]["upstream_commit"],
                "repo": "test",
            }
        },
        "product_git_commit": "abc",
    }


def _worker_spec(*, manifest, benchmark, task_id, strategy, cell_id, group_id, artifact_dir):
    return {
        "schema_version": 1,
        "manifest": manifest,
        "cell": {
            "id": cell_id,
            "cell_id": cell_id,
            "run_id": manifest["run_id"],
            "group_id": group_id,
            "ordinal": 0,
            "benchmark": benchmark,
            "task_id": task_id,
            "strategy": strategy,
            "seed": 0,
            "generation": manifest["experiment"]["generation"],
            "execution_mode": "real",
            "artifact_dir": str(artifact_dir),
        },
        "out_dir": str(artifact_dir.parent),
        "mode": "real",
    }


def test_catalog_pins_exact_model_and_commits():
    catalog = get_catalog()
    model = catalog["defaults"]["model"]
    assert model["revision"] == "d671c14ca65dc18b36542f62fe3cac78d9e942ed"
    assert model["gguf_sha256"] == "a832b9689925f1bd335bbe985cdfb06c36bf2cf268f4f8f6eceafa3ceb515617"
    assert model["size_bytes"] == 16845511648
    assert {row["benchmark_id"] for row in catalog["benchmarks"]} == set(BENCHMARKS)
    terminal = next(row for row in catalog["benchmarks"] if row["benchmark_id"] == "terminal_bench")
    assert terminal["real_adapter_status"] == "builtin_broker_runtime_gated"
    probes = probe_adapters()
    assert probes["mtr_bench"]["pro_ready"] is True
    assert probes["tool_sandbox_official"]["pro_ready"] is True
    assert probes["tau2_bench"]["pro_ready"] is False
    assert probes["terminal_bench"]["pro_ready"] is False
    with pytest.raises(RuntimeError, match="pinned checkout"):
        materialize_preset("mtr_bench", "validated")
    materialized = materialize_preset(
        "mtr_bench",
        "validated",
        task_provider=lambda benchmark, selector: [f"real-{index}" for index in range(12)],
    )
    assert materialized == tuple(f"real-{index}" for index in range(10))


def test_manifest_custom_snapshot_and_deterministic_cells():
    custom = CustomStrategySnapshot.from_code(
        strategy_id="custom:notes",
        name="Future notes",
        code="def compress(reasoning):\n    return reasoning[:80]\n",
    )
    manifest = replace(
        _manifest(strategies=("answer_only", "full_cot")),
        strategies=("answer_only", "full_cot", "custom:notes"),
        custom_strategies=(custom,),
    )
    manifest.validate()
    restored = ExperimentManifest.from_dict(manifest.to_dict())
    assert restored.digest == manifest.digest
    first = build_cells(manifest)
    second = build_cells(manifest)
    assert [cell.to_dict() for cell in first] == [cell.to_dict() for cell in second]
    assert len({cell.group_id for cell in first}) == 1
    assert {cell.arm_order for cell in first} == {0, 1, 2}


def test_message_history_v3_preserves_user_tool_and_only_transforms_reasoning():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user question"},
        {"role": "assistant", "content": "visible answer", "reasoning_content": "private cot"},
        {
            "role": "assistant",
            "content": "tool scaffolding",
            "reasoning_content": "tool cot",
            "tool_calls": [{"id": "one"}],
        },
        {"role": "tool", "content": "tool result", "tool_call_id": "one"},
    ]
    full = apply_message_history_v3(messages, strategy="preserve_thinking")
    answer = apply_message_history_v3(messages, strategy="visible_history")
    discard = apply_message_history_v3(messages, strategy="discard")
    seen = []

    def compressor(reasoning, strategy, context):
        seen.append((reasoning, strategy, dict(context)))
        return reasoning.upper()

    compressed = apply_message_history_v3(
        messages,
        strategy="summary",
        compressor=compressor,
        compression_context={"turn": 1},
    )
    assert full[2]["reasoning_content"] == "private cot"
    assert "reasoning_content" not in answer[2]
    assert [row["role"] for row in discard] == ["system", "user", "assistant", "tool"]
    assert discard[2]["content"] == ""
    assert compressed[2]["content"] == "visible answer"
    assert compressed[2]["reasoning_content"] == "PRIVATE COT"
    assert seen[0] == ("private cot", "summary", {"turn": 1})
    assert "visible answer" not in seen[0][0]
    assert messages[2]["reasoning_content"] == "private cot"  # input was not mutated


def test_native_template_gate_blocks_silent_reasoning_drop():
    def good_template(messages):
        return "\n".join(
            str(message.get("content", "")) + str(message.get("reasoning_content", ""))
            for message in messages
        )

    assert verify_native_template(good_template, strategy="full_cot").passed
    assert verify_native_template(good_template, strategy="answer_only").passed
    bad = verify_native_template(
        lambda messages: "\n".join(str(message.get("content", "")) for message in messages),
        strategy="full_cot",
    )
    assert not bad.passed
    assert "discarded" in bad.blocker


def test_atomic_store_is_resumable_and_refuses_changed_rows(tmp_path):
    manifest = _manifest()
    cells = build_cells(manifest)
    store = AtomicArtifactStore(tmp_path / "run")
    store.initialize(manifest, cells)
    first = cells[0]
    assert store.try_claim(first.cell_id)
    result = _result(first, score=0.5, success=False)
    store.write_cell_result(result)
    assert store.is_complete(first.cell_id)
    assert not (store.claims_dir / f"{first.cell_id}.lock").exists()
    with pytest.raises(ArtifactConflictError):
        store.write_cell_result(replace(result, score=0.8, official_score=0.8))
    store.rebuild_runs_jsonl()
    assert len((store.root / "runs.jsonl").read_text().splitlines()) == 1
    assert len((store.root / "model_calls.jsonl").read_text().splitlines()) == 1
    assert len((store.root / "turns.jsonl").read_text().splitlines()) == 1
    store.initialize(manifest, cells)  # exact resume is idempotent
    assert store.verify_integrity()["ok"]


def test_stale_pid_claim_is_recovered(tmp_path):
    manifest = _manifest()
    cells = build_cells(manifest)
    store = AtomicArtifactStore(tmp_path / "run")
    store.initialize(manifest, cells)
    claim = store.claims_dir / f"{cells[0].cell_id}.lock"
    claim.write_text("99999999")
    recovered = store.recover_stale_claims()
    assert claim.stem in recovered
    assert not claim.exists()


def test_metrics_use_valid_pairs_cluster_tasks_cache_and_mcnemar():
    manifest = _manifest(
        task_ids={"mtr_bench": ("task-a", "task-b")},
        strategies=("answer_only", "full_cot"),
        seeds=(0, 1),
    )
    cells = build_cells(manifest)
    records = []
    for cell in cells:
        task_success = cell.task_id == "task-b"
        if cell.strategy == "full_cot":
            records.append(_result(cell, score=1.0, success=True, cache_n=80, prompt_n=20))
        else:
            records.append(
                _result(cell, score=1.0 if task_success else 0.0, success=task_success, cache_n=40, prompt_n=60)
            )
    metrics = aggregate_pro_metrics(records, bootstrap_iterations=300)
    bench = metrics["by_benchmark"]["mtr_bench"]
    comparison = bench["comparisons_vs_baseline"]["full_cot"]
    assert comparison["n_valid_pairs"] == 4
    assert comparison["n_tasks"] == 2
    assert comparison["paired_coverage"] == 1.0
    assert comparison["deltas"]["score"]["estimate"] == 0.5
    assert comparison["deltas"]["score"]["n_tasks"] == 2
    assert comparison["mcnemar"]["primary_seed"] == 0
    assert comparison["mcnemar"]["arm_only_success"] == 1
    assert comparison["mcnemar_additional_seed_sensitivity"]["1"]["arm_only_success"] == 1
    assert bench["strategies"]["full_cot"]["weighted_cache_hit_rate"] == 0.8
    assert metrics["interpretation_gate"]["passed"]


def test_errors_are_not_zero_and_break_coverage_gate():
    manifest = _manifest(task_ids={"mtr_bench": ("task-a", "task-b")})
    cells = build_cells(manifest)
    records = []
    for cell in cells:
        if cell.task_id == "task-b" and cell.strategy == "full_cot":
            records.append(_result(cell, score=0.0, success=False, status="error"))
        else:
            records.append(_result(cell, score=1.0, success=True))
    metrics = aggregate_pro_metrics(records, bootstrap_iterations=200)
    comparison = metrics["by_benchmark"]["mtr_bench"]["comparisons_vs_baseline"]["full_cot"]
    assert comparison["n_expected_pairs"] == 2
    assert comparison["n_valid_pairs"] == 1
    assert comparison["paired_coverage"] == 0.5
    assert not metrics["interpretation_gate"]["passed"]
    error = next(row for row in records if row.status == "error")
    assert error.score is None


def test_metrics_independently_reject_first_turn_hash_mismatch():
    manifest = _manifest()
    cells = build_cells(manifest)
    rows = [_result(cell, score=1.0, success=True) for cell in cells]
    wrong_fidelity = replace(rows[0].fidelity, first_turn_trace_hash="different")
    rows[0] = replace(rows[0], fidelity=wrong_fidelity)
    metrics = aggregate_pro_metrics(rows, bootstrap_iterations=200)
    gate = metrics["by_benchmark"]["mtr_bench"]["interpretation_gate"]
    assert not gate["passed"]
    assert gate["group_failures"][0]["reasons"] == ["first_turn_trace_hash_mismatch_or_missing"]
    comparison = metrics["by_benchmark"]["mtr_bench"]["comparisons_vs_baseline"]["full_cot"]
    assert comparison["n_valid_pairs"] == 0


def test_non_ok_cell_cannot_encode_error_as_score():
    cell = build_cells(_manifest())[0]
    invalid = replace(_result(cell, score=0.0, success=False), status="error", error_type="x")
    with pytest.raises(ValueError, match="must not encode"):
        invalid.validate()


def test_exact_mcnemar_uses_only_binary_pairs():
    manifest = _manifest(task_ids={"mtr_bench": ("a", "b", "c")})
    cells = build_cells(manifest)
    by_key = {(cell.task_id, cell.strategy): cell for cell in cells}
    pairs = [
        (
            _result(by_key[(task, "full_cot")], score=1, success=True),
            _result(by_key[(task, "answer_only")], score=0, success=False),
        )
        for task in ("a", "b", "c")
    ]
    result = mcnemar_exact_binary(pairs)
    assert result["arm_only_success"] == 3
    assert result["p_value"] == 0.25


def test_fake_worker_covers_four_benchmarks_and_resume_does_not_duplicate(tmp_path):
    tasks = {
        "mtr_bench": ("fixture-bitquery-1",),
        "tool_sandbox_official": ("cellular_off",),
        "tau2_bench": ("7",),
        "terminal_bench": ("hello-world",),
    }
    manifest = _manifest(benchmarks=BENCHMARKS, task_ids=tasks)
    output = io.StringIO()
    first = run_worker(manifest=manifest, out_dir=tmp_path / "run", mode="fake", stream=output)
    assert first["state"] == "completed"
    assert set(first["metrics"]["by_benchmark"]) == set(BENCHMARKS)
    assert first["metrics"]["n_synthetic"] == 8
    assert first["metrics"]["interpretation_gate"]["label"] == "diagnostic_only"
    store = AtomicArtifactStore(tmp_path / "run")
    assert len(store.load_results()) == 8
    second = run_worker(manifest=manifest, out_dir=tmp_path / "run", mode="fake", stream=io.StringIO())
    assert second["state"] == "completed"
    assert len((store.root / "runs.jsonl").read_text().splitlines()) == 8
    sequences = [json.loads(line)["sequence"] for line in (store.root / "events.jsonl").read_text().splitlines()]
    assert sequences == sorted(set(sequences))
    terminal = next(row for row in store.load_results() if row.benchmark == "terminal_bench")
    assert terminal.metadata["synthetic"] is True


def test_per_cell_worker_spec_has_stable_jsonl_wire_and_final_result(tmp_path):
    manifest = _manifest()
    cell = build_cells(manifest)[0]
    stream = io.StringIO()
    spec = {
        "schema_version": 1,
        "manifest": manifest.to_dict(),
        "cell": {
            "id": cell.cell_id,
            "run_id": cell.run_id,
            "group_id": cell.group_id,
            "ordinal": cell.ordinal,
            "benchmark": cell.benchmark,
            "task_id": cell.task_id,
            "strategy": {"id": cell.strategy},
            "seed": cell.seed,
            "execution_mode": "fake",
            "artifact_dir": str(tmp_path / "cell-artifacts"),
        },
        "out_dir": str(tmp_path / "unused"),
        "mode": "fake",
    }
    result = run_cell_spec(spec, stream=stream)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert events[-1]["type"] == "cell_result"
    assert any(event["type"] == "model_call_completed" for event in events[:-1])
    wire_result = events[-1]["payload"]["result"]
    assert wire_result["strategy_id"] == cell.strategy
    assert wire_result["fidelity_pass"] is True
    assert wire_result["first_turn_trace_hash"]
    assert wire_result["latency_ms"] == result.wall_time_ms
    assert wire_result["prompt_tokens"] == result.prompt_tokens
    assert wire_result["total_tokens"] == result.total_tokens
    assert isinstance(wire_result["turns"], list)
    assert (tmp_path / "cell-artifacts" / "result.json").exists()
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))


def test_verified_real_broker_factory_runs_native_contract(tmp_path, monkeypatch):
    broker = tmp_path / "broker.py"
    broker.write_text(
        """
import hashlib
import json
import sys
from cotmem.pro.schema import CellResult, ExperimentCell, FidelityCheck, ModelCallStat

request = json.loads(sys.stdin.readline())
kind = request["type"]
if kind == "capabilities":
    print(json.dumps({"type": "capabilities", "payload": {
        "installed": True, "synthetic": False,
        "supports_message_history_v3": True, "supports_native_reasoning": True,
        "supports_frozen_first_turn": True, "official_grader": True,
        "pt_supported": True, "details": {"driver": "test"}
    }}))
elif kind == "prepare_group":
    cell = request["cell"]
    trace = hashlib.sha256((cell["group_id"] + "|first").encode()).hexdigest()
    print(json.dumps({"type": "prepared_group", "payload": {
        "group_id": cell["group_id"], "first_turn_trace_hash": trace, "prepared": {}
    }}))
elif kind == "run_cell":
    cell = ExperimentCell.from_dict(request["cell"])
    trace = request["prepared_group"]["first_turn_trace_hash"]
    expected = cell.strategy not in {"answer_only", "discard"}
    result = CellResult(
        run_id=cell.run_id, cell_id=cell.cell_id, group_id=cell.group_id,
        benchmark=cell.benchmark, task_id=cell.task_id, strategy=cell.strategy,
        seed=cell.seed, status="ok", success=True, score=1.0, official_score=1.0,
        fidelity=FidelityCheck(True, True, False, expected, expected, trace),
        calls=(ModelCallStat(actor="agent", prompt_tokens=20, completion_tokens=5, cache_n=8, prompt_n=12),),
        turns=({"turn_idx": 0, "action_type": "final"},), wall_time_ms=10,
        metadata={"synthetic": False}
    )
    print(json.dumps({"type": "turn_completed", "payload": {"turn_idx": 0}}))
    print(json.dumps({"type": "cell_result", "result": result.to_dict()}))
"""
    )
    monkeypatch.setenv(
        "COTMEM_PRO_MTR_BROKER",
        shlex.join([sys.executable, str(broker)]),
    )
    adapter = load_adapter(
        "mtr_bench",
        mode="real",
        hook="cotmem.pro.real_adapters:make_mtr_adapter",
        task_ids=("fixture-bitquery-1",),
    )
    cell = build_cells(_manifest(task_ids={"mtr_bench": ("fixture-bitquery-1",)}))[0]
    prepared = adapter.prepare_group(cell)
    events = []
    result = adapter.run_cell(cell, prepared, emit=lambda kind, payload: events.append((kind, payload)))
    assert result.analysis_valid
    assert result.metadata["synthetic"] is False
    assert events == [("turn_completed", {"turn_idx": 0})]


def test_builtin_mtr_broker_freezes_turn0_and_applies_native_memory(tmp_path, monkeypatch):
    _FakeResearchHandler.requests = []
    _FakeResearchHandler.frozen = {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeResearchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("COTCOMPRESS_RUNTIME_DIR", str(tmp_path / "empty-runtime"))
    base_url = f"http://127.0.0.1:{server.server_port}"
    strategies = [
        {"id": "answer_only", "kind": "canonical", "source": "self"},
        {"id": "full_cot", "kind": "canonical", "source": "self"},
    ]
    manifest = _control_manifest(
        run_id="run_builtin_mtr",
        benchmark="mtr_bench",
        tasks=["fixture-bitquery-1"],
        strategies=strategies,
        base_url=base_url,
    )
    try:
        results = {}
        for index, strategy in enumerate(strategies):
            result = run_cell_spec(
                _worker_spec(
                    manifest=manifest,
                    benchmark="mtr_bench",
                    task_id="fixture-bitquery-1",
                    strategy=strategy,
                    cell_id=f"cell_mtr_{index}",
                    group_id="group_mtr",
                    artifact_dir=tmp_path / f"mtr-{index}",
                ),
                stream=io.StringIO(),
            )
            results[strategy["id"]] = result
        assert results["answer_only"].status == "ok"
        assert results["full_cot"].status == "ok"
        assert results["answer_only"].success is True
        assert results["full_cot"].success is True
        assert len(results["full_cot"].turns) == 2
        assert results["full_cot"].fidelity.first_turn_trace_hash == results["answer_only"].fidelity.first_turn_trace_hash
        assert results["full_cot"].metadata["fixture_mode"] is True
        assert results["full_cot"].metadata["scientific_evidence"] is False
        # llama.cpp's prompt_ms is prefill, not TTFT. The fake response does
        # not expose a measured top-level TTFT, so the client must not invent one.
        assert results["full_cot"].calls[0].ttft_ms is None
        assert results["full_cot"].calls[0].prefill_ms == 4
        assert results["full_cot"].calls[0].decode_ms == 8
        assert results["full_cot"].calls[0].decode_tokens_per_second == 50
        second_full = next(
            request
            for request in _FakeResearchHandler.requests
            if request.get("strategy_id") == "full_cot"
            and request.get("actor") == "agent"
            and request.get("turn_index") == 1
        )
        second_answer = next(
            request
            for request in _FakeResearchHandler.requests
            if request.get("strategy_id") == "answer_only"
            and request.get("actor") == "agent"
            and request.get("turn_index") == 1
        )
        assert any(message.get("reasoning_content") for message in second_full["messages"])
        assert not any(message.get("reasoning_content") for message in second_answer["messages"])
    finally:
        server.shutdown()
        server.server_close()


def test_builtin_mtr_broker_runs_llm_and_custom_compression(tmp_path, monkeypatch):
    _FakeResearchHandler.requests = []
    _FakeResearchHandler.frozen = {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeResearchHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("COTCOMPRESS_RUNTIME_DIR", str(tmp_path / "empty-runtime"))
    base_url = f"http://127.0.0.1:{server.server_port}"
    strategies = [
        {"id": "answer_only", "kind": "canonical", "source": "self"},
        {"id": "summary", "kind": "canonical", "source": "self"},
        {
            "id": "reverse_notes",
            "kind": "custom",
            "source": "rule",
            "code": "def compress(reasoning: str) -> str:\n    return reasoning[::-1]",
            "timeout_seconds": 10,
        },
    ]
    manifest = _control_manifest(
        run_id="run_builtin_compression",
        benchmark="mtr_bench",
        tasks=["fixture-bitquery-1"],
        strategies=strategies,
        base_url=base_url,
    )
    try:
        summary = run_cell_spec(
            _worker_spec(
                manifest=manifest,
                benchmark="mtr_bench",
                task_id="fixture-bitquery-1",
                strategy=strategies[1],
                cell_id="cell_summary",
                group_id="group_compression",
                artifact_dir=tmp_path / "summary",
            ),
            stream=io.StringIO(),
        )
        custom = run_cell_spec(
            _worker_spec(
                manifest=manifest,
                benchmark="mtr_bench",
                task_id="fixture-bitquery-1",
                strategy=strategies[2],
                cell_id="cell_custom",
                group_id="group_compression",
                artifact_dir=tmp_path / "custom",
            ),
            stream=io.StringIO(),
        )
        assert summary.status == "ok"
        assert summary.compression_calls == 1
        assert any(call.actor == "compressor" for call in summary.calls)
        compressor_request = next(
            request for request in _FakeResearchHandler.requests if request.get("actor") == "compressor"
        )
        compressor_text = "\n".join(message["content"] for message in compressor_request["messages"])
        assert "remember state turn 0" in compressor_text
        assert "My Query: XOR 1 2" not in compressor_text
        assert custom.status == "ok"
        assert custom.compression_calls == 1
        custom_second = next(
            request
            for request in _FakeResearchHandler.requests
            if request.get("strategy_id") == "reverse_notes"
            and request.get("actor") == "agent"
            and request.get("turn_index") == 1
        )
        reasoning = next(
            message["reasoning_content"]
            for message in custom_second["messages"]
            if message.get("role") == "assistant"
        )
        assert reasoning == "0 nrut etats rebmemer"
    finally:
        server.shutdown()
        server.server_close()


def test_builtin_toolsandbox_fixture_runs_real_stateful_loop(tmp_path, monkeypatch):
    _FakeResearchHandler.requests = []
    _FakeResearchHandler.frozen = {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeResearchHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("COTCOMPRESS_RUNTIME_DIR", str(tmp_path / "empty-runtime"))
    base_url = f"http://127.0.0.1:{server.server_port}"
    strategies = [
        {"id": "answer_only", "kind": "canonical", "source": "self"},
        {"id": "full_cot", "kind": "canonical", "source": "self"},
    ]
    manifest = _control_manifest(
        run_id="run_builtin_toolsandbox",
        benchmark="tool_sandbox_official",
        tasks=["cellular_off"],
        strategies=strategies,
        base_url=base_url,
    )
    try:
        result = run_cell_spec(
            _worker_spec(
                manifest=manifest,
                benchmark="tool_sandbox_official",
                task_id="cellular_off",
                strategy=strategies[0],
                cell_id="cell_toolsandbox",
                group_id="group_toolsandbox",
                artifact_dir=tmp_path / "toolsandbox",
            ),
            stream=io.StringIO(),
        )
        assert result.status == "ok"
        assert result.success is True
        assert result.score == 1.0
        assert result.official_score is None
        assert result.metadata["fixture_mode"] is True
        assert result.metadata["scientific_evidence"] is False
        assert [turn["action_type"] for turn in result.turns] == [
            "tool:get_cellular_service_status",
            "tool:set_cellular_service_status",
            "tool:search_contacts",
            "tool:send_message",
            "final",
        ]
        assert result.fidelity.passed
    finally:
        server.shutdown()
        server.server_close()


def test_builtin_tau2_factory_is_not_an_environment_command(tmp_path, monkeypatch):
    from cotmem.pro.brokers.tau2 import PINNED_COMMIT
    from cotmem.pro.real_adapters import make_tau2_adapter

    monkeypatch.setenv("COTCOMPRESS_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("COTMEM_PRO_TAU2_BENCH_BROKER", "/definitely/not/a/broker")
    probe = probe_adapters()["tau2_bench"]
    assert probe["hook"] == "cotmem.pro.brokers.tau2:make_adapter"
    assert probe["details"]["builtin"] is True
    assert probe["details"]["upstream_commit"] == PINNED_COMMIT
    assert probe["pro_ready"] is False
    with pytest.raises(AdapterBlocked, match=r"Python.*3\.12|checkout is missing"):
        make_tau2_adapter(
            benchmark="tau2_bench",
            task_ids=("7",),
            context={},
        )


def test_catalog_exposes_tau2_builtin_broker_with_pinned_worker_contract():
    tau2 = next(
        row for row in get_catalog()["benchmarks"] if row["benchmark_id"] == "tau2_bench"
    )
    assert tau2["upstream_commit"] == "d8e915f7f46b56af9b14d5d0544ccc9fd5d71009"
    assert tau2["python"] == ">=3.12,<3.14"
    assert tau2["real_adapter_status"] == "builtin_broker_available"
    assert tau2["pro_adapter_hook"] == "cotmem.pro.real_adapters:make_tau2_adapter"


def test_tau2_nl_assertion_judge_uses_broker_and_restores_upstream_class():
    from cotmem.pro.brokers.tau2 import _install_nl_assertion_broker

    class Evaluator:
        @classmethod
        def evaluate_nl_assertions(cls, trajectory, assertions):
            return ["upstream", trajectory, assertions]

    class Check:
        def __init__(self, *, nl_assertion, met, justification):
            self.nl_assertion = nl_assertion
            self.met = met
            self.justification = justification

    class Client:
        settings = SimpleNamespace(max_tokens=512)

        def __init__(self):
            self.calls = []
            self.payloads = []

        def chat(self, messages, **kwargs):
            self.payloads.append((messages, kwargs))
            self.calls.append(SimpleNamespace(actor=kwargs["actor"]))
            return {
                "content": json.dumps(
                    {
                        "results": [
                            {
                                "expectedOutcome": "Dijo el código de reserva",
                                "reasoning": "La conversación lo contiene.",
                                "metExpectation": True,
                            }
                        ]
                    }
                )
            }

    client = Client()
    task = SimpleNamespace(
        evaluation_criteria=SimpleNamespace(reward_basis=["NL_ASSERTION"])
    )
    restore = _install_nl_assertion_broker(
        {"NLAssertionsEvaluator": Evaluator, "NLAssertionCheck": Check},
        task=task,
        client=client,
        seed=4,
    )
    checks = Evaluator.evaluate_nl_assertions(
        [SimpleNamespace(role="assistant", content="ABC123")],
        ["Dijo el código de reserva"],
    )
    assert checks[0].met is True
    assert client.payloads[0][1]["actor"] == "judge"
    assert client.payloads[0][1]["think"] is False
    restore()
    assert Evaluator.evaluate_nl_assertions([], ["x"])[0] == "upstream"


def _tau2_runtime_ready():
    from cotmem.pro.brokers.tau2 import probe_runtime

    return probe_runtime().ready


@pytest.mark.skipif(
    not _tau2_runtime_ready(),
    reason="requires pinned tau2 checkout in the isolated Python 3.12 worker",
)
def test_builtin_tau2_runs_official_runner_with_serial_user_sim(tmp_path):
    _FakeResearchHandler.requests = []
    _FakeResearchHandler.frozen = {}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeResearchHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    strategies = [
        {"id": "answer_only", "kind": "canonical", "source": "self"},
        {"id": "full_cot", "kind": "canonical", "source": "self"},
    ]
    manifest = _control_manifest(
        run_id="run_builtin_tau2",
        benchmark="tau2_bench",
        tasks=["7"],
        strategies=strategies,
        base_url=base_url,
    )
    try:
        results = {}
        for index, strategy in enumerate(strategies):
            results[strategy["id"]] = run_cell_spec(
                _worker_spec(
                    manifest=manifest,
                    benchmark="tau2_bench",
                    task_id="7",
                    strategy=strategy,
                    cell_id=f"cell_tau2_{index}",
                    group_id="group_tau2",
                    artifact_dir=tmp_path / f"tau2-{index}",
                ),
                stream=io.StringIO(),
            )
        for result in results.values():
            assert result.status == "ok"
            assert result.score == result.official_score == 0.0
            assert result.fidelity.passed
            assert result.metadata["grader"] == "official_tau2_reward"
            assert result.metadata["user_sim_actor"] == "user_sim"
            assert result.metadata["user_sim_serialized_with_agent"] is True
            assert result.metadata["first_turn_replayed"] is True
            assert {call.actor for call in result.calls} >= {"agent", "user_sim"}
        assert (
            results["answer_only"].fidelity.first_turn_trace_hash
            == results["full_cot"].fidelity.first_turn_trace_hash
        )
        frozen_group = tmp_path / "groups" / "group_tau2" / "tau2-initial.json"
        assert frozen_group.is_file()
        frozen_payload = json.loads(frozen_group.read_text())
        assert frozen_payload["upstream_commit"] == (
            "d8e915f7f46b56af9b14d5d0544ccc9fd5d71009"
        )
        assert any(request.get("actor") == "user_sim" for request in _FakeResearchHandler.requests)
        assert sum(
            request.get("actor") == "user_sim" and request.get("turn_index") == 0
            for request in _FakeResearchHandler.requests
        ) == 1
        second_answer = next(
            request
            for request in _FakeResearchHandler.requests
            if request.get("strategy_id") == "answer_only"
            and request.get("actor") == "agent"
            and request.get("turn_index") == 1
        )
        second_full = next(
            request
            for request in _FakeResearchHandler.requests
            if request.get("strategy_id") == "full_cot"
            and request.get("actor") == "agent"
            and request.get("turn_index") == 1
        )
        assert not any(message.get("reasoning_content") for message in second_answer["messages"])
        assert any(message.get("reasoning_content") for message in second_full["messages"])
    finally:
        server.shutdown()
        server.server_close()


def test_real_terminal_is_explicitly_blocked_without_verified_custom_agent():
    probe = probe_adapters()["terminal_bench"]
    assert probe["pt_supported"] is False
    assert probe["pro_ready"] is False
    assert probe["details"]["custom_agent_hook_verified"] is False
    assert "checkout" in probe["blocker"] or "Docker" in probe["blocker"]
    with pytest.raises(AdapterBlocked):
        load_adapter("terminal_bench", mode="real", task_ids=("hello-world",))


def test_manifest_compatibility_is_strict_but_side_by_side_remains_allowed():
    left = _manifest()
    right = _manifest()
    compatible = compare_manifests(left, right)
    assert compatible["paired_allowed"]
    changed = replace(right, model={**right.model, "gguf_sha256": "different"})
    comparison = compare_manifests(left, changed)
    assert not comparison["paired_allowed"]
    assert comparison["side_by_side_allowed"]
    assert any("GGUF" in blocker for blocker in comparison["blockers"])


def test_report_is_standalone_traceable_and_zip_reproducible(tmp_path):
    manifest = _manifest()
    cells = build_cells(manifest)
    records = [
        _result(cell, score=0.8 if cell.strategy == "full_cot" else 0.6, success=False)
        for cell in cells
    ]
    metrics = aggregate_pro_metrics(records, bootstrap_iterations=200)
    artifacts = build_report_bundle(manifest, metrics, out_dir=tmp_path / "report")
    first_hash = hashlib.sha256(artifacts.bundle.read_bytes()).hexdigest()
    artifacts = build_report_bundle(manifest, metrics, out_dir=tmp_path / "report")
    second_hash = hashlib.sha256(artifacts.bundle.read_bytes()).hexdigest()
    assert first_hash == second_hash
    body = artifacts.html.read_text()
    assert "Pro scientific test" in body
    assert "Solo diagnóstico" not in body  # complete real-shaped rows pass
    assert "Apto para interpretación" in body
    assert "Σcache_n" in body
    assert "<svg" in body
    with zipfile.ZipFile(artifacts.bundle) as archive:
        names = set(archive.namelist())
    assert {"report.html", "report.md", "manifest.json", "metrics.json", "bundle_manifest.json"} <= names
    assert "figures/official_score.svg" in names
