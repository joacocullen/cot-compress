import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from cotmem.agentic.adapters.tau2_bench import parse_tau2_generation
from cotmem.agentic.memory_policy import apply_memory_policy
from cotmem.agentic.adapters.terminal_bench import parse_terminal_bench_results
from cotmem.agentic.metrics import aggregate_agentic_results, load_agentic_results, mcnemar_exact
from cotmem.agentic.report import (
    build_pairs,
    build_report_html,
    norm,
    parse_turn_log,
    split_concordant_discordant,
    verify,
)
from cotmem.agentic.runner import run_agentic_sweep
from cotmem.agentic.schema import PRESERVE_THINKING, VISIBLE_HISTORY, AgenticRunRecord, AgenticTurnLog
from cotmem.serving.user_sim_server import start_user_sim_server, strip_think_blocks


def _record(benchmark, condition, *, task_id="task-1", score=1.0, tokens=100):
    return AgenticRunRecord(
        benchmark=benchmark,
        task_id=task_id,
        condition=condition,
        seed=0,
        model_id="fake",
        backend="fake",
        success=score >= 1.0,
        score=score,
        official_score=score,
        steps=2,
        turn_count=2,
        prompt_tokens=tokens,
        completion_tokens=20,
        prompt_reasoning_tokens=10 if condition == "preserve_thinking" else 0,
        pt_effective_rate=1.0 if condition == "preserve_thinking" else None,
        first_turn_trace_hash="same",
        logs=[
            AgenticTurnLog(turn_idx=0, action_type="tool", prompt_tokens=40),
            AgenticTurnLog(turn_idx=1, action_type="final", prompt_tokens=60),
        ],
    )


def test_agentic_record_roundtrip_and_metrics(tmp_path):
    records = [
        _record("tool_sandbox_official", "visible_history", score=0.5, tokens=100),
        _record("tool_sandbox_official", "preserve_thinking", score=1.0, tokens=140),
    ]
    path = tmp_path / "runs.jsonl"
    path.write_text("\n".join(json.dumps(r.to_dict()) for r in records) + "\n")

    loaded = load_agentic_results(str(path))
    assert len(loaded) == 2
    assert loaded[0].logs[0].action_type == "tool"

    metrics = aggregate_agentic_results(loaded)
    assert metrics["paired_delta_preserve_vs_visible"]["n_pairs"] == 1
    assert metrics["paired_delta_preserve_vs_visible"]["mean_score_delta"] == 0.5
    assert metrics["paired_delta_preserve_vs_visible"]["mean_total_token_delta"] == 40
    assert metrics["by_benchmark"]["tool_sandbox_official"]["preserve_thinking"]["pt_effective_rate"] == 1.0


def test_agentic_memory_policy_hook_strips_or_preserves_reasoning():
    messages = [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "visible answer", "reasoning_content": "private cot"},
    ]

    visible = apply_memory_policy(messages, memory_policy="visible_history")
    preserved = apply_memory_policy(messages, memory_policy="preserve_thinking")
    injected = apply_memory_policy(
        messages,
        memory_policy="preserve_thinking",
        inject_into_content=True,
    )

    assert "reasoning_content" not in visible[1]
    assert preserved[1]["reasoning_content"] == "private cot"
    assert "<think>" in injected[1]["content"]


def test_tau2_generation_parser_tool_and_final():
    tool = parse_tau2_generation(
        'TOOL: lookup_order({"order_id": "A1"})',
        tool_names={"lookup_order"},
    )
    assert tool["kind"] == "tool"
    assert tool["tool_name"] == "lookup_order"
    assert tool["arguments"] == {"order_id": "A1"}

    final = parse_tau2_generation("FINAL: all set", tool_names={"lookup_order"})
    assert final == {"kind": "message", "content": "all set"}


def test_terminal_bench_results_parser(tmp_path):
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps({
        "results": [
            {
                "task_id": "hello-world",
                "instruction": "write hello",
                "is_resolved": True,
                "failure_mode": "none",
                "total_input_tokens": 123,
                "total_output_tokens": 45,
                "parser_results": {"test_outputs.py": "passed"},
            }
        ]
    }))

    records = parse_terminal_bench_results(
        results_path,
        condition="visible_history",
        seed=0,
        model_id="fake",
        backend="fake",
    )
    assert len(records) == 1
    assert records[0].benchmark == "terminal_bench"
    assert records[0].success is True
    assert records[0].prompt_tokens == 123
    assert records[0].completion_tokens == 45
    assert records[0].meta["pt_supported"] is False


def test_agentic_runner_writes_all_three_with_plots(tmp_path, monkeypatch):
    import cotmem.agentic.runner as runner

    def fake_adapter(name):
        def _adapter(**kwargs):
            limit = kwargs.get("limit") or 1
            out = []
            for condition in kwargs["conditions"]:
                out.append(_record(name, condition, task_id=f"{name}/task", tokens=100 + (20 if condition == "preserve_thinking" else 0)))
            return out[: 2 * limit]
        return _adapter

    monkeypatch.setattr(runner, "run_tool_sandbox_official_agentic", fake_adapter("tool_sandbox_official"))
    monkeypatch.setattr(runner, "run_tau2_agentic", fake_adapter("tau2_bench"))
    monkeypatch.setattr(runner, "run_terminal_bench_agentic", fake_adapter("terminal_bench"))

    config = tmp_path / "config.yaml"
    config.write_text(
        """
experiment: test_agentic
seeds: [0]
conditions: [visible_history, preserve_thinking]
tasks:
  benchmarks: [tool_sandbox_official, tau2_bench, terminal_bench]
model:
  backend: fake
output:
  dir: unused
"""
    )
    run_agentic_sweep(
        str(config),
        out_dir=str(tmp_path / "out"),
        dry_run=True,
        limit=1,
        make_plots=True,
    )

    rows = load_agentic_results(str(tmp_path / "out" / "runs.jsonl"))
    assert len(rows) == 6
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert set(metrics["by_benchmark"]) == {
        "tool_sandbox_official",
        "tau2_bench",
        "terminal_bench",
    }
    assert (tmp_path / "out" / "agentic_pt_overview.png").exists()


# --- mcnemar_exact ------------------------------------------------------------


def _success_record(condition, success, *, task_id="task-1", seed=0):
    return AgenticRunRecord(
        benchmark="bench",
        task_id=task_id,
        condition=condition,
        seed=seed,
        model_id="fake",
        backend="fake",
        success=success,
        score=1.0 if success else 0.0,
    )


def test_mcnemar_exact_one_one_gives_p_one():
    # n01=1, n10=1 -> simetrico -> p=1.0
    pairs = [
        (_success_record(PRESERVE_THINKING, True, task_id="a"), _success_record(VISIBLE_HISTORY, False, task_id="a")),
        (_success_record(PRESERVE_THINKING, False, task_id="b"), _success_record(VISIBLE_HISTORY, True, task_id="b")),
    ]
    result = mcnemar_exact(pairs)
    assert result["n01"] == 1
    assert result["n10"] == 1
    assert result["n_pairs"] == 2
    assert result["p_value"] == 1.0


def test_mcnemar_exact_three_zero_gives_p_quarter():
    # n01=3, n10=0 -> Binom(3, 0.5) de un solo lado: 2*(1/8) = 0.25
    pairs = [
        (
            _success_record(PRESERVE_THINKING, False, task_id=f"t{i}"),
            _success_record(VISIBLE_HISTORY, True, task_id=f"t{i}"),
        )
        for i in range(3)
    ]
    result = mcnemar_exact(pairs)
    assert result["n01"] == 3
    assert result["n10"] == 0
    assert result["p_value"] == 0.25


def test_mcnemar_exact_zero_zero_no_crash():
    pairs = [
        (_success_record(PRESERVE_THINKING, True, task_id="a"), _success_record(VISIBLE_HISTORY, True, task_id="a")),
        (_success_record(PRESERVE_THINKING, False, task_id="b"), _success_record(VISIBLE_HISTORY, False, task_id="b")),
    ]
    result = mcnemar_exact(pairs)
    assert result["n01"] == 0
    assert result["n10"] == 0
    assert result["p_value"] == 1.0


# --- report.py -----------------------------------------------------------------


def test_norm_collapses_whitespace_and_lowers():
    assert norm("  Hola   Mundo\n\t") == "hola mundo"
    assert norm("") == ""
    assert norm(None) == ""


def test_verify_substring_literal_normalized():
    haystack = "El agente dijo: Reservamos el vuelo AA123 para maniana."
    assert verify("reservamos el vuelo aa123", [haystack])
    assert not verify("cancelamos el vuelo", [haystack])
    assert not verify("", [haystack])


def _turn_log(idx, content, *, action_type="message", tool_name=None):
    return AgenticTurnLog(turn_idx=idx, action_type=action_type, content=content, tool_name=tool_name)


def test_parse_turn_log_splits_embedded_think_block():
    log = _turn_log(0, "<think>necesito revisar la reserva</think>Listo, ya lo hice.")
    parsed = parse_turn_log(log)
    assert parsed.had_explicit_cot is True
    assert "revisar la reserva" in parsed.reasoning
    assert parsed.answer == "Listo, ya lo hice."


def test_parse_turn_log_no_think_is_safe_noop():
    log = _turn_log(0, "Ya esta confirmado.")
    parsed = parse_turn_log(log)
    assert parsed.had_explicit_cot is False
    assert parsed.reasoning == ""
    assert parsed.answer == "Ya esta confirmado."


def _agentic_record(condition, *, task_id, success, content):
    return AgenticRunRecord(
        benchmark="tool_sandbox_official",
        task_id=task_id,
        condition=condition,
        seed=0,
        model_id="fake",
        backend="fake",
        success=success,
        score=1.0 if success else 0.0,
        logs=[_turn_log(0, content)],
    )


def test_build_pairs_and_split_concordant_discordant():
    records = [
        _agentic_record(VISIBLE_HISTORY, task_id="disc", success=True, content="<think>a</think>ok visible"),
        _agentic_record(PRESERVE_THINKING, task_id="disc", success=False, content="<think>b</think>ok preserve"),
        _agentic_record(VISIBLE_HISTORY, task_id="conc", success=True, content="<think>c</think>ok visible2"),
        _agentic_record(PRESERVE_THINKING, task_id="conc", success=True, content="<think>d</think>ok preserve2"),
    ]
    pairs = build_pairs(records)
    assert len(pairs) == 2
    discordant, concordant = split_concordant_discordant(pairs)
    assert len(discordant) == 1
    assert len(concordant) == 1
    assert discordant[0][0][1] == "disc"
    assert concordant[0][0][1] == "conc"


def test_build_report_html_renders_verified_quotes_and_sections():
    records = [
        _agentic_record(VISIBLE_HISTORY, task_id="disc", success=True, content="<think>a reasoning</think>ok visible"),
        _agentic_record(PRESERVE_THINKING, task_id="disc", success=False, content="<think>b reasoning</think>ok preserve"),
    ]
    doc = build_report_html(records)
    assert "<!doctype html>" in doc
    assert "Pares discordantes" in doc
    assert "Pares concordantes" in doc
    assert "ok visible" in doc
    assert "ok preserve" in doc
    # No unverified-quote warnings expected: quotes come straight from the record.
    assert "no verificado" not in doc


def test_verify_rejects_paraphrase_not_present_verbatim():
    # verify() exige substring literal (normalizado); una paráfrasis que no
    # aparece tal cual en la fuente debe marcarse como no verificada, aunque
    # el sentido sea similar.
    haystack = "el agente confirma la reserva del vuelo aa123"
    assert not verify("el agente cancela todo", [haystack])
    assert not verify("confirma la reserva del vuelo bb999", [haystack])


# --- check_fidelity_gate.py (importado por ruta, experiments/ no es paquete) ---


def _load_gate_module():
    gate_path = Path(__file__).resolve().parents[1] / "experiments" / "check_fidelity_gate.py"
    spec = importlib.util.spec_from_file_location("check_fidelity_gate", gate_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("check_fidelity_gate", module)
    spec.loader.exec_module(module)
    return module


def test_gate_passes_on_clean_run():
    gate = _load_gate_module()
    records = [
        AgenticRunRecord(
            benchmark="b", task_id="t1", condition=VISIBLE_HISTORY, seed=0,
            model_id="m", backend="fake", success=True, score=1.0, turn_count=1,
            logs=[AgenticTurnLog(turn_idx=0, prompt_reasoning_tokens=0)],
        ),
        AgenticRunRecord(
            benchmark="b", task_id="t1", condition=PRESERVE_THINKING, seed=0,
            model_id="m", backend="fake", success=True, score=1.0, turn_count=2,
            logs=[
                AgenticTurnLog(turn_idx=0, prompt_reasoning_expected_messages=0),
                AgenticTurnLog(
                    turn_idx=1,
                    prompt_reasoning_expected_messages=1,
                    prompt_contains_preserved_reasoning=True,
                ),
            ],
        ),
    ]
    passed, violations = gate.check_fidelity(records)
    assert passed is True
    assert violations == []


def test_gate_fails_vacuous_preserve_thinking_run():
    gate = _load_gate_module()
    records = [
        AgenticRunRecord(
            benchmark="b", task_id="t1", condition=PRESERVE_THINKING, seed=0,
            model_id="m", backend="fake", success=True, score=1.0, turn_count=2,
            logs=[
                AgenticTurnLog(turn_idx=0, prompt_reasoning_expected_messages=0),
                AgenticTurnLog(turn_idx=1, prompt_reasoning_expected_messages=0),
            ],
        ),
    ]
    passed, violations = gate.check_fidelity(records)
    assert passed is False
    assert any("vacuo" in v for v in violations)


def test_gate_fails_on_visible_history_leak():
    gate = _load_gate_module()
    records = [
        AgenticRunRecord(
            benchmark="b", task_id="t1", condition=VISIBLE_HISTORY, seed=0,
            model_id="m", backend="fake", success=True, score=1.0, turn_count=1,
            prompt_reasoning_tokens=5,
            logs=[AgenticTurnLog(turn_idx=0, prompt_reasoning_tokens=5)],
        ),
    ]
    passed, violations = gate.check_fidelity(records)
    assert passed is False
    assert any("leak" in v for v in violations)


# --- serving/user_sim_server.py shim (fake client, sin modelo real) ----------


class _FakeMLXClient:
    """Cliente falso: no carga ningun modelo, solo devuelve texto fijo."""

    def __init__(self, reply="FINAL: hola, en que puedo ayudarte?"):
        self.reply = reply
        self.last_usage = {"prompt_tokens": 12, "completion_tokens": 7}
        self.max_tokens = 64
        self._generation_lock = threading.RLock()
        self.calls = []

    def chat(self, messages, *, chat_template_kwargs=None, **_):
        self.calls.append((messages, chat_template_kwargs))
        return self.reply


def test_strip_think_blocks_removes_closed_block():
    assert strip_think_blocks("<think>algo</think>respuesta final") == "respuesta final"
    assert strip_think_blocks("sin bloques") == "sin bloques"


def test_user_sim_server_returns_valid_openai_format():
    client = _FakeMLXClient()
    thread = start_user_sim_server(client, port=0 or 8881)
    try:
        _wait_for_server("127.0.0.1", 8881)
        body = json.dumps(
            {
                "model": "user-sim-local",
                "messages": [{"role": "user", "content": "hola"}],
                "temperature": 0.6,
                "max_tokens": 128,
            }
        ).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:8881/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read())
        assert payload["object"] == "chat.completion"
        assert payload["choices"][0]["message"]["role"] == "assistant"
        assert payload["choices"][0]["message"]["content"] == client.reply
        assert "prompt_tokens" in payload["usage"]
        assert "completion_tokens" in payload["usage"]
        # El shim ignora el nombre de modelo del request y usa enable_thinking=False.
        assert client.calls[-1][1] == {"enable_thinking": False}
    finally:
        thread.httpd.shutdown()


def _wait_for_server(host, port, timeout=5.0):
    deadline = time.time() + timeout
    last_exc = None
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://{host}:{port}/", timeout=0.5)
        except urllib.error.HTTPError:
            return  # server is up, just 404s on GET /
        except Exception as exc:  # noqa: BLE001 - retry loop
            last_exc = exc
            time.sleep(0.05)
            continue
        return
    if last_exc:
        raise last_exc
