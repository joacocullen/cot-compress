"""Tests offline del harness (no requieren modelo ni GPU).

Ejecutar con ambos `src` en el path:
    PYTHONPATH=src:../cot-compress-system/src pytest tests/ -q
"""

import json
import re
import tempfile
from pathlib import Path

import pytest

from cotmem.mechanism.inject import as_injector, error_survives, inject_error
from cotmem.metrics import metrics as M
from cotmem.runner.multiturn import (
    RunConfig,
    _assemble_context,
    freeze_base_trace,
    run_conversation,
)
from cotmem.tasks.grading import extract_boxed, extract_final_number, grade
from cotmem.tasks.sharding import GSM8K_FIXTURE, shard_task


# --- backend selection --------------------------------------------------------


def test_auto_backend_resolves_by_os(monkeypatch):
    from cotmem.sweep import _resolve_backend

    monkeypatch.delenv("COTMEM_BACKEND", raising=False)
    assert _resolve_backend("auto", platform_system=lambda: "Darwin") == "mlx"
    assert _resolve_backend("auto", platform_system=lambda: "Linux") == "vllm"


def test_backend_env_override_wins(monkeypatch):
    from cotmem.sweep import _resolve_backend

    monkeypatch.setenv("COTMEM_BACKEND", "vllm")
    assert _resolve_backend("auto", platform_system=lambda: "Darwin") == "vllm"


def test_auto_backend_rejects_unknown_os(monkeypatch):
    from cotmem.sweep import _resolve_backend

    monkeypatch.delenv("COTMEM_BACKEND", raising=False)
    with pytest.raises(ValueError, match="model.backend=auto"):
        _resolve_backend("auto", platform_system=lambda: "Windows")


def test_dry_run_does_not_resolve_auto_backend(monkeypatch):
    from cotmem.sweep import make_callables

    monkeypatch.delenv("COTMEM_BACKEND", raising=False)
    model_call, compressor_call, count_tokens = make_callables(
        {"model": {"backend": "auto"}},
        dry_run=True,
    )
    assert "Respuesta final" in model_call("todas las partes")
    assert compressor_call("My Answer:") == "<think>uso el formato del juego</think>My Answer: 0"
    assert count_tokens("uno dos") == 2


# --- grading -----------------------------------------------------------------


def test_extract_final_number():
    assert extract_final_number("the answer is $1,200.50") == 1200.50
    assert extract_final_number("no number here") is None


def test_extract_boxed():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"


def test_grade_numeric_and_math():
    assert grade("answer: 72", "72")
    assert not grade("answer: 71", "72")
    assert grade(r"\boxed{12}", "12", kind="math")


# --- sharding ----------------------------------------------------------------


def test_turn0_solves_with_labels():
    t = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    assert "[R1]" in t.turns[0].prompt and not t.turns[0].depends_on_prev_reasoning
    assert t.turns[0].reference_answer == "624"


def test_high_dependency_queries_early_intermediate_by_label():
    t = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    follow = t.turns[1:]
    assert follow and all(tn.depends_on_prev_reasoning for tn in follow)
    assert any(re.search(r"\[R1\]", tn.prompt) for tn in follow)  # intermedio temprano


def test_low_dependency_references_final_answer():
    t = shard_task(GSM8K_FIXTURE[2], dependency_level="low")
    follow = t.turns[1:]
    assert follow and all(not tn.depends_on_prev_reasoning for tn in follow)
    assert all("respuesta final" in tn.prompt for tn in follow)


def test_independent_has_no_dependence():
    t = shard_task(GSM8K_FIXTURE[2], dependency_level="independent")
    assert all(not tn.depends_on_prev_reasoning for tn in t.turns)


def test_paper_math_loader_loads_official_math_shards():
    from cotmem.tasks.paper_math import load_paper_math

    all_tasks = load_paper_math()
    tasks = load_paper_math(n=2)
    assert len(all_tasks) == 103
    assert len(tasks) == 2
    assert tasks[0].task_id.startswith("sharded-GSM8K/")
    assert tasks[0].reference_answer is not None
    assert len(tasks[0].shards) >= 2
    assert [s for s in tasks[0].shards] == tasks[0].shards
    assert tasks[0].meta["task_family"] == "paper_math"


# --- runner ------------------------------------------------------------------


def _fmt(x):
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:.4g}"


def make_oracle(problem):
    """Modelo fake que resuelve etiquetando intermedios y los recuerda de memoria.

    Resuelve perfectamente SI el razonamiento (etiquetas) sigue en el contexto.
    """
    from cotmem.tasks.sharding import _final_answer, _parse_steps

    res = [s[2] for s in _parse_steps(problem["answer"])]
    final = _final_answer(problem["answer"])

    def model(context):
        head, cur = context.split("[Turno actual]")
        if "Etiquetá" in cur:  # turno 0
            labels = " ".join(f"[R{i + 1}]={_fmt(v)}" for i, v in enumerate(res) if v is not None)
            return f"<think>{labels}</think>Respuesta final: {final}"
        m = re.search(r"\[R(\d+)\].*?sumale (\d+)", cur, re.S)
        if m:  # consulta a un intermedio por etiqueta (alta dependencia)
            j, d = int(m.group(1)), int(m.group(2))
            mm = re.search(rf"\[R{j}\]=([\d.]+)", head)
            return f"<think>memoria</think>{_fmt(float(mm.group(1)) + d) if mm else 'NaN'}"
        m2 = re.search(r"respuesta final.*?sumale (\d+)", cur, re.S | re.I)
        if m2:  # consulta a la respuesta final (baja dependencia)
            d = int(m2.group(1))
            base = extract_final_number(final) or 0.0
            return f"<think>uso la respuesta</think>{_fmt(base + d)}"
        return "<think>?</think>0"

    return model


def test_runner_produces_logs_and_grades():
    task = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    cfg = RunConfig(strategy="full_cot", model_call=make_oracle(GSM8K_FIXTURE[2]), seed=0)
    res = run_conversation(task, cfg)
    assert len(res.logs) == len(task.turns)
    assert all(log.prompt_tokens > 0 for log in res.logs)
    assert all(log.correct for log in res.logs)  # full_cot preserva las etiquetas -> acierta
    assert res.logs[0].compressed


def test_full_cot_beats_answer_only_under_high_dependency():
    """full_cot preserva el intermedio; answer_only lo descarta -> falla el follow-up."""
    task = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    oracle = make_oracle(GSM8K_FIXTURE[2])
    full = run_conversation(task, RunConfig(strategy="full_cot", model_call=oracle))
    ans = run_conversation(task, RunConfig(strategy="answer_only", model_call=oracle))
    assert M.final_correct(full) == 1.0
    assert M.final_correct(ans) == 0.0


def test_answer_only_and_discard_build_distinct_contexts():
    answer_history = [{"reasoning": "10", "answer": "10", "retain": True}]
    discard_history = [{"reasoning": "", "answer": "10", "retain": False}]
    answer_context = _assemble_context("sys", answer_history, "siguiente")
    discard_context = _assemble_context("sys", discard_history, "siguiente")
    assert answer_context != discard_context
    assert "Respuesta previa: 10" in answer_context
    assert "Respuesta previa: 10" not in discard_context


def test_followup_reference_comes_from_observed_trace():
    problem = {
        "id": "observed-trace",
        "question": "demo",
        "answer": "x <<2+3=5>> y <<5*2=10>> #### 10",
    }
    task = shard_task(problem, dependency_level="high")
    calls = {"n": 0}

    def model(_context):
        calls["n"] += 1
        if calls["n"] == 1:
            return "<think>[R1]=6\n[R2]=10</think>Respuesta final: 10"
        return "<think>uso mi R1</think>16"

    result = run_conversation(task, RunConfig(strategy="full_cot", model_call=model))
    assert result.logs[1].reference_answer == "16"
    assert result.logs[1].grading_basis == "observed_trace"
    assert result.logs[1].correct is True


def test_conditions_can_share_one_frozen_trace():
    task = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    oracle = make_oracle(GSM8K_FIXTURE[2])
    base = RunConfig(model_call=oracle, seed=7)
    trace = freeze_base_trace(task, base)
    full = run_conversation(task, RunConfig(
        strategy="full_cot", model_call=oracle, seed=7, base_trace=trace
    ))
    answer = run_conversation(task, RunConfig(
        strategy="answer_only", model_call=oracle, seed=7, base_trace=trace
    ))
    assert trace.valid
    assert full.meta["trace_hash"] == answer.meta["trace_hash"] == trace.trace_hash


def test_paper_runner_reveals_shards_and_keeps_visible_history_common():
    from cotmem.runner.sharded_instruction import (
        assemble_sharded_context,
        freeze_sharded_instruction_trace,
        run_sharded_instruction,
    )
    from cotmem.tasks.paper_math import ShardedInstructionTask

    task = ShardedInstructionTask(
        task_id="paper-demo",
        shards=["What is the total?", "Mia has 2 apples.", "Mia buys 3 apples."],
        reference_answer="5",
        meta={"grade_kind": "gsm8k", "benchmark": "fixture"},
    )
    calls = []

    def model(context, *, seed=None):
        calls.append(str(context))
        if "Ya recibiste todas las partes" in context:
            return "<think>2 + 3 = 5</think>Respuesta final: 5"
        return "<think>mantengo estado parcial</think>ok"

    trace = freeze_sharded_instruction_trace(task, RunConfig(strategy="full_cot", model_call=model))
    full_calls = []
    answer_calls = []

    def full_model(context, *, seed=None):
        full_calls.append(str(context))
        return model(context, seed=seed)

    def answer_model(context, *, seed=None):
        answer_calls.append(str(context))
        return model(context, seed=seed)

    full = run_sharded_instruction(task, RunConfig(
        strategy="full_cot", model_call=full_model, base_trace=trace
    ))
    answer = run_sharded_instruction(task, RunConfig(
        strategy="answer_only", model_call=answer_model, base_trace=trace
    ))

    assert len(full.logs) == len(task.shards)
    assert full.logs[-1].correct is True
    assert full.meta["trace_hash"] == answer.meta["trace_hash"]
    assert "Shard 1/3" in full_calls[-1] and "Shard 3/3" in full_calls[-1]

    full_visible = full_calls[-1].split("[Historial visible de shards]", 1)[1]
    answer_visible = answer_calls[-1].split("[Historial visible de shards]", 1)[1]
    assert full_visible == answer_visible
    assert full_calls[-1] != answer_calls[-1]

    one_turn = assemble_sharded_context("sys", ["A"], "B", [], turn_idx=1, n_shards=3)
    assert "Shard 1/3: A" in one_turn and "Shard 2/3: B" in one_turn


def test_serving_client_propagates_seed_and_new_reasoning_field():
    import cotmem.serving.client as client_module

    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"message": {"reasoning": "paso", "content": "42"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }).encode()

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    old_urlopen = client_module.urllib.request.urlopen
    old_loader = client_module._load_tokenizer
    try:
        client_module.urllib.request.urlopen = fake_urlopen
        client_module._load_tokenizer = lambda _name: None
        client = client_module.ServingClient(model="fake")
        context = _assemble_context("sistema", [], "hola")
        raw = client.model_call(context, seed=123)
    finally:
        client_module.urllib.request.urlopen = old_urlopen
        client_module._load_tokenizer = old_loader

    assert captured["payload"]["seed"] == 123
    assert [m["role"] for m in captured["payload"]["messages"]] == ["system", "user"]
    assert raw == "<think>paso</think>42"


def test_serving_client_forwards_chat_template_kwargs():
    """El backend vLLM debe reenviar chat_template_kwargs (Preserve Thinking)."""
    import cotmem.serving.client as client_module
    from cotmem.preserve_thinking import NativeChatContext

    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode())
        return FakeResponse()

    old_urlopen = client_module.urllib.request.urlopen
    old_loader = client_module._load_tokenizer
    try:
        client_module.urllib.request.urlopen = fake_urlopen
        client_module._load_tokenizer = lambda _name: None
        client = client_module.ServingClient(model="fake")

        messages = [{"role": "user", "content": "hola"}]
        pt_context = NativeChatContext(messages, {"enable_thinking": True, "preserve_thinking": True})
        client.model_call(pt_context)
        with_kwargs = captured["payload"]

        # Contexto sin kwargs (sweep normal): no debe inyectar el campo.
        plain = _assemble_context("sistema", [], "hola")
        client.model_call(plain)
        without_kwargs = captured["payload"]
    finally:
        client_module.urllib.request.urlopen = old_urlopen
        client_module._load_tokenizer = old_loader

    assert with_kwargs["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert "chat_template_kwargs" not in without_kwargs


def test_sweep_pairs_conditions_on_one_trace():
    from cotmem.sweep import load_results, run_sweep

    config = json.dumps({
        "conditions": ["full_cot", "answer_only", "discard"],
        "seeds": [0],
        "compression_source": "rule",
        "tasks": {"dependency_levels": ["high"], "manipulation_check": False},
        "data": {"n_problems": 1, "gsm8k_path": "definitely-missing.jsonl"},
        "analysis": {"in_regime_levels": ["high"]},
    })
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "config.yaml"
        out = Path(tmp) / "results"
        cfg.write_text(config, encoding="utf-8")
        run_sweep(str(cfg), out_dir=str(out), dry_run=True)
        runs = load_results(str(out / "results.jsonl"))
    assert len(runs) == 3
    assert len({r.meta["trace_hash"] for r in runs}) == 1


def test_runner_requires_model_call():
    task = shard_task(GSM8K_FIXTURE[0], dependency_level="low")
    try:
        run_conversation(task, RunConfig(strategy="discard"))
        assert False, "debería exigir model_call"
    except ValueError:
        pass


def test_runner_with_error_injection():
    task = shard_task(GSM8K_FIXTURE[2], dependency_level="high")
    cfg = RunConfig(strategy="full_cot", model_call=make_oracle(GSM8K_FIXTURE[2]), seed=1,
                    inject_error=True, error_injector=as_injector("arithmetic"))
    res = run_conversation(task, cfg)
    injected = [log for log in res.logs if log.injected_error_span is not None]
    assert injected and all(log.error_survived is not None for log in injected)


# --- metrics -----------------------------------------------------------------


def test_metrics_on_runs():
    task = shard_task(GSM8K_FIXTURE[0], dependency_level="high")
    oracle = make_oracle(GSM8K_FIXTURE[0])
    runs = [run_conversation(task, RunConfig(strategy="full_cot", model_call=oracle, seed=s))
            for s in range(3)]
    assert M.performance(runs) == 1.0
    lo, hi = M.bootstrap_ci([M.final_correct(r) for r in runs])
    assert lo <= 1.0 <= hi + 1e-9
    clo, chi = M.clustered_performance_ci(runs)
    assert clo <= 1.0 <= chi + 1e-9
    assert M.ranking_inversion(["a", "b", "c"], ["c", "b", "a"]) < 0


# --- mechanism ---------------------------------------------------------------


def test_inject_and_survival_arithmetic():
    inj = inject_error("Calculo 3 + 4 = 7 y luego 7 * 2 = 14", kind="arithmetic", seed=3)
    assert inj.corrupted_cot != inj.original_cot and inj.error_span
    assert error_survives(f"el resultado fue {inj.error_span} unidades", inj)
    assert not error_survives("ningun numero relevante aca", inj)


# --- benchmarks exploratorios (StructFlowBench, MTR-Bench) -------------------


def test_structflow_loader_and_dependency_types():
    from cotmem.tasks.structflow import load_structflow

    tasks = load_structflow()  # fixture
    assert tasks and tasks[0].meta["grade_kind"] == "judge"
    rels = tasks[0].meta["dependency_types"]
    assert "refinement" in rels  # mapeo de relaciones inter-turno (H3)
    # las relaciones dependientes marcan depends_on_prev_reasoning
    assert any(t.depends_on_prev_reasoning for t in tasks[0].turns)


def test_structflow_judge_grader():
    from cotmem.tasks.structflow import load_structflow, make_judge_grader

    task = load_structflow()[0]
    pass_grader = make_judge_grader(lambda prompt: "El veredicto es PASS.")
    fail_grader = make_judge_grader(lambda prompt: "FAIL: no cumple.")
    assert pass_grader("una respuesta", task.turns[0], task) is True
    assert fail_grader("una respuesta", task.turns[0], task) is False


def test_interactive_runner_toy_counter():
    from cotmem.tasks.mtr_bench import ToyCounterEnv, run_interactive

    def memory_counter(context):
        head, cur = context.split("[Turno actual]")
        inc = re.search(r"sumá (-?\d+)", cur, re.I)
        prev = re.findall(r"Respuesta previa: (-?\d+)", head)
        base = int(prev[-1]) if prev else 0
        total = base + (int(inc.group(1)) if inc else 0)
        return f"<think>total previo {base}</think>{total}"

    env = ToyCounterEnv(increments=(3, 5, 2, 4))
    res = run_interactive(env, RunConfig(strategy="full_cot", model_call=memory_counter))
    assert len(res.logs) == 4
    assert M.performance([res]) == 1.0  # el modelo lleva el acumulado correctamente


def _make_fake_mtr_repo(tmp_path):
    root = tmp_path / "mtr"
    game_dir = root / "problem" / "information_query" / "BitQuery"
    game_dir.mkdir(parents=True)
    (root / "game_handlers.py").write_text(
        """
CALLS = []

class FakeHandler:
    def __init__(self, answer):
        self.answer = answer

    def parse_response(self, generated_text):
        if "My Query:" in generated_text:
            return "Query: XOR 1 2", "0"
        if "My Answer:" in generated_text:
            answer = generated_text.split("My Answer:", 1)[1].strip()
            return f"Answer: {answer}", "Correct" if answer == self.answer else "Incorrect"
        return "Invalid", "Invalid format"

    def is_complete(self, result):
        return result == f"Answer: {self.answer}"

def get_game_handler(game_type, question):
    CALLS.append((game_type, question["question_id"]))
    return FakeHandler(question["answer"])
""",
        encoding="utf-8",
    )
    (game_dir / "test.jsonl").write_text(
        json.dumps({
            "question_id": "fake-1",
            "prompt": "Official fake MTR task. Use My Query or My Answer.",
            "type": "Information Query",
            "difficulty": "fixture",
            "title": "BitQuery",
            "answer": "1 2 0",
        }) + "\n",
        encoding="utf-8",
    )
    return root


def test_mtr_official_adapter_imports_game_handler_from_local_repo(tmp_path):
    from cotmem.tasks.mtr_bench import load_mtr_bench, run_interactive

    root = _make_fake_mtr_repo(tmp_path)
    env = load_mtr_bench(n=1, path=str(root))[0]
    obs = env.initial()
    assert "Official fake MTR task" in obs
    assert env._handler.__class__.__module__.startswith("_cotmem_mtr_game_handlers_")

    feedback, done, correct = env.step("My Query: XOR 1 2")
    assert done is False
    assert correct is None
    assert "Interaction so far" in feedback

    feedback, done, correct = env.step("My Answer: 1 2 0")
    assert done is True and correct is True and feedback == "Correct"

    def solver(_context, *, seed=None):
        return "<think>the fixture answer is known</think>My Answer: 1 2 0"

    res = run_interactive(load_mtr_bench(n=1, path=str(root))[0], RunConfig(strategy="full_cot", model_call=solver))
    assert res.meta["benchmark"] == "mtr_bench"
    assert M.final_correct(res) == 1.0


def test_mtr_action_extraction_keeps_last_parseable_action():
    from cotmem.tasks.mtr_bench import _extract_mtr_action

    assert _extract_mtr_action("<think>try a query</think>\nMy Query: XOR 1 2") == "My Query: XOR 1 2"
    assert _extract_mtr_action("Reasoning...\nMy Query: OR 1 2") == "My Query: OR 1 2"
    assert _extract_mtr_action("Query: 3 4") == "My Query: 3 4"
    assert _extract_mtr_action("Query 1: 3 4") == ""
    assert _extract_mtr_action("first\nMy Answer: 0\nlater\nMy Answer: 1 2 0") == "My Answer: 1 2 0"
    inline = "The required format is `My Query: a b c d`, so I need concrete indices."
    assert _extract_mtr_action(inline) == ""
    assert _extract_mtr_action("Let's do it.\n`My Query: 0 4 1 2`") == "My Query: 0 4 1 2"
    assert _extract_mtr_action("My Query: 0 2 1 3` works to distinguish cases") == "My Query: 0 2 1 3"
    assert _extract_mtr_action("My Query: 1 2 | 3 | 2") == "My Query: 1 2 | 3 | 2"
    historical = "Turn 2: `My Query: 0 4 1 2` -> `<`\nI need another query."
    assert _extract_mtr_action(historical) == ""
    example = "You: 'My Query: OR 1 2'\nI need to choose my own query."
    assert _extract_mtr_action(example) == ""
    quoted_plan = "Plan:\nQuery: `My Query: 0 1 2 3`\nNow reason about outcomes."
    assert _extract_mtr_action(quoted_plan) == ""
    formula = "My Query: (p[0] | p[4]) < (p[1] | p[2])"
    assert _extract_mtr_action(formula) == ""


def test_mtr_turn_budget_only_forces_final_turn():
    from cotmem.tasks.mtr_bench import _with_mtr_turn_budget

    assert _with_mtr_turn_budget("obs", turn_idx=0, max_turns=3) == "obs"
    final = _with_mtr_turn_budget("obs", turn_idx=2, max_turns=3)
    assert "FINAL ACTION REQUIRED" in final
    assert "do not make another query" in final


def test_mtr_invalid_action_is_terminal(tmp_path):
    from cotmem.tasks.mtr_bench import load_mtr_bench

    root = _make_fake_mtr_repo(tmp_path)
    feedback, done, correct = load_mtr_bench(n=1, path=str(root))[0].step("not an action")
    assert feedback == "Invalid format"
    assert done is True
    assert correct is False


def test_mtr_interactive_does_not_stop_on_incorrect_answer(tmp_path):
    from cotmem.tasks.mtr_bench import load_mtr_bench, run_interactive

    root = _make_fake_mtr_repo(tmp_path)
    answers = iter([
        "<think>guess</think>My Answer: 0 0 0",
        "<think>retry</think>My Answer: 1 2 0",
    ])

    def solver(_context, *, seed=None):
        return next(answers)

    res = run_interactive(load_mtr_bench(n=1, path=str(root))[0], RunConfig(
        strategy="full_cot", model_call=solver
    ), max_turns=2)
    assert len(res.logs) == 2
    assert res.logs[0].correct is None
    assert res.logs[-1].correct is True


def test_mtr_interactive_marks_timeout_as_incorrect(tmp_path):
    from cotmem.tasks.mtr_bench import load_mtr_bench, run_interactive

    root = _make_fake_mtr_repo(tmp_path)

    def solver(_context, *, seed=None):
        return "<think>query only</think>My Query: XOR 1 2"

    res = run_interactive(load_mtr_bench(n=1, path=str(root))[0], RunConfig(
        strategy="full_cot", model_call=solver
    ), max_turns=1)
    assert len(res.logs) == 1
    assert res.logs[-1].correct is False
    assert res.meta["exit_reason"] == "timeout"
    assert res.logs[-1].terminal_reason == "timeout"
    assert res.logs[-1].action_type == "query"
    assert res.logs[-1].invalid_action is False


def test_mtr_strategy_sweep_metrics_report_timeouts(tmp_path):
    from cotmem.sweep import analyze, dump_result
    from cotmem.tasks.mtr_bench import load_mtr_bench, run_interactive

    root = _make_fake_mtr_repo(tmp_path)

    def solver(_context, *, seed=None):
        return "<think>query only</think>My Query: XOR 1 2"

    res = run_interactive(load_mtr_bench(n=1, path=str(root))[0], RunConfig(
        strategy="full_cot", model_call=solver
    ), max_turns=1)

    out = tmp_path / "normal_mtr"
    out.mkdir()
    (out / "results.jsonl").write_text(
        json.dumps(dump_result(res)) + "\n",
        encoding="utf-8",
    )
    analyze(str(out), {"analysis": {"in_regime_levels": ["interactive"]}, "metrics": {"future_utility_k": [1]}})

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    row = metrics["full_cot"]
    assert row["timeout_rate"] == 1.0
    assert row["answer_attempt_rate"] == 0.0
    assert row["valid_action_rate"] == 1.0
    assert row["runs_with_exposed_cot_rate"] == 1.0
    assert row["final_action_type_counts"] == {"query": 1}


def test_mlx_client_config_does_not_load_model():
    from cotmem.serving.mlx_client import MLXModelClient

    client = MLXModelClient(model_path="/tmp/nonexistent-mlx-model", max_tokens=17, lazy=True)
    assert Path(client.model_path) == Path("/tmp/nonexistent-mlx-model")
    assert client.max_tokens == 17
    assert client.disable_thinking is False
    assert client._model is None and client._tokenizer is None
    assert client.count_tokens("abcd") == 1


def test_mlx_client_passes_chat_template_kwargs_without_loading():
    from cotmem.serving.mlx_client import MLXModelClient

    captured = []

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            captured.append({
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            })
            return "<|im_start|>assistant\n<think>\n"

    client = MLXModelClient(
        model_path="/tmp/nonexistent-mlx-model",
        chat_template_kwargs={"enable_thinking": True, "preserve_thinking": True},
        lazy=True,
    )
    prompt = client._format_prompt(
        FakeTokenizer(),
        [{"role": "user", "content": "hola"}],
        "",
        chat_template_kwargs={"preserve_thinking": False},
    )
    assert prompt.endswith("<think>\n")
    assert captured[-1]["kwargs"]["enable_thinking"] is True
    assert captured[-1]["kwargs"]["preserve_thinking"] is False

    disabled = MLXModelClient(
        model_path="/tmp/nonexistent-mlx-model",
        disable_thinking=True,
        chat_template_kwargs={"enable_thinking": True},
        lazy=True,
    )
    prompt = disabled._format_prompt(FakeTokenizer(), [{"role": "user", "content": "hola"}], "")
    assert captured[-1]["kwargs"]["enable_thinking"] is False
    assert prompt == "<|im_start|>assistant\n"


def test_mlx_client_falls_back_when_template_ignores_reasoning_content():
    from cotmem.serving.mlx_client import MLXModelClient

    calls = []

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            calls.append(messages)
            return "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages)

    messages = [
        {"role": "user", "content": "hola"},
        {
            "role": "assistant",
            "content": "TOOL: noop({})",
            "reasoning_content": "RAZONAMIENTO PRIVADO SENTINEL",
        },
        {"role": "user", "content": "seguimos"},
    ]
    client = MLXModelClient(model_path="/tmp/nonexistent-mlx-model", lazy=True)
    prompt = client._format_prompt(
        FakeTokenizer(),
        messages,
        "",
        chat_template_kwargs={"preserve_thinking": True, "enable_thinking": True},
    )

    assert len(calls) == 2
    assert client._last_prompt_fallback_applied is True
    assert "<think>\nRAZONAMIENTO PRIVADO SENTINEL\n</think>" in prompt
    diagnostics = client._prompt_diagnostics(
        prompt,
        messages,
        {"preserve_thinking": True, "enable_thinking": True},
    )
    assert diagnostics["prompt_contains_preserved_reasoning"] is True
    assert diagnostics["prompt_reasoning_messages"] == 1


# --- Preserve Thinking pilot -------------------------------------------------


def test_preserve_native_render_toggles_reasoning_history():
    from cotmem.preserve_thinking import render_native_messages

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turno 1"},
        {"role": "assistant", "content": "respuesta visible", "reasoning_content": "razon privado"},
        {"role": "user", "content": "turno 2"},
    ]
    visible = render_native_messages(messages, chat_template_kwargs={"preserve_thinking": False})
    preserved = render_native_messages(messages, chat_template_kwargs={"preserve_thinking": True})
    assert "respuesta visible" in visible and "respuesta visible" in preserved
    assert "razon privado" not in visible
    assert "<think>\nrazon privado\n</think>" in preserved


def test_preserve_paper_runner_pairs_visible_and_preserved_history():
    from cotmem.preserve_thinking import (
        PRESERVE_THINKING,
        VISIBLE_HISTORY,
        PreserveRunConfig,
        freeze_preserve_paper_trace,
        run_preserve_paper_math,
    )
    from cotmem.tasks.paper_math import ShardedInstructionTask

    task = ShardedInstructionTask(
        task_id="preserve-paper-demo",
        shards=["Mia has 2 apples.", "Mia buys 3 apples."],
        reference_answer="5",
        meta={"grade_kind": "gsm8k"},
    )

    def model(context, *, seed=None):
        assistant_turns = [m for m in context.messages if m["role"] == "assistant"]
        if not assistant_turns:
            return "<think>2 + 3 = 5</think>ok"
        if context.chat_template_kwargs.get("preserve_thinking") and "2 + 3 = 5" in str(context):
            return "<think>reuse preserved reasoning</think>Respuesta final: 5"
        return "<think>visible history lacks the hidden sum</think>Respuesta final: 0"

    base = PreserveRunConfig(model_call=model, seed=0)
    trace = freeze_preserve_paper_trace(task, base)
    visible = run_preserve_paper_math(
        task,
        PreserveRunConfig(condition=VISIBLE_HISTORY, model_call=model, seed=0),
        base_trace=trace,
    )
    preserved = run_preserve_paper_math(
        task,
        PreserveRunConfig(condition=PRESERVE_THINKING, model_call=model, seed=0),
        base_trace=trace,
    )
    assert visible.meta["trace_hash"] == preserved.meta["trace_hash"] == trace.trace_hash
    assert visible.logs[-1].correct is False
    assert preserved.logs[-1].correct is True


def test_preserve_mtr_reports_timeout_without_answer_attempt(tmp_path):
    from cotmem.preserve_thinking import (
        PreserveRunConfig,
        analyze_preserve,
        dump_preserve_result,
        freeze_preserve_mtr_trace,
        run_preserve_mtr,
    )
    from cotmem.tasks.mtr_bench import load_mtr_bench

    root = _make_fake_mtr_repo(tmp_path)

    def model(_context, *, seed=None):
        return "<think>keep asking</think>My Query: XOR 1 2"

    env = load_mtr_bench(n=1, path=str(root))[0]
    config = PreserveRunConfig(model_call=model, seed=0)
    trace = freeze_preserve_mtr_trace(env, config)
    result = run_preserve_mtr(env, config, base_trace=trace, max_turns=1)

    assert result.meta["exit_reason"] == "timeout"
    assert result.logs[-1].correct is False
    assert result.logs[-1].terminal_reason == "timeout"
    assert result.logs[-1].action_type == "query"
    assert result.logs[-1].raw_cot_tokens > 0

    out = tmp_path / "preserve_mtr"
    out.mkdir()
    (out / "results.jsonl").write_text(
        json.dumps(dump_preserve_result(result)) + "\n",
        encoding="utf-8",
    )
    analyze_preserve(str(out))
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    row = metrics["visible_history"]
    assert row["timeout_rate"] == 1.0
    assert row["answer_attempt_rate"] == 0.0
    assert row["valid_action_rate"] == 1.0
    assert row["runs_with_exposed_cot_rate"] == 1.0
    assert row["final_action_type_counts"] == {"query": 1}


def test_preserve_mtr_splits_unclosed_qwen_thinking_action():
    from cotmem.preserve_thinking import extract_mtr_generation

    raw = (
        "I need a concrete comparison. I will compare two disjoint pairs.\n"
        "Query: 0 1 2 3\n"
    )
    ext, unclosed = extract_mtr_generation(raw, thinking_enabled=True)

    assert unclosed is True
    assert "concrete comparison" in ext.cot
    assert ext.answer == "My Query: 0 1 2 3"
    assert ext.had_explicit_cot is False


def test_preserve_mtr_does_not_split_inline_format_example():
    from cotmem.preserve_thinking import extract_mtr_generation

    raw = "The format is `My Query: a b c d`, so I still need to choose indices."
    ext, unclosed = extract_mtr_generation(raw, thinking_enabled=True)

    assert unclosed is True
    assert ext.cot == raw
    assert ext.answer == ""


def test_preserve_mtr_keeps_unclosed_thinking_without_action():
    from cotmem.preserve_thinking import extract_mtr_generation

    raw = "I am still deriving the invariant and have not acted yet."
    ext, unclosed = extract_mtr_generation(raw, thinking_enabled=True)

    assert unclosed is True
    assert ext.cot == raw
    assert ext.answer == ""


def test_preserve_mtr_splits_backticked_concrete_action():
    from cotmem.preserve_thinking import extract_mtr_generation

    raw = "I found a useful next comparison.\n`My Query: 0 4 1 2`\n"
    ext, unclosed = extract_mtr_generation(raw, thinking_enabled=True)

    assert unclosed is True
    assert "useful next comparison" in ext.cot
    assert ext.answer == "My Query: 0 4 1 2"


def test_tool_sandbox_loader_parser_and_stateful_success():
    from cotmem.tasks.tool_sandbox import (
        extract_tool_sandbox_action,
        load_tool_sandbox,
        parse_tool_sandbox_action,
    )

    env = load_tool_sandbox(n=1)[0]
    obs = env.initial()
    assert "Available actions" in obs
    assert env.task_id == "tool-sandbox-state-message"

    action = extract_tool_sandbox_action(
        "thinking first\nTOOL: search_contacts({\"name\": \"Fredrik Thordendal\"})"
    )
    parsed = parse_tool_sandbox_action(action)
    assert parsed.kind == "tool"
    assert parsed.tool_name == "search_contacts"
    assert parsed.args["name"] == "Fredrik Thordendal"

    invalid = env.step("hello")
    assert invalid.done is True and invalid.invalid_action is True

    env.initial()
    step = env.step('TOOL: set_cellular_service_status({"enabled": true})')
    assert step.invalid_action is False
    assert step.milestone_score == 1 / 3
    env.step('TOOL: search_contacts({"name": "Fredrik Thordendal"})')
    env.step(
        'TOOL: send_message({"contact_id": "fredrik_thordendal", '
        '"content": "How\'s the new album coming along."})'
    )
    final = env.step("FINAL: Message sent.")
    assert final.done is True and final.correct is True
    assert final.milestone_score == 1.0


def test_tool_sandbox_clarification_path():
    from cotmem.tasks.tool_sandbox import load_tool_sandbox

    env = load_tool_sandbox()[2]
    env.initial()
    ask = env.step("ASK_USER: Which Alex should I message?")
    assert ask.done is False
    assert "Alex Chen" in ask.feedback
    assert ask.milestone_score == 1 / 3
    env.step('TOOL: search_contacts({"name": "Alex Chen"})')
    env.step('TOOL: send_message({"contact_id": "alex_chen", "content": "the datasets are cached"})')
    final = env.step("FINAL: Message sent.")
    assert final.correct is True


def test_preserve_tool_sandbox_pairs_visible_and_preserved_history():
    from cotmem.preserve_thinking import (
        PRESERVE_THINKING,
        VISIBLE_HISTORY,
        PreserveRunConfig,
        freeze_preserve_tool_sandbox_trace,
        run_preserve_tool_sandbox,
    )
    from cotmem.tasks.tool_sandbox import load_tool_sandbox

    env = load_tool_sandbox(n=1)[0]

    def model(context, *, seed=None):
        assistant_turns = [m for m in context.messages if m["role"] == "assistant"]
        if not assistant_turns:
            return (
                "<think>Fredrik target requires cellular first; remember target "
                "fredrik_thordendal.</think>"
                'TOOL: set_cellular_service_status({"enabled": true})'
            )
        preserved = context.chat_template_kwargs.get("preserve_thinking") and "fredrik_thordendal" in str(context)
        if not preserved:
            return "<think>visible history lacks the target</think>FINAL: I cannot complete it."
        if "contacts:" not in str(context):
            return '<think>search target</think>TOOL: search_contacts({"name": "Fredrik Thordendal"})'
        if "message sent to contact_id=" not in str(context):
            return (
                "<think>send exact content</think>"
                'TOOL: send_message({"contact_id": "fredrik_thordendal", '
                '"content": "How\'s the new album coming along."})'
            )
        return "<think>done</think>FINAL: Message sent."

    base = PreserveRunConfig(model_call=model, seed=0)
    trace = freeze_preserve_tool_sandbox_trace(env, base)
    visible = run_preserve_tool_sandbox(
        load_tool_sandbox(n=1)[0],
        PreserveRunConfig(condition=VISIBLE_HISTORY, model_call=model, seed=0),
        base_trace=trace,
        max_turns=4,
    )
    preserved = run_preserve_tool_sandbox(
        load_tool_sandbox(n=1)[0],
        PreserveRunConfig(condition=PRESERVE_THINKING, model_call=model, seed=0),
        base_trace=trace,
        max_turns=4,
    )

    assert visible.meta["trace_hash"] == preserved.meta["trace_hash"] == trace.trace_hash
    assert visible.logs[-1].correct is False
    assert preserved.logs[-1].correct is True
    assert preserved.logs[-1].milestone_score == 1.0


def test_preserve_tool_sandbox_splits_unclosed_qwen_thinking_action():
    from cotmem.preserve_thinking import extract_tool_sandbox_generation

    raw = "Need the contact id before messaging.\nTOOL: search_contacts({\"name\": \"Fredrik\"})"
    ext, unclosed = extract_tool_sandbox_generation(raw, thinking_enabled=True)
    assert unclosed is True
    assert "contact id" in ext.cot
    assert ext.answer == 'TOOL: search_contacts({"name": "Fredrik"})'


def _official_toolsandbox_available():
    return Path("data/tool_sandbox/upstream_local/tool_sandbox").is_dir()


def test_tool_sandbox_official_loader_and_categories():
    if not _official_toolsandbox_available():
        pytest.skip("ToolSandbox oficial no esta descargado localmente")

    from cotmem.tasks.tool_sandbox_official import (
        OFFICIAL_TEST_SCENARIO_NAMES,
        load_tool_sandbox_official,
    )

    tasks = load_tool_sandbox_official(n=2, test_mode=True)
    assert len(tasks) == 2
    assert tasks[0].name == OFFICIAL_TEST_SCENARIO_NAMES[0]
    assert tasks[0].benchmark == "tool_sandbox_official"
    assert "STATE_DEPENDENCY" in tasks[0].categories

    categorized = load_tool_sandbox_official(
        n=3,
        categories=["STATE_DEPENDENCY", "CANONICALIZATION"],
        exclude_external_api=True,
    )
    assert categorized
    assert all(
        {"STATE_DEPENDENCY", "CANONICALIZATION"}.intersection(t.categories)
        for t in categorized
    )


def test_tool_sandbox_official_parser_and_python_code():
    from cotmem.tasks.tool_sandbox_official import (
        official_tool_call_to_python_code,
        parse_official_agent_action,
    )

    parsed = parse_official_agent_action(
        'TOOL: set_cellular_service_status({"on": true})',
        {"set_cellular_service_status"},
    )
    assert parsed.kind == "tool"
    assert parsed.tool_name == "set_cellular_service_status"
    assert parsed.args == {"on": True}

    code = official_tool_call_to_python_code(
        parsed,
        "set_cellular_service_status",
        tool_call_id="call_test",
    )
    assert "call_test_parameters = {'on': True}" in code
    assert "call_test_response = set_cellular_service_status(**call_test_parameters)" in code

    invalid = parse_official_agent_action(
        'TOOL: missing_tool({"x": 1})',
        {"set_cellular_service_status"},
    )
    assert invalid.kind == "invalid_tool"
    assert invalid.invalid_reason == "unknown_tool:missing_tool"

    final = parse_official_agent_action("assistant: FINAL: Message sent.", set())
    assert final.kind == "final"
    assert final.content == "Message sent."


def test_tool_sandbox_official_split_cleans_stray_thinking():
    from cotmem.tasks.tool_sandbox_official import split_official_generation

    cot, answer, had_explicit, unclosed = split_official_generation(
        "<think>\nremember the contact\nTOOL: search_contacts({\"name\": \"Fredrik\"})",
        thinking_enabled=True,
    )
    assert cot == "remember the contact"
    assert answer == 'TOOL: search_contacts({"name": "Fredrik"})'
    assert had_explicit is False
    assert unclosed is True

    cot, answer, _had_explicit, _unclosed = split_official_generation(
        "ASK_USER: \n\n<think>\nthis should not leak",
        thinking_enabled=True,
    )
    assert "<think>" not in answer
    assert answer == "ASK_USER:"


def test_tool_sandbox_official_preserve_thinking_reaches_second_prompt(tmp_path):
    if not _official_toolsandbox_available():
        pytest.skip("ToolSandbox oficial no esta descargado localmente")

    from cotmem.preserve_thinking import (
        PRESERVE_THINKING,
        VISIBLE_HISTORY,
        PreserveRunConfig,
        freeze_preserve_tool_sandbox_official_trace,
        run_preserve_tool_sandbox_official,
    )
    from cotmem.tasks.tool_sandbox_official import load_tool_sandbox_official

    sentinel = "FIRST REASONING SENTINEL keeps Fredrik phone lookup"
    task = load_tool_sandbox_official(
        n=1,
        scenario_names=["send_message_with_contact_content_cellular_off"],
        path="data/tool_sandbox/upstream_local",
    )[0]

    class CapturingModel:
        def __init__(self):
            self.contexts = []

        def __call__(self, context, *, seed=None):
            self.contexts.append(context)
            if not [m for m in context.messages if m["role"] == "assistant"]:
                return (
                    f"<think>{sentinel}</think>"
                    'TOOL: search_contacts({"name": "Fredrik Thordendal"})'
                )
            return "<think>stop after checking prompt</think>FINAL: done"

    def token_counter(text):
        return max(1, len(str(text).split()))
    base_model = CapturingModel()
    base = PreserveRunConfig(model_call=base_model, token_counter=token_counter, seed=0)
    trace = freeze_preserve_tool_sandbox_official_trace(task, base)

    visible_model = CapturingModel()
    visible = run_preserve_tool_sandbox_official(
        task,
        PreserveRunConfig(
            condition=VISIBLE_HISTORY,
            model_call=visible_model,
            token_counter=token_counter,
            seed=0,
        ),
        base_trace=trace,
        output_dir=str(tmp_path / "visible"),
        max_messages=30,
    )

    preserved_model = CapturingModel()
    preserved = run_preserve_tool_sandbox_official(
        task,
        PreserveRunConfig(
            condition=PRESERVE_THINKING,
            model_call=preserved_model,
            token_counter=token_counter,
            seed=0,
        ),
        base_trace=trace,
        output_dir=str(tmp_path / "preserved"),
        max_messages=30,
    )

    assert visible.meta["trace_hash"] == preserved.meta["trace_hash"] == trace.trace_hash
    assert sentinel not in str(visible_model.contexts[0])
    assert f"<think>\n{sentinel}\n</think>" in str(preserved_model.contexts[0])
    assert preserved.logs[1].prompt_contains_preserved_reasoning is True
    assert preserved.logs[1].prompt_reasoning_tokens > 0
    assert preserved.logs[1].prompt_tokens > visible.logs[1].prompt_tokens


def test_preserve_sweep_tool_sandbox_official_dry_run_writes_metrics(tmp_path):
    if not _official_toolsandbox_available():
        pytest.skip("ToolSandbox oficial no esta descargado localmente")

    from cotmem.preserve_thinking import load_preserve_results, run_preserve_sweep

    config = json.dumps({
        "experiment": "preserve_tool_official_smoke",
        "conditions": ["visible_history", "preserve_thinking"],
        "seeds": [0],
        "max_turns": 30,
        "tasks": {"family": "tool_sandbox_official"},
        "model": {"backend": "fake", "chat_template_kwargs": {"enable_thinking": True}},
        "data": {"n_tasks": 1, "test_mode": True, "path": "data/tool_sandbox/upstream_local"},
    })
    cfg = tmp_path / "preserve_tool_official.yaml"
    out = tmp_path / "out_tool_official"
    cfg.write_text(config, encoding="utf-8")
    run_preserve_sweep(str(cfg), out_dir=str(out), dry_run=True)

    runs = load_preserve_results(str(out / "results.jsonl"))
    assert len(runs) == 2
    assert {r.meta["benchmark"] for r in runs} == {"tool_sandbox_official"}
    assert len({r.meta["trace_hash"] for r in runs}) == 1

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    official = metrics["by_benchmark"]["tool_sandbox_official"]
    assert official["paired_delta_preserve_vs_visible"]["n_pairs"] == 1
    assert official["visible_history"]["official_exception_rate"] == 0.0
    assert official["visible_history"]["mean_official_similarity"] > 0.0


def test_preserve_sweep_dry_run_writes_metrics(tmp_path):
    from cotmem.preserve_thinking import load_preserve_results, run_preserve_sweep

    config = json.dumps({
        "experiment": "preserve_smoke",
        "conditions": ["visible_history", "preserve_thinking"],
        "seeds": [0],
        "tasks": {"family": "paper_math"},
        "model": {"backend": "fake", "chat_template_kwargs": {"enable_thinking": True}},
        "data": {"n_problems": 1},
    })
    cfg = tmp_path / "preserve.yaml"
    out = tmp_path / "out"
    cfg.write_text(config, encoding="utf-8")
    run_preserve_sweep(str(cfg), out_dir=str(out), dry_run=True)
    runs = load_preserve_results(str(out / "results.jsonl"))
    assert len(runs) == 2
    assert {r.meta["condition"] for r in runs} == {"visible_history", "preserve_thinking"}
    assert (out / "metrics.json").exists()


def test_preserve_sweep_tool_sandbox_dry_run_writes_metrics(tmp_path):
    from cotmem.preserve_thinking import load_preserve_results, run_preserve_sweep

    config = json.dumps({
        "experiment": "preserve_tool_smoke",
        "conditions": ["visible_history", "preserve_thinking"],
        "seeds": [0],
        "max_turns": 4,
        "tasks": {"family": "tool_sandbox"},
        "model": {"backend": "fake", "chat_template_kwargs": {"enable_thinking": True}},
        "data": {"n_tasks": 1},
    })
    cfg = tmp_path / "preserve_tool.yaml"
    out = tmp_path / "out_tool"
    cfg.write_text(config, encoding="utf-8")
    run_preserve_sweep(str(cfg), out_dir=str(out), dry_run=True)
    runs = load_preserve_results(str(out / "results.jsonl"))
    assert len(runs) == 2
    assert {r.meta["benchmark"] for r in runs} == {"tool_sandbox"}
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "tool_sandbox" in metrics["by_benchmark"]
    assert "mean_final_milestone_score" in metrics["visible_history"]


def test_preserve_sweep_all_benchmarks_dry_run_writes_six_runs(tmp_path):
    from cotmem.preserve_thinking import load_preserve_results, run_preserve_sweep

    config = json.dumps({
        "experiment": "preserve_all_smoke",
        "conditions": ["visible_history", "preserve_thinking"],
        "seeds": [0],
        "max_turns": 4,
        "tasks": {"families": ["paper_math", "mtr_bench", "tool_sandbox"]},
        "model": {"backend": "fake", "chat_template_kwargs": {"enable_thinking": True}},
        "data": {
            "paper_math": {"n_problems": 1},
            "mtr_bench": {"n_tasks": 1},
            "tool_sandbox": {"n_tasks": 1},
        },
    })
    cfg = tmp_path / "preserve_all.yaml"
    out = tmp_path / "out_all"
    cfg.write_text(config, encoding="utf-8")
    run_preserve_sweep(
        str(cfg),
        out_dir=str(out),
        dry_run=True,
        limit=1,
        benchmarks="paper_math,mtr_bench,tool_sandbox",
    )
    runs = load_preserve_results(str(out / "results.jsonl"))
    assert len(runs) == 6
    assert {r.meta["benchmark"] for r in runs} == {"paper_math", "mtr_bench", "tool_sandbox"}
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["by_benchmark"]) == {"paper_math", "mtr_bench", "tool_sandbox"}
    assert metrics["by_benchmark"]["tool_sandbox"]["paired_delta_preserve_vs_visible"]["n_pairs"] == 1


def test_mlx_disable_qwen_thinking_prefill():
    from cotmem.serving.mlx_client import _disable_qwen_thinking_prefill

    prompt = "user text<|im_start|>assistant\n<think>\n"
    assert _disable_qwen_thinking_prefill(prompt).endswith("<|im_start|>assistant\n")


def test_detect_think_loop_flags_rumination_and_passes_sane_text():
    from cotmem.preserve_thinking import detect_think_loop

    loop_sentence = "<think>" + "Let me verify the query format is correct once more.\n" * 4 + "</think>ok"
    assert detect_think_loop(loop_sentence)

    # loop truncado: el </think> nunca cierra (caso tipico de max_tokens)
    loop_truncated = "<think>" + "try THICK -> use THICK? no. " * 6
    assert detect_think_loop(loop_truncated)

    sane = (
        "<think>First I compute 2+3=5. Then I check the constraint about apples. "
        "The answer must be five because the second shard adds three.</think>Respuesta final: 5"
    )
    assert not detect_think_loop(sane)


def test_preserve_mtr_loop_retry_resolves_with_temperature(tmp_path):
    from cotmem.preserve_thinking import (
        PreserveRunConfig,
        freeze_preserve_mtr_trace,
        run_preserve_mtr,
    )
    from cotmem.tasks.mtr_bench import load_mtr_bench

    root = _make_fake_mtr_repo(tmp_path)
    looping = "<think>" + "I should re-check the format again now.\n" * 5 + "</think>My Query: XOR 1 2"
    clean = "<think>the parity of 1 xor 2 settles it</think>My Query: XOR 1 2"
    calls = {"with_temp": 0}

    def model(_context, *, seed=None, temperature=None):
        if temperature is not None:
            calls["with_temp"] += 1
            return clean
        return looping

    env = load_mtr_bench(n=1, path=str(root))[0]
    config = PreserveRunConfig(model_call=model, seed=0)
    trace = freeze_preserve_mtr_trace(env, config)
    result = run_preserve_mtr(env, config, base_trace=trace, max_turns=2, loop_retries=2)

    turn1 = result.logs[1]
    assert turn1.loop_detected is True
    assert turn1.loop_retries == 1
    assert turn1.loop_resolved is True
    assert calls["with_temp"] == 1
    assert "parity" in turn1.cot  # quedo la respuesta del retry, no la del loop


def test_preserve_mtr_context_budget_watchdog(tmp_path):
    from cotmem.preserve_thinking import (
        PreserveRunConfig,
        freeze_preserve_mtr_trace,
        run_preserve_mtr,
    )
    from cotmem.tasks.mtr_bench import load_mtr_bench

    root = _make_fake_mtr_repo(tmp_path)

    class FakeClient:
        def __init__(self):
            self.last_usage = {}

        def model_call(self, _context, *, seed=None):
            self.last_usage = {"prompt_tokens": 5000, "completion_tokens": 100}
            return "<think>keep asking</think>My Query: XOR 1 2"

    client = FakeClient()
    env = load_mtr_bench(n=1, path=str(root))[0]
    config = PreserveRunConfig(model_call=client.model_call, seed=0)
    trace = freeze_preserve_mtr_trace(env, config)
    result = run_preserve_mtr(
        env, config, base_trace=trace, max_turns=10, max_context_tokens=1000
    )

    assert result.meta["exit_reason"] == "context_budget"
    assert result.logs[-1].terminal_reason == "context_budget"
    assert len(result.logs) < 10  # corto por presupuesto, no por turnos


def test_load_gsm8k_fails_loudly_without_data(tmp_path, monkeypatch):
    import sys

    import pytest

    from cotmem.tasks import sharding

    monkeypatch.setitem(sys.modules, "datasets", None)  # fuerza fallo de import
    monkeypatch.delenv("GSM8K_ALLOW_FIXTURE", raising=False)

    with pytest.raises(RuntimeError, match="GSM8K_ALLOW_FIXTURE"):
        sharding.load_gsm8k(path=str(tmp_path / "no-existe"))

    items = sharding.load_gsm8k(path=str(tmp_path / "no-existe"), allow_fixture=True)
    assert len(items) == len(sharding.GSM8K_FIXTURE)


def test_mtr_sweep_run_interactive_loop_retry_and_watchdog(tmp_path):
    from cotmem.tasks.mtr_bench import load_mtr_bench, run_interactive
    from cotmem.runner.multiturn import RunConfig

    root = _make_fake_mtr_repo(tmp_path)
    looping = "<think>" + "let me re-check the query format again.\n" * 5 + "</think>My Query: XOR 1 2"
    clean = "<think>the parity settles it</think>My Query: XOR 1 2"
    calls = {"temp": 0}

    def model(_context, *, seed=None, temperature=None):
        if temperature is not None:
            calls["temp"] += 1
            return clean
        return looping

    # retry anti-loop: el turno que rumia se re-tira con temperatura y se resuelve
    res = run_interactive(
        load_mtr_bench(n=1, path=str(root))[0],
        RunConfig(strategy="full_cot", model_call=model, seed=0),
        max_turns=1,
        loop_retries=2,
    )
    t0 = res.logs[0]
    assert t0.loop_detected is True
    assert t0.loop_retries == 1
    assert t0.loop_resolved is True
    assert calls["temp"] == 1  # un solo turno -> un solo retry con temperatura

    # watchdog de contexto: corta por presupuesto, no por turnos
    class FakeClient:
        def __init__(self):
            self.last_usage = {}

        def model_call(self, _context, *, seed=None):
            self.last_usage = {"prompt_tokens": 900, "completion_tokens": 200}
            return "<think>keep querying</think>My Query: XOR 1 2"

    client = FakeClient()
    res2 = run_interactive(
        load_mtr_bench(n=1, path=str(root))[0],
        RunConfig(strategy="discard", model_call=client.model_call, seed=0),
        max_turns=20,
        max_context_tokens=1000,
    )
    assert res2.meta["exit_reason"] == "context_budget"
    assert res2.logs[-1].terminal_reason == "context_budget"
    assert len(res2.logs) < 20
