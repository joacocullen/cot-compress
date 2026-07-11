"""MTR-Bench: razonamiento multiturno INTERACTIVO (bucle acción–feedback).

A diferencia del backbone shardeado (turnos con referencia fija), acá el modelo
interactúa con un entorno: en cada paso emite una acción, el entorno responde con
feedback, y se repite hasta resolver o agotar el límite de turnos. La compresión
c(·) se aplica al razonamiento entre pasos igual que en el runner principal, así
que el experimento de compresión también corre en este régimen.

Eval automática (sin humano): el entorno decide corrección por paso -> métricas
reutilizables. `run_interactive` devuelve un RunResult compatible con metrics/.

El entorno cumple un protocolo simple:
    env.task_id            -> str
    env.initial()          -> str (primera observación / prompt)
    env.step(action: str)  -> (feedback: str, done: bool, correct: bool)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from ..compression import get_strategy
from ..extraction import extract
from ..runner.multiturn import (
    RunConfig,
    RunResult,
    TurnLog,
    _assemble_context,
    _call_with_seed,
    _call_with_seed_temp,
    _last_usage,
    _turn_reasoning,
    detect_think_loop,
)


DEFAULT_MTR_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "mtr_bench"
    / "fixture"
    / "mtr_fixture.jsonl"
)
DEFAULT_MTR_UPSTREAM = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "mtr_bench"
    / "upstream_local"
)
_FACTORY_CACHE: dict[Path, Callable] = {}
MTR_ACTION_ONLY_SUFFIX = (
    "\n\nFor this experiment, respond with exactly one action line and no reasoning. "
    "Use the required format from the task prompt, for example `My Query: ...`, "
    "`My Answer: ...`, `My Choice: ...`, `My Guess: ...`, `My Move: ...`, or "
    "`My Operation: ...`. Replace placeholders like a/b/c/d/i/j with concrete "
    "0-based integers or concrete task values. Do not write variables, formulas, "
    "or prose after the prefix."
)
_MTR_ACTION_RE = re.compile(r"^My\s+(Query|Answer|Choice|Guess|Move|Operation)\s*:", re.I)
_MTR_CANONICAL_ACTION_RE = re.compile(
    r"^[ \t`'\"]*(My\s+(?:Query|Answer|Choice|Guess|Move|Operation)\s*:[^\n\r]*)",
    re.IGNORECASE | re.MULTILINE,
)
_MTR_LOOSE_ACTION_RE = re.compile(
    r"^[ \t`'\"]*(Query|Answer|Choice|Guess|Move|Operation)\s*:\s*([^\n\r]+)",
    re.IGNORECASE | re.MULTILINE,
)


def run_interactive(
    env,
    config: RunConfig,
    *,
    max_turns: int = 12,
    max_context_tokens: Optional[int] = None,
    loop_retries: int = 0,
    retry_temperatures: Sequence[float] = (0.6, 0.9),
) -> RunResult:
    """Corre un episodio interactivo aplicando compresión entre pasos.

    `max_context_tokens` y `loop_retries` replican el manejo del runner de
    Preserve Thinking, para que el sweep de estrategias sobre MTR sea comparable
    con las corridas binarias (mismos presupuestos y mismo trato anti-loop).
    """
    if config.model_call is None:
        raise ValueError("RunConfig.model_call es obligatorio.")
    strategy = get_strategy(config.strategy)
    history: List[dict] = []
    logs: List[TurnLog] = []
    obs = _env_initial(env, seed=config.seed or 0)
    stopped = False
    exit_reason = "timeout"

    for idx in range(max_turns):
        turn_obs = _with_mtr_turn_budget(obs, turn_idx=idx, max_turns=max_turns)
        context = _assemble_context(config.system_prompt, history, turn_obs, ablate=config.ablate, seed=config.seed or 0)
        raw = _call_with_seed(config.model_call, context, seed=(config.seed or 0) + idx)
        # Retry anti-loop: si el <think> rumia, re-tirar ESTE turno con sampling
        # (temperatura + seed distinto). Sin repeat_penalty/DRY (Qwen 3.6 -> emojis).
        loop_detected = detect_think_loop(raw)
        retries_used = 0
        loop_resolved: Optional[bool] = None
        if loop_detected and loop_retries > 0:
            loop_resolved = False
            for attempt in range(min(loop_retries, len(retry_temperatures))):
                retries_used += 1
                raw = _call_with_seed_temp(
                    config.model_call,
                    context,
                    seed=(config.seed or 0) + idx + 101 * (attempt + 1),
                    temperature=retry_temperatures[attempt],
                )
                if not detect_think_loop(raw):
                    loop_resolved = True
                    break
        ext = extract(raw)
        action = _extract_mtr_action(ext.answer) if isinstance(env, OfficialMTRGameEnv) else ext.answer
        action_type = _mtr_action_type(action)
        feedback, done, correct = env.step(action)
        invalid_action = _mtr_invalid_action(env, action, feedback, done=done)
        terminal_reason = _mtr_terminal_reason(
            done=done,
            correct=correct,
            invalid_action=invalid_action,
        )

        compressor_call = None
        if config.compressor_call is not None:
            def compressor_call(prompt):
                return _call_with_seed(
                    config.compressor_call,
                    prompt,
                    seed=10_000 + (config.seed or 0) + idx,
                )
        cres = strategy.compress(
            _turn_reasoning(ext.cot, action),
            source=config.source,
            llm_call=compressor_call,
        )
        usage = _last_usage(config.model_call)
        prompt_tokens = int(usage.get("prompt_tokens", config.token_counter(context)))
        completion_tokens = int(usage.get("completion_tokens", config.token_counter(raw)))
        logs.append(TurnLog(
            turn_idx=idx, cot=ext.cot, answer=action, compressed=cres.text, correct=correct,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            depends_on_prev=idx > 0, compression_ok=cres.ok,
            reference_answer=getattr(env, "reference_answer", None),
            grading_basis="env",
            memory_tokens=config.token_counter(cres.text) if cres.text else 0,
            raw_cot_tokens=config.token_counter(ext.cot) if ext.cot else 0,
            invalid_action=invalid_action,
            action_type=action_type,
            terminal_reason=terminal_reason,
            loop_detected=loop_detected,
            loop_retries=retries_used,
            loop_resolved=loop_resolved,
        ))
        history.append({
            "reasoning": cres.text,
            "answer": action,
            "retain": config.strategy != "discard",
            "retain_answer": config.strategy != "discard",
        })
        obs = feedback
        if done:
            stopped = True
            exit_reason = terminal_reason
            break
        # Watchdog de contexto: cortar cuando el presupuesto se agota, en vez de
        # depender solo de max_turns.
        if max_context_tokens and (prompt_tokens + completion_tokens) >= max_context_tokens:
            stopped = True
            exit_reason = "context_budget"
            logs[-1].terminal_reason = "context_budget"
            break

    if logs and not stopped and logs[-1].correct is None:
        logs[-1].correct = False
        logs[-1].terminal_reason = "timeout"
        exit_reason = "timeout"
    elif not logs:
        exit_reason = "empty_episode"

    return RunResult(task_id=env.task_id, config=config, logs=logs,
                     meta={"strategy": config.strategy, "source": config.source.value,
                           "seed": config.seed or 0, "dependency_level": "interactive",
                           "grade_kind": "env", "benchmark": "mtr_bench",
                           "exit_reason": exit_reason})


def _with_mtr_turn_budget(obs: str, *, turn_idx: int, max_turns: int) -> str:
    if turn_idx + 1 < max_turns:
        return str(obs)
    remaining = max(0, max_turns - turn_idx - 1)
    lines = [
        str(obs),
        "",
        f"FINAL ACTION REQUIRED. Experiment turn {turn_idx + 1}/{max_turns}; turns remaining after this: {remaining}.",
        "Close the thinking block immediately. Do not derive more and do not make another query.",
        "Your visible line must be your best final answer now, using the task's final-answer format: `My Answer: ...` or, for guessing games, `My Guess: ...`.",
    ]
    return "\n".join(lines)


# --- Entorno de juguete (testeable, sin datos externos) ----------------------


class ToyCounterEnv:
    """El agente debe llevar un total acumulado a lo largo de los pasos.

    El total previo vive en el razonamiento; si la compresión lo descarta, el agente
    no puede continuar -> mide la relevancia de c(·) en un bucle interactivo.
    """

    def __init__(self, increments=(3, 5, 2, 4), task_id: str = "toy-counter"):
        self.increments = list(increments)
        self.task_id = task_id
        self._i = 0
        self._total = 0

    def initial(self) -> str:
        self._i, self._total = 0, 0
        first = self.increments[0]
        self._total = first
        return (f"Empezás en 0. Sumá {first}. ¿Cuál es el total acumulado? "
                "Respondé solo con el número.")

    def step(self, action: str):
        pred = _last_int(action)
        correct = (pred == self._total)
        self._i += 1
        if self._i >= len(self.increments):
            return ("Fin del episodio.", True, correct)
        nxt = self.increments[self._i]
        self._total += nxt
        fb = (f"{'Correcto.' if correct else 'Seguimos.'} Ahora sumá {nxt} al total "
              "acumulado. ¿Cuál es el nuevo total? Respondé solo con el número.")
        return (fb, False, correct)


def _last_int(text: str) -> Optional[int]:
    nums = re.findall(r"-?\d+", text or "")
    return int(nums[-1]) if nums else None


def _env_initial(env, *, seed: int):
    try:
        return env.initial(seed=seed)
    except TypeError:
        return env.initial()


# --- Adaptador a datos reales de MTR-Bench -----------------------------------


class OfficialMTRGameEnv:
    """Adapter for official MTR-Bench JSONL tasks and game handlers."""

    def __init__(self, question: dict, *, handler_factory: Callable, task_id: Optional[str] = None):
        self.question = dict(question)
        self.title = _game_type(self.question)
        self.task_id = task_id or _mtr_task_id(self.question)
        self.reference_answer = self.question.get("answer")
        self._handler_factory = handler_factory
        self._handler = self._handler_factory(game_type=self.title, question=self.question)
        self._turns: List[dict] = []

    def initial(self, *, seed: Optional[int] = None) -> str:
        if seed is not None:
            random.seed(seed)
        self._turns = []
        self._handler = self._handler_factory(game_type=self.title, question=self.question)
        return self.question["prompt"] + MTR_ACTION_ONLY_SUFFIX

    def step(self, action: str):
        try:
            result, feedback = self._handler.parse_response(action)
        except Exception as exc:  # noqa: BLE001 - mirrors the upstream runner's defensive parse.
            result, feedback = "Invalid", f"Error parsing response: {exc}"
        complete = bool(self._handler.is_complete(result))
        invalid = str(result).lower() == "invalid"
        if invalid and "invalid" not in str(feedback or "").lower():
            feedback = f"Invalid: {feedback}"
        terminal = complete or invalid or _is_terminal_feedback(feedback)
        correct = True if complete else (False if terminal else None)
        self._turns.append({"action": action, "result": result, "feedback": feedback})
        if terminal:
            return feedback, True, correct
        return self._render_observation(), False, None

    def _render_observation(self) -> str:
        lines = [self.question["prompt"], "", "Interaction so far:"]
        for i, turn in enumerate(self._turns, start=1):
            lines.append(f"Turn {i} assistant action: {turn['result']}")
            lines.append(f"Turn {i} environment feedback: {turn['feedback']}")
        lines.append("")
        lines.append("Continue the same game. Use the required output format.")
        lines.append(MTR_ACTION_ONLY_SUFFIX.strip())
        return "\n".join(lines)


def _is_terminal_feedback(feedback: str) -> bool:
    text = str(feedback or "").lower()
    return "invalid" in text or "win" in text or "lose" in text


def _mtr_action_type(action: str) -> str:
    match = _MTR_ACTION_RE.search(action or "")
    return match.group(1).lower() if match else "unknown"


def _mtr_invalid_action(env, action: str, feedback: str, *, done: Optional[bool] = None) -> bool:
    if not isinstance(env, OfficialMTRGameEnv):
        return False
    if not _MTR_ACTION_RE.search(action or ""):
        return True
    if done is False:
        return False
    text = str(feedback or "").lower()
    return "invalid" in text


def _mtr_terminal_reason(*, done: bool, correct: Optional[bool], invalid_action: bool) -> str:
    if not done:
        return "not_terminal"
    if invalid_action:
        return "invalid_action"
    if correct is True:
        return "success"
    return "stopped_without_success"


def _extract_mtr_action(text: str) -> str:
    """Return the last action-looking line while preserving official formats.

    MTR handlers parse regexes such as `My Query:` and `My Answer:`. Local chat
    models often wrap a valid action in extra prose, so we pass the clean action
    line to the official handler instead of the full generation.
    """
    source = text or ""
    for _pos, action in sorted(_mtr_action_candidates(source), key=lambda item: item[0], reverse=True):
        return action
    return ""


def _mtr_action_candidates(source: str):
    candidates = []
    source = source or ""
    for match in _MTR_CANONICAL_ACTION_RE.finditer(source):
        if _mtr_action_is_historical(source, match.start()):
            continue
        action = _canonicalize_action(match.group(1))
        if _mtr_action_is_concrete(action):
            candidates.append((match.start(), action))

    for match in _MTR_LOOSE_ACTION_RE.finditer(source):
        if _mtr_action_is_historical(source, match.start()):
            continue
        prefix, payload = match.groups()
        action = _canonicalize_action(f"My {prefix}: {payload}")
        if _mtr_action_is_concrete(action):
            candidates.append((match.start(), action))
    return candidates


def _mtr_action_is_historical(source: str, start: int) -> bool:
    line_start = source.rfind("\n", 0, start) + 1
    prefix = source[line_start:start].lower()
    return bool(re.search(r"\b(turn|previous|prior|last|example|format)\b|you\s*:", prefix))


def _canonicalize_action(action: str) -> str:
    cleaned = " ".join((action or "").strip().split())
    match = re.match(
        r"my\s+(query|answer|choice|guess|move|operation)\s*:\s*(.*)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not match:
        return cleaned
    prefix, payload = match.groups()
    payload = _trim_action_payload(payload)
    return f"My {prefix.capitalize()}: {payload.strip()}"


def _trim_action_payload(payload: str) -> str:
    payload = (payload or "").strip().strip("`'\"")
    if "`" in payload:
        before_tick = payload.split("`", 1)[0].strip()
        if before_tick:
            payload = before_tick
    prose_markers = (
        " because ",
        " provided ",
        " works ",
        " which ",
        " where ",
        " since ",
        " so ",
        " then ",
    )
    lowered = f" {payload.lower()} "
    cut = len(payload)
    for marker in prose_markers:
        pos = lowered.find(marker)
        if pos >= 0:
            cut = min(cut, max(0, pos - 1))
    payload = payload[:cut].strip()
    return payload.rstrip("`'\".,;")


def _mtr_action_is_concrete(action: str) -> bool:
    match = re.match(
        r"my\s+(query|answer|choice|guess|move|operation)\s*:\s*(.*)",
        action or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return False
    payload = match.group(2).strip()
    if not payload or "..." in payload:
        return False
    if re.search(r"[\[\]()<>=]", payload):
        return False
    placeholder = re.compile(
        r"\b(?:a|b|c|d|i|j|p|pa|pb|pc|pd|arr|array|val|value|values|edge|operation|"
        r"your|query|answer|index|indices|position|positions|number|numbers|compare|"
        r"comparing|distinguish|provided|works|because|where)\b|\b[a-zA-Z]\d+\b",
        re.IGNORECASE,
    )
    return placeholder.search(payload) is None


def _mtr_task_id(question: dict) -> str:
    category = str(question.get("type", "mtr")).lower().replace(" ", "_")
    title = question.get("title", "task")
    qid = question.get("question_id", "0")
    difficulty = question.get("difficulty", "unknown")
    return f"mtr-{category}-{title}-{difficulty}-{qid}"


def _game_type(question: dict) -> str:
    return str(question.get("title", "")).split(".")[0].strip()


def load_mtr_bench(
    n: Optional[int] = None,
    *,
    path: Optional[str] = None,
    split: str = "test",
    categories: Optional[Sequence[str] | str] = None,
    game_types: Optional[Sequence[str] | str] = None,
) -> List:
    """Return official MTR-Bench environments from a local upstream checkout.

    `path` may point to the upstream repo root, its `problem/` directory, one
    category directory, one game directory, or a single JSONL file. When no local
    upstream exists and no explicit path was passed, toy environments are returned
    for offline harness tests.
    """
    base = Path(path) if path else DEFAULT_MTR_UPSTREAM
    if base.exists():
        records, root = _load_mtr_records(
            base, split=split, categories=categories, game_types=game_types
        )
        if not records:
            raise ValueError(f"No se encontraron tareas MTR para split={split!r} en {base}")
        factory = _load_official_handler_factory(root)
        envs = [OfficialMTRGameEnv(row, handler_factory=factory) for row in records]
        return envs[:n] if n else envs

    if path:
        raise FileNotFoundError(
            f"No existe MTR-Bench en {base}. Corré scripts/setup/download_mtr_bench.py primero."
        )

    envs = [ToyCounterEnv(increments=incs, task_id=f"toy-{i}")
            for i, incs in enumerate([(3, 5, 2, 4), (1, 1, 1, 1, 1), (10, -3, 7)])]
    return envs[:n] if n else envs


def _load_mtr_records(
    path: Path,
    *,
    split: str,
    categories: Optional[Sequence[str] | str],
    game_types: Optional[Sequence[str] | str],
) -> tuple[List[dict], Path]:
    root = _find_mtr_root(path)
    files = _select_mtr_jsonl_files(
        path, root=root, split=split, categories=categories, game_types=game_types
    )
    rows: List[dict] = []
    for fp in files:
        with fp.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    row.setdefault("_mtr_source_file", str(fp))
                    rows.append(row)
    return rows, root


def _find_mtr_root(path: Path) -> Path:
    candidates = [path if path.is_dir() else path.parent, *path.parents]
    for candidate in candidates:
        if (candidate / "game_handlers.py").exists():
            return candidate
    raise FileNotFoundError(
        f"No encontré game_handlers.py para MTR-Bench cerca de {path}. "
        "Usá el repo oficial descargado localmente."
    )


def _select_mtr_jsonl_files(
    path: Path,
    *,
    root: Path,
    split: str,
    categories: Optional[Sequence[str] | str],
    game_types: Optional[Sequence[str] | str],
) -> List[Path]:
    if path.is_file():
        return [path]

    cats = _normalize_filter(categories)
    games = _normalize_filter(game_types)
    base = path
    if (path / "problem").is_dir():
        base = path / "problem"
    if path == root and (root / "problem").is_dir():
        base = root / "problem"

    files: List[Path] = []
    for fp in sorted(base.rglob(f"{split}.jsonl")):
        rel = fp.relative_to(root / "problem") if (root / "problem") in fp.parents else fp.relative_to(base)
        parts = rel.parts
        category = parts[0] if len(parts) >= 3 else None
        game = parts[1] if len(parts) >= 3 else fp.parent.name
        if cats is not None and category not in cats:
            continue
        if games is not None and game not in games:
            continue
        files.append(fp)
    return files


def _normalize_filter(values: Optional[Sequence[str] | str]) -> Optional[set[str]]:
    if values is None or values == "all":
        return None
    if isinstance(values, str):
        return {v.strip() for v in values.split(",") if v.strip()}
    return {str(v).strip() for v in values if str(v).strip()}


def _load_official_handler_factory(root: Path) -> Callable:
    handler_path = (root / "game_handlers.py").resolve()
    if handler_path in _FACTORY_CACHE:
        return _FACTORY_CACHE[handler_path]
    digest = hashlib.sha1(str(handler_path).encode("utf-8")).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(f"_cotmem_mtr_game_handlers_{digest}", handler_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No pude importar handlers MTR desde {handler_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, "get_game_handler", None)
    if factory is None:
        raise ImportError(f"{handler_path} no define get_game_handler")
    _FACTORY_CACHE[handler_path] = factory
    return factory
