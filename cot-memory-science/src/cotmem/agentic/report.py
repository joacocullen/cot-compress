"""Reporte HTML standalone del harness agentico Preserve Thinking.

Portado (estetica y helpers de verificacion) desde el reporte de comportamiento
de Juan Wisznia en la rama ``feat/preserve-thinking-tau2-eval``
(``preserve-thinking-eval/harness/build_report.py``): fondo oscuro
(``#0f1117``), columnas visible_history en azules (``#89b4ff``) / preserve_thinking
en magentas (``#ff9ec2``), bloque ``.think`` monoespaciado con borde punteado,
bloque ``.says`` con borde izquierdo verde, badges de reward ok/bad, y el
mismo par de funciones anti-alucinacion ``norm()``/``verify()``: toda cita que
el reporte muestra se verifica primero como substring literal (normalizado)
del propio record del que fue extraida; si no verifica, se marca con "no
verificada" y no se muestra como cita.

Diferencia clave con el original: aquel operaba sobre sesiones tau2 airline
anotadas a mano por subagentes. Este es *benchmark-agnostico* y genera todo a
partir de ``runs.jsonl`` (``AgenticRunRecord``/``AgenticTurnLog``, ver
``schema.py``) mas las metricas agregadas (``metrics.aggregate_agentic_results``,
``metrics.mcnemar_exact``) y el modelo de costo (``analysis/cost_model.py``).

``AgenticTurnLog`` no tiene un campo de razonamiento separado: el texto crudo
del turno (que puede o no traer un bloque ``<think>...</think>`` embebido,
segun el adapter) vive en ``AgenticTurnLog.content``. Este modulo siempre
corre ``cotmem.extraction.extract`` sobre ``content`` para separar
reasoning/respuesta (``parse_turn_log()``); si el texto ya viene limpio
(como hoy en los adapters de tool_sandbox_official/tau2_bench, que ya extraen
antes de loguear), ``extract()`` es un no-op seguro y devuelve
``had_explicit_cot=False``.

Python 3.10 compatible. Solo libreria estandar (sin jinja2/matplotlib/etc.).
"""

from __future__ import annotations

import argparse
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from ..extraction import extract
from .metrics import aggregate_agentic_results, load_agentic_results
from .schema import PRESERVE_THINKING, VISIBLE_HISTORY, AgenticRunRecord, AgenticTurnLog


REASONING_TRUNCATE_CHARS = 320


# --- Helpers portados (norm/verify) -----------------------------------------


def norm(s: str) -> str:
    """Colapsa whitespace y pasa a minusculas, para comparar texto de forma robusta."""
    return re.sub(r"\s+", " ", s or "").strip().lower()


def verify(quote: str, haystacks: Sequence[str]) -> bool:
    """True si `quote` (normalizado) aparece como substring literal en algun haystack."""
    q = norm(quote)
    return bool(q) and any(q in norm(h) for h in haystacks)


# --- Parseo de turnos --------------------------------------------------------


@dataclass
class ParsedTurn:
    turn_idx: int
    action_type: str
    reasoning: str
    answer: str
    had_explicit_cot: bool
    tool_name: Optional[str]
    raw_content: str


def parse_turn_log(log: AgenticTurnLog) -> ParsedTurn:
    """Separa reasoning/respuesta de un `AgenticTurnLog` usando el extractor compartido."""
    ext = extract(log.content or "")
    return ParsedTurn(
        turn_idx=log.turn_idx,
        action_type=log.action_type,
        reasoning=ext.cot,
        answer=ext.answer,
        had_explicit_cot=ext.had_explicit_cot,
        tool_name=log.tool_name,
        raw_content=log.content or "",
    )


# --- Pares (visible_history, preserve_thinking) ------------------------------


def build_pairs(
    records: Sequence[AgenticRunRecord],
) -> dict[tuple[str, str, int], dict[str, AgenticRunRecord]]:
    """Agrupa records por (benchmark, task_id, seed) -> {condition: record}."""
    pairs: dict[tuple[str, str, int], dict[str, AgenticRunRecord]] = {}
    for record in records:
        key = (record.benchmark, record.task_id, int(record.seed))
        pairs.setdefault(key, {})[record.condition] = record
    return pairs


def split_concordant_discordant(
    pairs: dict[tuple[str, str, int], dict[str, AgenticRunRecord]],
) -> tuple[list[tuple], list[tuple]]:
    """Separa pares completos (con ambas condiciones) en discordantes/concordantes por success.

    Devuelve dos listas de ``(key, record_visible, record_preserve)``.
    Un par es discordante si ``_is_success`` difiere entre condiciones; un par
    incompleto (falta una condicion) se ignora.
    """
    concordant = []
    discordant = []
    for key, by_condition in sorted(pairs.items()):
        visible = by_condition.get(VISIBLE_HISTORY)
        preserve = by_condition.get(PRESERVE_THINKING)
        if visible is None or preserve is None:
            continue
        v_ok = _is_success(visible)
        p_ok = _is_success(preserve)
        item = (key, visible, preserve)
        if v_ok is not None and p_ok is not None and v_ok != p_ok:
            discordant.append(item)
        else:
            concordant.append(item)
    return discordant, concordant


def _is_success(record: AgenticRunRecord) -> Optional[bool]:
    if record.success is not None:
        return bool(record.success)
    try:
        return float(record.score) >= 1.0
    except (TypeError, ValueError):
        return None


# --- Render HTML --------------------------------------------------------------


CSS = """
:root{--bg:#0f1117;--card:#1a1d27;--visible:#1b2436;--preserve:#2b1e28;--mark:#ffd84d;}
*{box-sizing:border-box}
body{background:var(--bg);color:#e6e8ee;font-family:-apple-system,Segoe UI,Roboto,sans-serif;
 line-height:1.5;margin:0;padding:32px 20px 80px}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:26px;margin:0 0 6px}
h2{font-size:20px;margin:8px 0}
.sub{color:#9aa3b5;margin:0 0 8px;font-size:15px}
.legend{color:#9aa3b5;font-size:13px;margin:0 0 28px}
table.summary{border-collapse:collapse;width:100%;margin:12px 0 28px;font-size:13.5px}
table.summary th,table.summary td{border:1px solid #262a36;padding:6px 10px;text-align:right}
table.summary th:first-child,table.summary td:first-child{text-align:left}
table.summary th{background:#181b24;color:#9aa3b5;font-weight:600}
.block{background:#181b24;border:1px solid #262a36;border-radius:10px;padding:14px 18px;margin:0 0 22px}
.block b{color:#e6e8ee}
.verdict{font-weight:700}
.verdict.preserve{color:#ff9ec2}
.verdict.discard{color:#89b4ff}
.sec-h{font-size:19px;margin:36px 0 4px;padding-top:14px;border-top:1px solid #2a2e3a}
.sec-d{color:#9aa3b5;font-size:14px;margin:0 0 18px}
.card{background:var(--card);border-radius:12px;padding:18px 20px;margin:0 0 22px;
 border:1px solid #262a36}
.card-h{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px}
.tnum{font-weight:700;font-size:16px;color:#8ab4ff}
.title{font-weight:600;font-size:16px;flex:1}
.reward{font-size:12px;padding:2px 8px;border-radius:20px;font-weight:600}
.reward.ok{background:#123d24;color:#5be08a}
.reward.bad{background:#3d1218;color:#ff7a90}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px}
@media(max-width:820px){.cols{grid-template-columns:1fr}}
.arm{border-radius:10px;padding:12px 14px}
.arm.visible_history{background:linear-gradient(180deg,#1b2436,#161c2b);border:1px solid #2a3550}
.arm.preserve_thinking{background:linear-gradient(180deg,#2b1e28,#211823);border:1px solid #4a2d3a}
.arm-h{font-weight:700;text-transform:uppercase;font-size:13px;letter-spacing:1px;margin-bottom:8px}
.arm.visible_history .arm-h{color:#89b4ff}
.arm.preserve_thinking .arm-h{color:#ff9ec2}
.turn{margin:10px 0}
.turn-h{font-size:11px;text-transform:uppercase;letter-spacing:.5px;color:#8a92a6;margin:8px 0 4px}
.think{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;
 background:#12151d;border-radius:6px;padding:9px 11px;color:#b9c0d0;white-space:pre-wrap;
 border:1px dashed #333a4a;margin-bottom:6px}
.says{font-size:13.5px;background:#0e1a12;border-left:3px solid #3a7a4e;border-radius:4px;
 padding:9px 11px;color:#d3e6d9;white-space:pre-wrap}
.toolcall{font-size:12.5px;color:#c9a24a;margin-top:4px}
.v{color:#5be08a}
.v.warn{color:#e0a75b}
mark{background:var(--mark);color:#1a1207;padding:1px 2px;border-radius:2px;font-weight:600}
.foot{color:#6b7284;font-size:12px;margin-top:40px;text-align:center}
"""


def _fmt(value) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return html.escape(str(value))
    if v != v:  # NaN
        return "-"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.3f}"


def _truncate(text: str, limit: int = REASONING_TRUNCATE_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _reward_badge(record: AgenticRunRecord) -> str:
    ok = _is_success(record)
    cls = "ok" if ok else "bad"
    label = "ok" if ok else ("?" if ok is None else "bad")
    return f'<span class="reward {cls}">{html.escape(record.condition)}: {label} (score={_fmt(record.score)})</span>'


def _render_summary_table(metrics: dict) -> str:
    rows = []
    for condition in (VISIBLE_HISTORY, PRESERVE_THINKING):
        row = metrics.get(condition)
        if not isinstance(row, dict):
            continue
        rows.append(
            "<tr>"
            f"<td>{html.escape(condition)}</td>"
            f"<td>{_fmt(row.get('mean_score'))}</td>"
            f"<td>{_fmt(row.get('success_rate'))}</td>"
            f"<td>{_fmt(row.get('mean_prompt_tokens'))}</td>"
            f"<td>{_fmt(row.get('mean_completion_tokens'))}</td>"
            f"<td>{_fmt(row.get('mean_prompt_reasoning_tokens'))}</td>"
            f"<td>{_fmt(row.get('mean_turn_count'))}</td>"
            "</tr>"
        )
    return (
        '<table class="summary">'
        "<tr><th>condicion</th><th>score medio</th><th>success rate</th>"
        "<th>tokens prompt</th><th>tokens completion</th><th>tokens reasoning</th>"
        "<th>turnos</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _render_mcnemar_block(metrics: dict) -> str:
    mcnemar = (metrics.get("paired_delta_preserve_vs_visible") or {}).get("mcnemar", {})
    n_pairs = mcnemar.get("n_pairs", 0)
    n01 = mcnemar.get("n01", 0)
    n10 = mcnemar.get("n10", 0)
    p_value = mcnemar.get("p_value")
    return (
        '<div class="block">'
        "<h2>McNemar exacto (preserve vs. visible)</h2>"
        f"<p>Pares discordantes evaluados: <b>{n_pairs}</b> "
        f"&mdash; n01 (visible acierta, preserve falla): <b>{n01}</b>, "
        f"n10 (preserve acierta, visible falla): <b>{n10}</b>.</p>"
        f"<p>p-value (test binomial exacto, dos colas): <b>{_fmt(p_value)}</b></p>"
        "</div>"
    )


def _render_cost_block(records: Sequence[AgenticRunRecord]) -> str:
    """Bloque del modelo de costo: Sum r (reasoning), Sum a (respuesta), K, breakeven, veredicto."""
    try:
        from ..analysis.cost_model import breakeven_reasoning, decide, spec_qwen36_35b_a3b
    except ImportError:
        return ""

    sum_r = 0.0
    sum_a = 0.0
    for record in records:
        for log in record.logs:
            parsed = parse_turn_log(log)
            sum_r += _count_words(parsed.reasoning)
            sum_a += _count_words(parsed.answer)

    spec = spec_qwen36_35b_a3b()
    if sum_a <= 0 and sum_r <= 0:
        return (
            '<div class="block"><h2>Modelo de costo</h2>'
            "<p>No hay tokens de reasoning/respuesta para estimar el frontier.</p></div>"
        )
    r_star = breakeven_reasoning(spec, sum_a)
    verdict = decide(spec, sum_r, sum_a)
    verdict_cls = "preserve" if verdict == "preserve" else "discard"
    return (
        '<div class="block">'
        "<h2>Modelo de costo (frontier preserve/discard)</h2>"
        f"<p>Modelo: <b>{html.escape(spec.name)}</b> (K = {spec.crossover_k:,.0f})</p>"
        f"<p>&Sigma;r (reasoning acumulado, aprox. por palabras): <b>{sum_r:,.0f}</b> "
        f"&mdash; &Sigma;a (respuesta acumulada): <b>{sum_a:,.0f}</b></p>"
        f"<p>Breakeven de reasoning para este &Sigma;a: <b>{r_star:,.0f}</b></p>"
        f'<p>Veredicto de costo: <span class="verdict {verdict_cls}">{html.escape(verdict).upper()}</span> '
        "es la politica mas barata para esta corrida (esto es solo el eje de "
        "costo computacional, no dice nada de calidad de respuesta).</p>"
        "</div>"
    )


def _count_words(text: str) -> int:
    return len((text or "").split())


def _render_turn(parsed: ParsedTurn, haystack: str) -> str:
    parts = ['<div class="turn">']
    parts.append(f'<div class="turn-h">turno {parsed.turn_idx} &middot; {html.escape(parsed.action_type)}</div>')
    if parsed.reasoning:
        truncated = _truncate(parsed.reasoning)
        ok = verify(truncated, [haystack]) if len(truncated) == len(parsed.reasoning) else verify(parsed.reasoning, [haystack])
        mark = '<span class="v">verificado</span>' if ok else '<span class="v warn">&#9888; no verificado</span>'
        parts.append(f'<div class="think">{html.escape(truncated)}</div>')
        parts.append(f'<div style="font-size:11px;margin-bottom:6px">{mark}</div>')
    if parsed.answer:
        ok = verify(parsed.answer, [haystack])
        mark = '<span class="v">verificado</span>' if ok else '<span class="v warn">&#9888; no verificado</span>'
        parts.append(f'<div class="says">{html.escape(parsed.answer)}</div>')
        parts.append(f'<div style="font-size:11px;margin-top:2px">{mark}</div>')
    if parsed.tool_name:
        parts.append(f'<div class="toolcall">tool call: <b>{html.escape(parsed.tool_name)}</b></div>')
    parts.append("</div>")
    return "".join(parts)


def _record_haystack(record: AgenticRunRecord) -> str:
    """Todo el texto crudo del record, para verificar citas contra la propia fuente."""
    return " ".join(log.content or "" for log in record.logs)


def _arm_column(condition_label: str, record: AgenticRunRecord) -> str:
    haystack = _record_haystack(record)
    turns_html = "".join(
        _render_turn(parse_turn_log(log), haystack) for log in record.logs
    )
    return (
        f'<div class="arm {html.escape(record.condition)}">'
        f'<div class="arm-h">{html.escape(condition_label)}</div>'
        f"{turns_html}"
        "</div>"
    )


def _render_pair_card(key: tuple, visible: AgenticRunRecord, preserve: AgenticRunRecord) -> str:
    benchmark, task_id, seed = key
    return (
        '<section class="card">'
        '<div class="card-h">'
        f'<span class="tnum">{html.escape(str(task_id))}</span>'
        f'<span class="title">{html.escape(benchmark)} &middot; seed={seed}</span>'
        f"{_reward_badge(visible)} {_reward_badge(preserve)}"
        "</div>"
        '<div class="cols">'
        f'{_arm_column("visible_history", visible)}'
        f'{_arm_column("preserve_thinking", preserve)}'
        "</div>"
        "</section>"
    )


def build_report_html(records: Sequence[AgenticRunRecord]) -> str:
    """Genera el documento HTML completo (standalone, CSS inline) para `records`."""
    metrics = aggregate_agentic_results(records)
    pairs = build_pairs(records)
    discordant, concordant = split_concordant_discordant(pairs)

    body = [_render_summary_table(metrics)]
    body.append(_render_mcnemar_block(metrics))
    body.append(_render_cost_block(records))

    body.append('<div class="sec-h">Pares discordantes</div>')
    body.append(
        '<p class="sec-d">El resultado (success/score) difiere entre visible_history '
        "y preserve_thinking para la misma tarea+seed.</p>"
    )
    if discordant:
        for key, visible, preserve in discordant:
            body.append(_render_pair_card(key, visible, preserve))
    else:
        body.append('<p class="sec-d">(ninguno)</p>')

    body.append('<div class="sec-h">Pares concordantes</div>')
    body.append(
        '<p class="sec-d">Mismo resultado en ambas condiciones; interesa el '
        "contraste de tokens/razonamiento, no el resultado.</p>"
    )
    if concordant:
        for key, visible, preserve in concordant:
            body.append(_render_pair_card(key, visible, preserve))
    else:
        body.append('<p class="sec-d">(ninguno)</p>')

    n_records = len(records)
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reporte agentico Preserve Thinking</title><style>{CSS}</style></head>
<body><div class="wrap">
<h1>Reporte agentico: visible_history vs. preserve_thinking</h1>
<p class="sub">{n_records} registros cargados desde runs.jsonl</p>
<p class="legend">Unico cambio entre condiciones: <b>preserve_thinking</b> re-inyecta el
razonamiento (&lt;think&gt;) del propio turno anterior del agente; <b>visible_history</b>
no. Cada cita se verifica como substring literal (normalizado) del propio record;
si no verifica, se marca &#9888;.</p>
{''.join(body)}
<p class="foot">Generado por cotmem.agentic.report a partir de runs.jsonl. Sin datos hardcodeados de ningun benchmark especifico.</p>
</div></body></html>"""


def build_report(results_dir: str, out_path: Optional[str] = None) -> str:
    runs_path = str(Path(results_dir) / "runs.jsonl")
    records = load_agentic_results(runs_path)
    doc = build_report_html(records)
    out = Path(out_path) if out_path else Path(results_dir) / "report.html"
    out.write_text(doc, encoding="utf-8")
    return str(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="directorio con runs.jsonl")
    parser.add_argument("--out", default=None, help="ruta del HTML de salida (default: <results-dir>/report.html)")
    args = parser.parse_args()
    out = build_report(args.results_dir, args.out)
    print(f"[agentic] reporte escrito en {out}")


if __name__ == "__main__":
    main()
