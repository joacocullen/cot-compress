"""Mini-reporte determinístico; el modelo nunca calcula ni corrige cifras."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_bytes, atomic_write_json
from .storage import utc_now


def build_report(run: dict[str, Any], metrics: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = artifact_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figures = _build_figures(metrics)
    for filename, svg in figures.items():
        atomic_write_bytes(figure_dir / filename, svg.encode())
    title = f"CoT-Compress Pro · {run['manifest_json']['experiment']['name']}"
    gate = metrics["gate"]
    summary = _summary(metrics)
    sections = [
        {"id": "protocol", "title": "Protocolo", "content": "message_history_v3; comparación pareada por tarea y seed."},
        {"id": "validity", "title": "Validez", "content": "; ".join(gate["reasons"]) or "Todos los gates disponibles pasaron."},
        {"id": "results", "title": "Resultados", "content": summary},
        {"id": "limitations", "title": "Limitaciones", "content": "Las cifras provisionales y celdas no-ok no alimentan el headline."},
    ]
    generated_at = utc_now()
    report = {
        "run_id": run["id"],
        "ready": run["state"] in {
            "completed",
            "completed_with_errors",
            "cancelled",
            "failed",
        },
        "gate": gate,
        "generated_at": generated_at,
        "title": title,
        "summary": summary,
        "sections": sections,
        "artifacts": {
            "html_url": f"/api/research/runs/{run['id']}/report?format=html",
            "html_download_url": (
                f"/api/research/runs/{run['id']}/report?format=html&download=true"
            ),
            "markdown_url": f"/api/research/runs/{run['id']}/report?format=markdown",
            "markdown_download_url": (
                f"/api/research/runs/{run['id']}/report?format=markdown&download=true"
            ),
            "json_download_url": (
                f"/api/research/runs/{run['id']}/report?format=json&download=true"
            ),
            "results_download_url": (
                f"/api/research/runs/{run['id']}/results?download=true"
            ),
            "zip_url": f"/api/research/runs/{run['id']}/export",
            "figures": [f"figures/{filename}" for filename in figures],
        },
    }
    markdown = _markdown(report, metrics, run, figures)
    document = _html_document(report, metrics, run, figures)
    atomic_write_bytes(artifact_dir / "report.md", markdown.encode())
    atomic_write_bytes(artifact_dir / "report.html", document.encode())
    atomic_write_json(artifact_dir / "report.json", report)
    return report


def _summary(metrics: dict[str, Any]) -> str:
    parts = [f"{metrics['n_ok']} de {metrics['n_total']} celdas válidas."]
    for benchmark, rows in metrics.get("by_benchmark", {}).items():
        candidates = []
        for strategy, row in rows.get("by_strategy", {}).items():
            if row.get("mean_score") is not None:
                candidates.append((row["mean_score"], strategy))
        if candidates:
            score, strategy = max(candidates)
            parts.append(f"{benchmark}: mayor score observado {score:.3f} ({strategy}).")
    return " ".join(parts)


def _markdown(
    report: dict[str, Any],
    metrics: dict[str, Any],
    run: dict[str, Any],
    figures: dict[str, str],
) -> str:
    lines = [f"# {report['title']}", "", f"Generado: {report['generated_at']}", "", report["summary"], ""]
    lines += ["## Gate de validez", "", f"**{report['gate']['status']}**", ""]
    for reason in report["gate"]["reasons"]:
        lines.append(f"- {reason}")
    lines += ["", "## Métricas por benchmark", ""]
    for benchmark, rows in metrics.get("by_benchmark", {}).items():
        lines += [f"### {benchmark}", "", "| Estrategia | n | Éxito | Score | Tokens | Latencia ms | Cache hit |", "|---|---:|---:|---:|---:|---:|---:|"]
        for strategy, row in rows.get("by_strategy", {}).items():
            lines.append(
                f"| {strategy} | {row['n_ok']} | {_fmt(row['success_rate'])} | {_fmt(row['mean_score'])} | "
                f"{_fmt(row['mean_total_tokens'], 0)} | {_fmt(row['mean_latency_ms'], 0)} | {_fmt(row['cache_hit_rate'])} |"
            )
        lines.append("")
    lines += ["## Figuras", ""]
    for filename in figures:
        lines += [f"![{filename}](figures/{filename})", ""]
    lines += ["## Provenance", "", "```json", _json_pretty(run["manifest_json"]), "```", ""]
    return "\n".join(lines)


def _html_document(
    report: dict[str, Any],
    metrics: dict[str, Any],
    run: dict[str, Any],
    figures: dict[str, str],
) -> str:
    rows = []
    for benchmark, values in metrics.get("by_benchmark", {}).items():
        for strategy, row in values.get("by_strategy", {}).items():
            rows.append(
                "<tr>"
                f"<td>{html.escape(benchmark)}</td><td>{html.escape(strategy)}</td>"
                f"<td>{row['n_ok']}</td><td>{_fmt(row['success_rate'])}</td>"
                f"<td>{_fmt(row['mean_score'])}</td><td>{_fmt(row['mean_total_tokens'], 0)}</td>"
                f"<td>{_fmt(row['mean_latency_ms'], 0)}</td><td>{_fmt(row['cache_hit_rate'])}</td>"
                "</tr>"
            )
    reasons = "".join(f"<li>{html.escape(reason)}</li>" for reason in report["gate"]["reasons"])
    figure_html = "".join(
        f'<figure><figcaption>{html.escape(filename.replace("_", " ").replace(".svg", ""))}</figcaption>{svg}</figure>'
        for filename, svg in figures.items()
    )
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(report['title'])}</title><style>
body{{background:#171714;color:#e9e5d9;font:15px system-ui;margin:0;padding:48px;line-height:1.5}}
main{{max-width:1120px;margin:auto}} h1{{font-size:34px}} .gate{{border-left:4px solid #c59a4a;padding:12px 18px;background:#22211d}}
table{{width:100%;border-collapse:collapse;margin:24px 0}} th,td{{padding:10px;border-bottom:1px solid #444;text-align:right}} th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
code,pre{{font-family:ui-monospace,monospace}} pre{{white-space:pre-wrap;background:#111;padding:18px;overflow:auto}}
figure{{margin:40px 0;border-top:1px solid #444;padding-top:18px;overflow:auto}} figcaption{{font:600 13px ui-monospace,monospace;text-transform:uppercase;letter-spacing:.08em;color:#c99b47;margin-bottom:12px}}
</style></head><body><main><p>RESEARCH REPORT · {html.escape(report['generated_at'])}</p>
<h1>{html.escape(report['title'])}</h1><p>{html.escape(report['summary'])}</p>
<section class="gate"><strong>{html.escape(report['gate']['status'])}</strong><ul>{reasons}</ul></section>
<h2>Métricas verificadas</h2><table><thead><tr><th>Benchmark</th><th>Estrategia</th><th>n</th><th>Éxito</th><th>Score</th><th>Tokens</th><th>Latencia</th><th>Cache</th></tr></thead><tbody>{''.join(rows)}</tbody></table>{figure_html}
<h2>Provenance</h2><pre>{html.escape(_json_pretty(run['manifest_json']))}</pre></main></body></html>"""


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _json_pretty(value: Any) -> str:
    import json

    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _series(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for benchmark, values in metrics.get("by_benchmark", {}).items():
        for strategy, row in values.get("by_strategy", {}).items():
            out.append({"benchmark": benchmark, "strategy": strategy, **row})
    return out


def _svg_shell(title: str, width: int, height: int, content: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}" '
        f'viewBox="0 0 {width} {height}" width="100%" style="min-width:680px;background:#1d1c18">'
        f'<rect width="{width}" height="{height}" fill="#1d1c18"/>'
        f'<text x="24" y="30" fill="#e9e5d9" font-family="system-ui" font-size="16" font-weight="600">{html.escape(title)}</text>'
        f'{content}</svg>'
    )


def _build_figures(metrics: dict[str, Any]) -> dict[str, str]:
    rows = _series(metrics)
    return {
        "01_score_ci.svg": _score_figure(rows),
        "02_pareto_tokens_score.svg": _pareto_figure(rows),
        "03_token_breakdown.svg": _tokens_figure(rows),
        "04_latency_cache.svg": _operations_figure(rows),
        "05_status.svg": _status_figure(metrics.get("status_counts", {})),
        "06_task_matrix.svg": _matrix_figure(metrics.get("task_matrix", [])),
    }


def _score_figure(rows: list[dict[str, Any]]) -> str:
    height = max(110, 66 + 30 * len(rows))
    parts = []
    for index, row in enumerate(rows):
        y = 58 + index * 30
        value = float(row.get("mean_score") or 0)
        width = max(0, min(1, value)) * 520
        label = f"{row['benchmark']} · {row['strategy']}"
        parts.append(f'<text x="24" y="{y + 13}" fill="#bdb8aa" font-family="ui-monospace" font-size="11">{html.escape(label[:34])}</text>')
        parts.append(f'<rect x="270" y="{y}" width="{width:.1f}" height="17" fill="#c99b47"/>')
        ci = row.get("score_ci95") or [value, value]
        x1, x2 = 270 + float(ci[0]) * 520, 270 + float(ci[1]) * 520
        parts.append(f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{y + 8.5}" y2="{y + 8.5}" stroke="#8ec4d6" stroke-width="2"/>')
        parts.append(f'<text x="{min(810, 278 + width):.1f}" y="{y + 13}" fill="#e9e5d9" font-family="ui-monospace" font-size="11">{value:.3f}</text>')
    return _svg_shell("Score oficial medio e IC 95% por tarea", 900, height, "".join(parts))


def _pareto_figure(rows: list[dict[str, Any]]) -> str:
    max_tokens = max([float(row.get("mean_total_tokens") or 0) for row in rows] + [1])
    parts = [
        '<line x1="80" y1="350" x2="850" y2="350" stroke="#666"/>',
        '<line x1="80" y1="55" x2="80" y2="350" stroke="#666"/>',
        '<text x="700" y="386" fill="#aaa" font-size="11" font-family="ui-monospace">tokens medios →</text>',
        '<text x="14" y="70" fill="#aaa" font-size="11" font-family="ui-monospace">score ↑</text>',
    ]
    for index, row in enumerate(rows):
        x = 80 + 750 * float(row.get("mean_total_tokens") or 0) / max_tokens
        y = 350 - 285 * max(0, min(1, float(row.get("mean_score") or 0)))
        color = "#c99b47" if index % 2 == 0 else "#8ec4d6"
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}"/>')
        parts.append(f'<text x="{x + 9:.1f}" y="{y + 4:.1f}" fill="#ddd" font-size="10" font-family="ui-monospace">{html.escape(str(row["strategy"])[:18])}</text>')
    return _svg_shell("Frontera descriptiva desempeño–tokens", 900, 410, "".join(parts))


def _tokens_figure(rows: list[dict[str, Any]]) -> str:
    max_total = max([float(row.get("mean_total_tokens") or 0) for row in rows] + [1])
    height = max(110, 66 + 30 * len(rows))
    parts = []
    for index, row in enumerate(rows):
        y = 58 + index * 30
        values = [
            float(row.get("mean_prompt_tokens") or 0),
            float(row.get("mean_completion_tokens") or 0),
            float(row.get("mean_compression_tokens") or 0),
        ]
        colors = ("#c99b47", "#8ec4d6", "#777269")
        x = 270.0
        parts.append(f'<text x="24" y="{y + 13}" fill="#bdb8aa" font-family="ui-monospace" font-size="11">{html.escape(str(row["strategy"])[:28])}</text>')
        for value, color in zip(values, colors):
            width = value / max_total * 540
            parts.append(f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="17" fill="{color}"/>')
            x += width
    parts.append('<text x="270" y="50" fill="#c99b47" font-size="10">prompt</text><text x="330" y="50" fill="#8ec4d6" font-size="10">completion</text><text x="415" y="50" fill="#aaa" font-size="10">compression</text>')
    return _svg_shell("Composición media de tokens", 900, height, "".join(parts))


def _operations_figure(rows: list[dict[str, Any]]) -> str:
    max_latency = max([float(row.get("mean_latency_ms") or 0) for row in rows] + [1])
    height = max(110, 66 + 32 * len(rows))
    parts = []
    for index, row in enumerate(rows):
        y = 58 + index * 32
        latency = float(row.get("mean_latency_ms") or 0) / max_latency * 300
        cache = float(row.get("cache_hit_rate") or 0) * 300
        parts.append(f'<text x="24" y="{y + 12}" fill="#bbb" font-family="ui-monospace" font-size="11">{html.escape(str(row["strategy"])[:24])}</text>')
        parts.append(f'<rect x="240" y="{y}" width="{latency:.1f}" height="11" fill="#c99b47"/>')
        parts.append(f'<rect x="570" y="{y}" width="{cache:.1f}" height="11" fill="#8ec4d6"/>')
    parts.append('<text x="240" y="50" fill="#c99b47" font-size="10">latencia media</text><text x="570" y="50" fill="#8ec4d6" font-size="10">cache hit ponderado</text>')
    return _svg_shell("Latencia y reutilización de KV cache", 900, height, "".join(parts))


def _status_figure(counts: dict[str, Any]) -> str:
    total = max(sum(int(value) for value in counts.values()), 1)
    parts = []
    x = 40.0
    colors = {"ok": "#c99b47", "truncated": "#8ec4d6", "error": "#8a7567", "invalid": "#6e687e", "cancelled": "#555"}
    for status, value in sorted(counts.items()):
        width = int(value) / total * 800
        parts.append(f'<rect x="{x:.1f}" y="60" width="{width:.1f}" height="28" fill="{colors.get(status, "#666")}"/>')
        if width > 40:
            parts.append(f'<text x="{x + 5:.1f}" y="79" fill="#111" font-size="10" font-family="ui-monospace">{html.escape(status)} {value}</text>')
        x += width
    return _svg_shell("Estado de todas las celdas — sin borrar fallas", 900, 120, "".join(parts))


def _matrix_figure(records: list[dict[str, Any]]) -> str:
    tasks = []
    strategies = []
    for record in records:
        task = f"{record.get('benchmark')}:{record.get('task_id')}"
        strategy = str(record.get("strategy_id"))
        if task not in tasks:
            tasks.append(task)
        if strategy not in strategies:
            strategies.append(strategy)
    tasks = tasks[:40]
    cell_w, cell_h = 82, 22
    width = max(700, 250 + cell_w * len(strategies))
    height = max(110, 75 + cell_h * len(tasks))
    lookup = {
        (f"{r.get('benchmark')}:{r.get('task_id')}", str(r.get("strategy_id"))): r
        for r in records
    }
    parts = []
    for col, strategy in enumerate(strategies):
        parts.append(f'<text x="{245 + col * cell_w}" y="52" fill="#bbb" font-size="9" font-family="ui-monospace">{html.escape(strategy[:11])}</text>')
    for row_idx, task in enumerate(tasks):
        y = 62 + row_idx * cell_h
        parts.append(f'<text x="18" y="{y + 14}" fill="#aaa" font-size="9" font-family="ui-monospace">{html.escape(task[:36])}</text>')
        for col, strategy in enumerate(strategies):
            record = lookup.get((task, strategy), {})
            score = record.get("score")
            color = _score_color(float(score)) if isinstance(score, (int, float)) and record.get("status") == "ok" else "#4b4943"
            parts.append(f'<rect x="{240 + col * cell_w}" y="{y}" width="{cell_w - 3}" height="{cell_h - 3}" fill="{color}"/>')
    return _svg_shell("Matriz tarea × estrategia", width, height, "".join(parts))


def _score_color(score: float) -> str:
    value = max(0.0, min(1.0, score))
    low, high = (42, 41, 36), (201, 155, 71)
    rgb = tuple(round(a + (b - a) * value) for a, b in zip(low, high))
    return "#" + "".join(f"{channel:02x}" for channel in rgb)
