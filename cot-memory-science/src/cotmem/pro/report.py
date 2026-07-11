"""Deterministic, source-traceable Markdown/standalone-HTML/ZIP report builder."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from .schema import ExperimentManifest


@dataclass(frozen=True)
class ReportArtifacts:
    markdown: Path
    html: Path
    bundle: Path
    figures: tuple[Path, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "markdown": str(self.markdown),
            "html": str(self.html),
            "bundle": str(self.bundle),
            "figures": [str(path) for path in self.figures],
        }


def build_report_bundle(
    manifest: ExperimentManifest,
    metrics: Mapping[str, Any],
    *,
    out_dir: str | Path,
) -> ReportArtifacts:
    """Build one technical report from computed facts; never recompute numbers."""

    manifest.validate()
    if int(metrics.get("protocol_version") or 0) != manifest.protocol_version:
        raise ValueError("Report metrics and manifest protocol versions differ")
    out = Path(out_dir).expanduser().resolve()
    figures_dir = out / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    metrics_path = out / "metrics.json"
    _atomic_text(manifest_path, json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    _atomic_text(metrics_path, json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    figure_specs = _figure_specs(metrics)
    figures: list[Path] = []
    embedded_svgs: dict[str, str] = {}
    for name, title, rows, unit in figure_specs:
        svg = render_horizontal_bar_svg(rows, title=title, unit=unit)
        path = figures_dir / name
        _atomic_text(path, svg)
        figures.append(path)
        embedded_svgs[name] = svg

    markdown = _render_markdown(manifest, metrics, figure_specs)
    html_text = _render_html(manifest, metrics, embedded_svgs)
    markdown_path = out / "report.md"
    html_path = out / "report.html"
    _atomic_text(markdown_path, markdown)
    _atomic_text(html_path, html_text)

    bundle_manifest = _bundle_manifest(
        out,
        [manifest_path, metrics_path, markdown_path, html_path, *figures],
    )
    bundle_manifest_path = out / "bundle_manifest.json"
    _atomic_text(bundle_manifest_path, json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n")
    bundle_path = out / "report_bundle.zip"
    _deterministic_zip(
        bundle_path,
        out,
        [manifest_path, metrics_path, markdown_path, html_path, bundle_manifest_path, *figures],
    )
    return ReportArtifacts(
        markdown=markdown_path,
        html=html_path,
        bundle=bundle_path,
        figures=tuple(figures),
    )


def render_horizontal_bar_svg(
    rows: Sequence[tuple[str, Optional[float]]],
    *,
    title: str,
    unit: str = "number",
) -> str:
    """Small dependency-free chart with labels and semantic text fallbacks."""

    clean = [(str(label), _number(value)) for label, value in rows]
    width = 900
    left = 310
    right = 110
    row_height = 34
    height = 78 + max(1, len(clean)) * row_height
    values = [value for _, value in clean if value is not None and value >= 0]
    maximum = max(values, default=1.0) or 1.0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 {width} {height}">',
        f'<title id="title">{html.escape(title)}</title>',
        f'<desc id="desc">{html.escape(_chart_description(clean, unit))}</desc>',
        '<style>text{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;fill:#d7d4cd}.title{font:600 18px system-ui,sans-serif}.label{font-size:12px}.value{font-size:12px;fill:#f2c55c}.track{fill:#292b2c}.bar{fill:#b58a35}</style>',
        '<rect width="100%" height="100%" fill="#171918"/>',
        f'<text x="20" y="32" class="title">{html.escape(title)}</text>',
    ]
    for index, (label, value) in enumerate(clean):
        y = 58 + index * row_height
        lines.append(f'<text x="20" y="{y + 14}" class="label">{html.escape(_truncate(label, 42))}</text>')
        lines.append(f'<rect x="{left}" y="{y}" width="{width-left-right}" height="18" rx="2" class="track"/>')
        if value is not None:
            bar_width = max(1.0, (width - left - right) * max(0.0, value) / maximum)
            lines.append(f'<rect x="{left}" y="{y}" width="{bar_width:.2f}" height="18" rx="2" class="bar"/>')
            lines.append(f'<text x="{width-right+10}" y="{y + 14}" class="value">{html.escape(_format(value, unit))}</text>')
        else:
            lines.append(f'<text x="{width-right+10}" y="{y + 14}" class="value">NA</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _figure_specs(metrics: Mapping[str, Any]):
    score_rows: list[tuple[str, Optional[float]]] = []
    token_rows: list[tuple[str, Optional[float]]] = []
    latency_rows: list[tuple[str, Optional[float]]] = []
    cache_rows: list[tuple[str, Optional[float]]] = []
    for benchmark, block in sorted(dict(metrics.get("by_benchmark") or {}).items()):
        for strategy, row in sorted(dict(block.get("strategies") or {}).items()):
            label = f"{benchmark} / {strategy}"
            score_rows.append((label, _number(row.get("mean_official_score"))))
            token_rows.append((label, _number(row.get("mean_total_tokens"))))
            latency_rows.append((label, _number(row.get("mean_wall_time_ms"))))
            cache_rows.append((label, _number(row.get("weighted_cache_hit_rate"))))
    return (
        ("official_score.svg", "Official score by benchmark and strategy", tuple(score_rows), "number"),
        ("tokens.svg", "Mean model tokens per valid cell", tuple(token_rows), "tokens"),
        ("latency.svg", "Mean wall latency per valid cell", tuple(latency_rows), "milliseconds"),
        ("cache.svg", "Weighted prompt-cache hit rate", tuple(cache_rows), "percent"),
    )


def _render_markdown(manifest: ExperimentManifest, metrics: Mapping[str, Any], specs) -> str:
    gate = dict(metrics.get("interpretation_gate") or {})
    label = "Apto para interpretación" if gate.get("passed") else "Solo diagnóstico"
    lines = [
        f"# {manifest.experiment_name}",
        "",
        "## Resumen técnico",
        "",
        f"**Estado científico: {label}.** Se completaron {metrics.get('n_records', 0)} celdas; "
        f"{metrics.get('n_analysis_valid', 0)} pasaron los gates de fidelidad. "
        "Los scores oficiales se interpretan dentro de cada benchmark y no se promedian entre benchmarks.",
        "",
    ]
    if int(metrics.get("n_synthetic") or 0):
        lines.extend([
            f"> Advertencia: {metrics.get('n_synthetic')} celdas son sintéticas. Sirven para probar el producto, no como evidencia.",
            "",
        ])
    if int(metrics.get("n_diagnostic_fixture") or 0):
        lines.extend([
            f"> Advertencia: {metrics.get('n_diagnostic_fixture')} celdas usaron fixtures con loop real pero sin grader oficial. Se excluyen de la evidencia.",
            "",
        ])
    lines.extend(["## Resultados principales", ""])
    for name, title, rows, _unit in specs[:1]:
        lines.extend([
            "El gráfico compara el score que entrega el evaluador oficial dentro de cada benchmark; "
            "una barra faltante significa que no hubo una celda válida, no un score cero.",
            "",
            f"![{title}](figures/{name})",
            "",
        ])
    for benchmark, block in sorted(dict(metrics.get("by_benchmark") or {}).items()):
        lines.extend([f"### {benchmark}", ""])
        blockers = block.get("interpretation_gate", {}).get("blockers") or []
        if blockers:
            lines.append("Este corte queda en diagnóstico: " + "; ".join(str(x) for x in blockers) + ".")
            lines.append("")
        lines.extend([
            "| Estrategia | n válido | Success | Score oficial | Tokens medios | Latencia media | Cache hit |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for strategy, row in sorted(dict(block.get("strategies") or {}).items()):
            lines.append(
                "| `{}` | {} | {} | {} | {} | {} | {} |".format(
                    strategy,
                    row.get("n_analysis_valid", 0),
                    _format(row.get("success_rate"), "percent"),
                    _format(row.get("mean_official_score"), "number"),
                    _format(row.get("mean_total_tokens"), "tokens"),
                    _format(row.get("mean_wall_time_ms"), "milliseconds"),
                    _format(row.get("weighted_cache_hit_rate"), "percent"),
                )
            )
        lines.extend(["", _paired_markdown(block), ""])

    lines.extend([
        "## Costo, cache y latencia",
        "",
        "Tokens, latencia y cache usan únicamente celdas válidas. `cache hit` es ponderado por tokens; "
        "no es el promedio simple de porcentajes por request.",
        "",
        "![Tokens medios](figures/tokens.svg)",
        "",
        "![Latencia](figures/latency.svg)",
        "",
        "![Cache](figures/cache.svg)",
        "",
        "## Alcance y definiciones",
        "",
        f"- Protocolo: `{manifest.message_history_protocol}` / schema `{manifest.protocol_version}`.",
        f"- Baseline preregistrado: `{manifest.baseline_strategy}`.",
        f"- Modelo: `{manifest.model.get('model_id', 'no registrado')}`.",
        f"- Commits upstream: `{json.dumps(dict(manifest.upstream_commits), sort_keys=True)}`.",
        "- El bootstrap pareado remuestrea `task_id`; seeds repetidos permanecen dentro de la tarea.",
        "- McNemar exacto usa solo pares con resultado binario observado.",
        "",
        "## Limitaciones y robustez",
        "",
        "Las celdas con error, timeout, truncamiento o fidelity fallido se conservan y cuentan en cobertura, "
        "pero no se convierten a cero ni entran en el headline. Una cobertura pareada menor a 100% bloquea "
        "la etiqueta de interpretación; los resultados siguen disponibles para diagnóstico.",
        "",
        "## Próximos pasos",
        "",
        "Revisar primero los blockers del gate y las trazas de pares discordantes. Solo después corresponde "
        "ampliar tareas o seeds; agregar volumen no corrige un protocolo inválido.",
        "",
    ])
    return "\n".join(lines)


def _paired_markdown(block: Mapping[str, Any]) -> str:
    comparisons = dict(block.get("comparisons_vs_baseline") or {})
    if not comparisons:
        return "No hay un brazo no-baseline pareable."
    lines = [
        "| Brazo vs baseline | Pares | Cobertura | Δ score [IC95] | Δ tokens [IC95] | McNemar p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for strategy, comparison in sorted(comparisons.items()):
        score = comparison.get("deltas", {}).get("score", {})
        tokens = comparison.get("deltas", {}).get("total_tokens", {})
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} |".format(
                strategy,
                comparison.get("n_valid_pairs", 0),
                _format(comparison.get("paired_coverage"), "percent"),
                _ci(score, "number"),
                _ci(tokens, "tokens"),
                _format(comparison.get("mcnemar", {}).get("p_value"), "number"),
            )
        )
    return "\n".join(lines)


def _render_html(
    manifest: ExperimentManifest,
    metrics: Mapping[str, Any],
    embedded_svgs: Mapping[str, str],
) -> str:
    gate = dict(metrics.get("interpretation_gate") or {})
    gate_label = "Apto para interpretación" if gate.get("passed") else "Solo diagnóstico"
    benchmark_sections = []
    for benchmark, block in sorted(dict(metrics.get("by_benchmark") or {}).items()):
        rows = []
        for strategy, row in sorted(dict(block.get("strategies") or {}).items()):
            rows.append(
                "<tr>"
                f"<td><code>{html.escape(strategy)}</code></td>"
                f"<td>{row.get('n_analysis_valid', 0)}</td>"
                f"<td>{html.escape(_format(row.get('success_rate'), 'percent'))}</td>"
                f"<td>{html.escape(_format(row.get('mean_official_score'), 'number'))}</td>"
                f"<td>{html.escape(_format(row.get('mean_total_tokens'), 'tokens'))}</td>"
                f"<td>{html.escape(_format(row.get('mean_wall_time_ms'), 'milliseconds'))}</td>"
                f"<td>{html.escape(_format(row.get('weighted_cache_hit_rate'), 'percent'))}</td>"
                "</tr>"
            )
        blockers = block.get("interpretation_gate", {}).get("blockers") or []
        blocker_html = (
            '<p class="warning">Solo diagnóstico: ' + html.escape("; ".join(str(x) for x in blockers)) + ".</p>"
            if blockers
            else '<p class="ok">El corte pasó los gates definidos.</p>'
        )
        paired = _paired_html(block)
        benchmark_sections.append(
            f'<section><h3>{html.escape(benchmark)}</h3>{blocker_html}'
            '<table><thead><tr><th>Estrategia</th><th>n válido</th><th>Success</th>'
            '<th>Score oficial</th><th>Tokens medios</th><th>Latencia</th><th>Cache hit</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table>{paired}</section>'
        )
    synthetic_warning = ""
    if int(metrics.get("n_synthetic") or 0):
        synthetic_warning = (
            f'<aside class="warning">{metrics.get("n_synthetic")} celdas son sintéticas: '
            "validan la aplicación, no la hipótesis científica.</aside>"
        )
    if int(metrics.get("n_diagnostic_fixture") or 0):
        synthetic_warning += (
            f'<aside class="warning">{metrics.get("n_diagnostic_fixture")} celdas ejecutaron '
            "fixtures reales de integración sin grader oficial y se excluyen del headline.</aside>"
        )
    css = """
:root{color-scheme:light dark;--bg:#f1efe8;--ink:#1c1d1b;--muted:#66665f;--line:#c9c4b6;--panel:#e7e3d8;--accent:#8c641e;--warn:#8c3d28;--ok:#32633f}
@media(prefers-color-scheme:dark){:root{--bg:#151716;--ink:#e4e0d7;--muted:#aaa69b;--line:#383a37;--panel:#1c1f1d;--accent:#d7a947;--warn:#ef9479;--ok:#85c595}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,sans-serif;line-height:1.55}.wrap{max-width:1160px;margin:auto;padding:48px 28px 96px}h1{font-size:clamp(30px,5vw,58px);letter-spacing:-.035em;margin:.15em 0}h2{font-size:25px;margin-top:54px;border-top:1px solid var(--line);padding-top:22px}h3{font-size:18px;margin-top:30px}p,li{max-width:82ch}.kicker,code,th,td{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}.kicker{color:var(--accent);text-transform:uppercase;letter-spacing:.14em;font-size:12px}.gate{display:inline-block;border:1px solid var(--accent);color:var(--accent);padding:5px 9px;margin:8px 0 18px;font:600 12px ui-monospace,monospace;text-transform:uppercase}.warning{color:var(--warn);border-left:3px solid var(--warn);padding:8px 12px;background:color-mix(in srgb,var(--warn) 8%,transparent)}.ok{color:var(--ok)}table{border-collapse:collapse;width:100%;font-size:13px;margin:14px 0 24px}th,td{text-align:right;border-bottom:1px solid var(--line);padding:9px 8px}th:first-child,td:first-child{text-align:left}.chart{background:#171918;border:1px solid #343633;padding:10px;margin:18px 0 28px;overflow:auto}.chart svg{display:block;min-width:720px;width:100%;height:auto}.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1px;background:var(--line);border:1px solid var(--line)}.meta div{background:var(--panel);padding:14px}.meta b{display:block;font-size:12px;color:var(--muted);text-transform:uppercase}@media(max-width:700px){.wrap{padding:28px 15px}table{display:block;overflow:auto}}
"""
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>{html.escape(manifest.experiment_name)}</title><style>{css}</style></head>
<body><main class="wrap"><div class="kicker">CoT-Compress Pro · reporte técnico</div><h1>{html.escape(manifest.experiment_name)}</h1>
<div class="gate">{html.escape(gate_label)}</div><section><h2>Resumen técnico</h2>
<p>Se completaron <b>{metrics.get('n_records', 0)}</b> celdas y <b>{metrics.get('n_analysis_valid', 0)}</b> pasaron fidelity. Los scores oficiales se interpretan dentro de cada benchmark: no se promedian escalas incompatibles.</p>{synthetic_warning}</section>
<section><h2>Resultados principales</h2><p>Las barras muestran el score del evaluador oficial por benchmark y estrategia. Un valor ausente es dato no válido, no cero.</p><div class="chart">{embedded_svgs.get('official_score.svg','')}</div>{''.join(benchmark_sections)}</section>
<section><h2>Costo, cache y latencia</h2><p>Los agregados usan celdas válidas. Cache hit es la razón ponderada Σcache_n / Σ(cache_n + prompt_n), no un promedio simple de requests.</p><div class="chart">{embedded_svgs.get('tokens.svg','')}</div><div class="chart">{embedded_svgs.get('latency.svg','')}</div><div class="chart">{embedded_svgs.get('cache.svg','')}</div></section>
<section><h2>Alcance y definiciones</h2><div class="meta"><div><b>Protocolo</b>{html.escape(manifest.message_history_protocol)}</div><div><b>Baseline</b>{html.escape(manifest.baseline_strategy)}</div><div><b>Modelo</b>{html.escape(str(manifest.model.get('model_id','no registrado')))}</div><div><b>Manifest SHA-256</b><code>{manifest.digest}</code></div></div><p>El bootstrap pareado remuestrea tareas; los seeds quedan agrupados. McNemar exacto usa solamente resultados binarios observados.</p></section>
<section><h2>Limitaciones y robustez</h2><p>Errores, timeouts, truncamientos y fallos de fidelity permanecen en cobertura y artifacts, pero no se convierten a cero. Cobertura pareada menor a 100% bloquea la etiqueta de interpretación.</p></section>
<section><h2>Próximos pasos</h2><p>Resolver primero los blockers del gate y auditar pares discordantes. Aumentar tareas o seeds no corrige un protocolo inválido.</p></section>
</main></body></html>"""


def _paired_html(block: Mapping[str, Any]) -> str:
    comparisons = dict(block.get("comparisons_vs_baseline") or {})
    if not comparisons:
        return "<p>No hay un brazo no-baseline pareable.</p>"
    rows = []
    for strategy, comparison in sorted(comparisons.items()):
        score = comparison.get("deltas", {}).get("score", {})
        tokens = comparison.get("deltas", {}).get("total_tokens", {})
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(strategy)}</code></td>"
            f"<td>{comparison.get('n_valid_pairs', 0)}</td>"
            f"<td>{html.escape(_format(comparison.get('paired_coverage'), 'percent'))}</td>"
            f"<td>{html.escape(_ci(score, 'number'))}</td>"
            f"<td>{html.escape(_ci(tokens, 'tokens'))}</td>"
            f"<td>{html.escape(_format(comparison.get('mcnemar', {}).get('p_value'), 'number'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Brazo vs baseline</th><th>Pares</th><th>Cobertura</th>"
        "<th>Δ score [IC95]</th><th>Δ tokens [IC95]</th><th>McNemar p</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _bundle_manifest(root: Path, paths: Iterable[Path]) -> dict[str, Any]:
    files = []
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        payload = path.read_bytes()
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {"bundle_schema_version": 1, "files": files}


def _deterministic_zip(path: Path, root: Path, files: Iterable[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for source in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
                relative = source.relative_to(root).as_posix()
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, source.read_bytes())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _format(value: Any, unit: str) -> str:
    number = _number(value)
    if number is None:
        return "NA"
    if unit == "percent":
        return f"{number * 100:.1f}%"
    if unit == "tokens":
        return f"{number:,.0f} tok"
    if unit == "milliseconds":
        return f"{number:,.0f} ms"
    return f"{number:.3f}"


def _ci(row: Mapping[str, Any], unit: str) -> str:
    return "{} [{}, {}]".format(
        _format(row.get("estimate"), unit),
        _format(row.get("ci_low"), unit),
        _format(row.get("ci_high"), unit),
    )


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _truncate(value: str, length: int) -> str:
    return value if len(value) <= length else value[: length - 1] + "…"


def _chart_description(rows: Sequence[tuple[str, Optional[float]]], unit: str) -> str:
    return "; ".join(f"{label}: {_format(value, unit)}" for label, value in rows) or "No valid data"
