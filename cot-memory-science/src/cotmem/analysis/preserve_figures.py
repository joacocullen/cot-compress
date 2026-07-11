"""Figures for the Qwen Preserve Thinking pilot.

These plots consume the lightweight ``metrics.json`` files written by
``cotmem.preserve_thinking``. They do not load model weights or touch the
compression-strategy sweep.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Sequence


VISIBLE_HISTORY = "visible_history"
PRESERVE_THINKING = "preserve_thinking"
CONDITIONS = (VISIBLE_HISTORY, PRESERVE_THINKING)

DEFAULT_BENCHMARKS = (
    ("paper_math", "Paper Math", "preserve_thinking_paper_math_qwen36_27b"),
    ("mtr_bench", "MTR-Bench", "preserve_thinking_mtr_qwen36_27b"),
    (
        "tool_sandbox_official",
        "ToolSandbox Official",
        "preserve_thinking_tool_sandbox_official_qwen36_27b",
    ),
)

CONDITION_LABELS = {
    VISIBLE_HISTORY: "Visible history",
    PRESERVE_THINKING: "Preserve Thinking",
}

COLORS = {
    VISIBLE_HISTORY: "#5477C4",
    PRESERVE_THINKING: "#D6B72F",
    "delta": "#2F7D65",
    "ci": "#4A5568",
    "grid": "#D8DEE9",
    "text": "#1F2933",
    "muted": "#667085",
    "warn": "#B85C38",
}


@dataclass(frozen=True)
class BenchmarkMetrics:
    key: str
    label: str
    path: str
    metrics: Mapping[str, object]


def _mpl(mpl_config_dir: str | None = None):
    if mpl_config_dir:
        os.makedirs(mpl_config_dir, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", mpl_config_dir)
        cache_home = os.path.join(os.path.dirname(mpl_config_dir), ".cache")
        os.makedirs(cache_home, exist_ok=True)
        os.environ.setdefault("XDG_CACHE_HOME", cache_home)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    return plt, FuncFormatter


def load_preserve_metrics(
    *,
    results_root: str = "results",
    benchmarks: Sequence[tuple[str, str, str]] | None = DEFAULT_BENCHMARKS,
) -> List[BenchmarkMetrics]:
    benchmarks = benchmarks or DEFAULT_BENCHMARKS
    loaded = []
    missing = []
    for key, label, dirname in benchmarks:
        path = os.path.join(results_root, dirname, "metrics.json")
        if not os.path.exists(path):
            missing.append(path)
            continue
        with open(path) as f:
            metrics = json.load(f)
        loaded.append(BenchmarkMetrics(key=key, label=label, path=path, metrics=metrics))

    if missing:
        raise FileNotFoundError(
            "Missing Preserve Thinking metrics files: " + ", ".join(missing)
        )
    if not loaded:
        raise FileNotFoundError(f"No Preserve Thinking metrics found under {results_root!r}.")
    return loaded


def plot_preserve_thinking_overview(
    *,
    results_root: str = "results",
    out_stem: str | None = None,
    benchmarks: Sequence[tuple[str, str, str]] | None = DEFAULT_BENCHMARKS,
    formats: Iterable[str] = ("png", "pdf", "svg"),
    mpl_config_dir: str | None = None,
) -> List[str]:
    """Create a compact multi-panel summary of the Preserve Thinking pilot."""

    out_stem = out_stem or os.path.join(results_root, "preserve_thinking_overview")
    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    mpl_config_dir = mpl_config_dir or os.path.join(
        tempfile.gettempdir(), "cotmem-preserve-figures-mpl-cache"
    )
    benches = load_preserve_metrics(results_root=results_root, benchmarks=benchmarks)
    plt, FuncFormatter = _mpl(mpl_config_dir)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    fig.patch.set_facecolor("white")
    xlabels = [_bench_label(b) for b in benches]

    _style_axis(axes[0, 0])
    _bar_by_condition(
        axes[0, 0],
        benches,
        field="performance",
        ylabel="Final success rate",
        title="Performance",
        value_formatter=_pct_label,
    )
    axes[0, 0].set_ylim(0.0, _bounded_ylim(_values(benches, "performance"), lower=0.45, upper=1.0))
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _pct_label(y)))

    _style_axis(axes[0, 1])
    _plot_paired_delta(axes[0, 1], benches)
    axes[0, 1].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _signed_pp_label(y)))

    _style_axis(axes[0, 2])
    _bar_by_condition(
        axes[0, 2],
        benches,
        field="mean_tokens_per_conversation",
        ylabel="Mean tokens / conversation",
        title="Token cost",
        value_formatter=_tokens_label,
    )
    axes[0, 2].set_ylim(0, _bounded_ylim(_values(benches, "mean_tokens_per_conversation"), lower=1200))
    axes[0, 2].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _tokens_label(y)))

    _style_axis(axes[1, 0])
    _bar_by_condition(
        axes[1, 0],
        benches,
        field="mean_turns_to_stop",
        ylabel="Mean turns",
        title="Turns to stop",
        value_formatter=lambda v: f"{v:.1f}",
    )
    axes[1, 0].set_ylim(0, _bounded_ylim(_values(benches, "mean_turns_to_stop"), lower=1.0))

    _style_axis(axes[1, 1])
    _bar_by_condition(
        axes[1, 1],
        benches,
        field="invalid_action_rate",
        ylabel="Invalid action rate",
        title="Action validity",
        value_formatter=_pct_label,
    )
    axes[1, 1].set_ylim(0.0, _bounded_ylim(_values(benches, "invalid_action_rate"), lower=0.20, upper=1.0))
    axes[1, 1].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _pct_label(y)))

    _plot_takeaways(axes[1, 2], benches)

    for ax in axes.flat[:5]:
        ax.set_xticks(range(len(benches)))
        ax.set_xticklabels(xlabels)
        ax.tick_params(axis="x", length=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.935),
    )
    fig.suptitle(
        "Qwen3.6 Preserve Thinking pilot",
        fontsize=18,
        fontweight="bold",
        color=COLORS["text"],
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        "Native visible history vs. native history with previous assistant reasoning preserved",
        ha="center",
        va="center",
        color=COLORS["muted"],
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.91), w_pad=2.2, h_pad=2.2)

    paths = []
    for fmt in formats:
        fmt = fmt.lstrip(".").lower()
        path = f"{out_stem}.{fmt}"
        fig.savefig(path, dpi=180 if fmt == "png" else None, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _bench_label(bench: BenchmarkMetrics) -> str:
    paired = bench.metrics.get("paired_delta_preserve_vs_visible", {})
    n_pairs = paired.get("n_pairs")
    if n_pairs is None:
        return bench.label
    return f"{bench.label}\nn={n_pairs} pairs"


def _style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    ax.title.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["muted"])


def _bar_by_condition(ax, benches: Sequence[BenchmarkMetrics], *, field: str, ylabel: str, title: str, value_formatter):
    import numpy as np

    x = np.arange(len(benches))
    width = 0.34
    offsets = {
        VISIBLE_HISTORY: -width / 2,
        PRESERVE_THINKING: width / 2,
    }
    for condition in CONDITIONS:
        values = [_metric(bench, condition, field) for bench in benches]
        bars = ax.bar(
            x + offsets[condition],
            values,
            width,
            label=CONDITION_LABELS[condition],
            color=COLORS[condition],
            edgecolor="white",
            linewidth=0.8,
        )
        _annotate_bars(ax, bars, value_formatter)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel)


def _plot_paired_delta(ax, benches: Sequence[BenchmarkMetrics]):
    import numpy as np

    x = np.arange(len(benches))
    deltas = []
    low = []
    high = []
    for bench in benches:
        row = bench.metrics.get("paired_delta_preserve_vs_visible", {})
        delta = float(row.get("delta", math.nan))
        ci = row.get("ci95", [math.nan, math.nan])
        deltas.append(delta)
        low.append(delta - float(ci[0]))
        high.append(float(ci[1]) - delta)
    ax.axhline(0.0, color=COLORS["ci"], linewidth=1.1, alpha=0.8)
    ax.errorbar(
        x,
        deltas,
        yerr=[low, high],
        fmt="o",
        color=COLORS["delta"],
        ecolor=COLORS["ci"],
        elinewidth=1.7,
        capsize=5,
        markersize=7,
        zorder=3,
    )
    for xpos, delta in zip(x, deltas):
        ax.annotate(
            _signed_pp_label(delta),
            (xpos, delta),
            textcoords="offset points",
            xytext=(0, 10 if delta >= 0 else -18),
            ha="center",
            fontsize=9,
            color=COLORS["text"],
        )
    endpoints = [0.0]
    for bench in benches:
        ci = bench.metrics.get("paired_delta_preserve_vs_visible", {}).get("ci95", [])
        endpoints += [float(v) for v in ci if isinstance(v, (int, float))]
    lo = min(endpoints) - 0.06
    hi = max(endpoints) + 0.06
    if lo == hi:
        lo, hi = -0.1, 0.1
    ax.set_ylim(lo, hi)
    ax.set_title("Paired effect", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel("Preserve - visible")


def _plot_takeaways(ax, benches: Sequence[BenchmarkMetrics]):
    ax.axis("off")
    lines = []
    for bench in benches:
        visible = _metric(bench, VISIBLE_HISTORY, "performance")
        preserve = _metric(bench, PRESERVE_THINKING, "performance")
        tokens_visible = _metric(bench, VISIBLE_HISTORY, "mean_tokens_per_conversation")
        tokens_preserve = _metric(bench, PRESERVE_THINKING, "mean_tokens_per_conversation")
        invalid_visible = _metric(bench, VISIBLE_HISTORY, "invalid_action_rate")
        invalid_preserve = _metric(bench, PRESERVE_THINKING, "invalid_action_rate")
        delta = preserve - visible
        token_delta = tokens_preserve - tokens_visible
        lines.extend([
            bench.label,
            f"  Performance: {_signed_pp_label(delta)}",
            f"  Tokens: {_signed_tokens_label(token_delta)}",
            f"  Invalid actions: {invalid_visible:.0%} -> {invalid_preserve:.0%}",
            "",
        ])

    ax.text(
        0.0,
        0.98,
        "Readout",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=COLORS["text"],
    )
    ax.text(
        0.0,
        0.82,
        "\n".join(lines).rstrip(),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        linespacing=1.45,
        color=COLORS["muted"],
    )
    ax.text(
        0.0,
        0.04,
        "CI shown only for the paired performance delta.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=COLORS["muted"],
    )


def _metric(bench: BenchmarkMetrics, condition: str, field: str) -> float:
    row = bench.metrics.get(condition, {})
    value = row.get(field, math.nan)
    return float(value) if value is not None else math.nan


def _values(benches: Sequence[BenchmarkMetrics], field: str) -> List[float]:
    values = []
    for bench in benches:
        for condition in CONDITIONS:
            value = _metric(bench, condition, field)
            if value == value:
                values.append(value)
    return values


def _bounded_ylim(values: Sequence[float], *, lower: float, upper: float | None = None) -> float:
    finite = [v for v in values if v == v]
    if not finite:
        return lower
    max_value = max(finite)
    if max_value <= 0:
        target = lower
    else:
        target = max(lower, max_value * 1.22)
    if upper is not None:
        target = min(upper, target)
    return target


def _annotate_bars(ax, bars, formatter):
    for bar in bars:
        height = bar.get_height()
        if not math.isfinite(height):
            continue
        ax.annotate(
            formatter(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=COLORS["text"],
        )


def _pct_label(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.0f}%"


def _signed_pp_label(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.0f} pp"


def _tokens_label(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def _signed_tokens_label(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    sign = "+" if value >= 0 else "-"
    return f"{sign}{_tokens_label(abs(value))}"
