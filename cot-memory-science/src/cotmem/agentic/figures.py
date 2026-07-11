"""Plots for the common agentic PT harness."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


VISIBLE_HISTORY = "visible_history"
PRESERVE_THINKING = "preserve_thinking"
CONDITIONS = (VISIBLE_HISTORY, PRESERVE_THINKING)
COLORS = {
    VISIBLE_HISTORY: "#4C78A8",
    PRESERVE_THINKING: "#D6A33A",
    "delta": "#2F7D65",
    "grid": "#D8DEE9",
    "text": "#1F2933",
    "muted": "#667085",
}


def plot_agentic_metrics(
    *,
    out_dir: str,
    formats: Iterable[str] = ("png", "pdf"),
    mpl_config_dir: str | None = None,
) -> list[str]:
    metrics_path = Path(out_dir) / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    metrics = json.loads(metrics_path.read_text())
    benches = list((metrics.get("by_benchmark") or {}).items())
    if not benches:
        raise ValueError("metrics.json no tiene by_benchmark.")

    plt = _mpl(mpl_config_dir)
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6))
    fig.patch.set_facecolor("white")

    _bar_by_condition(axes[0, 0], benches, "mean_score", "Score", "Official/common score")
    _bar_by_condition(axes[0, 1], benches, "mean_total_tokens", "Tokens", "Total tokens")
    _stacked_tokens(axes[0, 2], benches)
    _bar_by_condition(axes[1, 0], benches, "mean_score_per_1k_tokens", "Score / 1k tok", "Efficiency")
    _bar_by_condition(axes[1, 1], benches, "mean_turn_count", "Turns", "Steps / turns")
    _delta_plot(axes[1, 2], benches)

    labels = [_label(name) for name, _rows in benches]
    for ax in axes.flat:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        _style_axis(ax)

    handles, labels_legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_legend,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.94),
    )
    fig.suptitle(
        "Qwen3.6 Agentic Preserve Thinking pilot",
        fontsize=17,
        fontweight="bold",
        color=COLORS["text"],
        y=0.985,
    )
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.91), w_pad=2.0, h_pad=2.0)

    paths = []
    stem = Path(out_dir) / "agentic_pt_overview"
    for fmt in formats:
        path = f"{stem}.{fmt.lstrip('.')}"
        fig.savefig(path, dpi=180 if fmt == "png" else None, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _mpl(mpl_config_dir: str | None):
    mpl_config_dir = mpl_config_dir or os.path.join(
        tempfile.gettempdir(), "cotmem-agentic-figures-mpl-cache"
    )
    os.makedirs(mpl_config_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_config_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _bar_by_condition(ax, benches, field: str, ylabel: str, title: str):
    import numpy as np

    x = np.arange(len(benches))
    width = 0.34
    for offset, condition in [(-width / 2, VISIBLE_HISTORY), (width / 2, PRESERVE_THINKING)]:
        vals = [_metric(rows, condition, field) for _name, rows in benches]
        bars = ax.bar(
            x + offset,
            vals,
            width,
            color=COLORS[condition],
            edgecolor="white",
            label=_condition_label(condition),
        )
        _annotate(ax, bars)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)


def _stacked_tokens(ax, benches):
    import numpy as np

    x = np.arange(len(benches))
    width = 0.34
    for offset, condition in [(-width / 2, VISIBLE_HISTORY), (width / 2, PRESERVE_THINKING)]:
        prompt = [_metric(rows, condition, "mean_prompt_tokens") for _name, rows in benches]
        completion = [_metric(rows, condition, "mean_completion_tokens") for _name, rows in benches]
        ax.bar(x + offset, prompt, width, color=COLORS[condition], alpha=0.85)
        ax.bar(x + offset, completion, width, bottom=prompt, color=COLORS[condition], alpha=0.45)
    ax.set_title("Prompt + completion", loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("Tokens")


def _delta_plot(ax, benches):
    import numpy as np

    x = np.arange(len(benches))
    vals = [
        float((rows.get("paired_delta_preserve_vs_visible") or {}).get("mean_score_delta") or 0.0)
        for _name, rows in benches
    ]
    bars = ax.bar(x, vals, color=COLORS["delta"], edgecolor="white")
    ax.axhline(0, color=COLORS["text"], linewidth=0.9)
    _annotate(ax, bars)
    ax.set_title("PT - visible score", loc="left", fontsize=11, fontweight="bold")
    ax.set_ylabel("Delta")


def _style_axis(ax):
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=COLORS["text"])
    ax.yaxis.label.set_color(COLORS["muted"])


def _metric(rows, condition: str, field: str) -> float:
    row = rows.get(condition) or {}
    value = row.get(field)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _annotate(ax, bars):
    for bar in bars:
        value = bar.get_height()
        if abs(value) < 1e-9:
            continue
        label = f"{value:.2f}" if abs(value) < 10 else f"{value:.0f}"
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 3 if value >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8,
            color=COLORS["muted"],
        )


def _condition_label(condition: str) -> str:
    return "Preserve Thinking" if condition == PRESERVE_THINKING else "Visible history"


def _label(name: str) -> str:
    return {
        "tool_sandbox_official": "ToolSandbox",
        "tau2_bench": "tau2",
        "terminal_bench": "Terminal-Bench",
    }.get(name, name)
