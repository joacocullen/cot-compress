"""Plot paired ToolSandbox official Preserve Thinking runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path


VISIBLE_HISTORY = "visible_history"
PRESERVE_THINKING = "preserve_thinking"
CONDITIONS = (VISIBLE_HISTORY, PRESERVE_THINKING)
LABELS = {
    VISIBLE_HISTORY: "Visible history",
    PRESERVE_THINKING: "Preserve Thinking",
}
COLORS = {
    VISIBLE_HISTORY: "#5477C4",
    PRESERVE_THINKING: "#D6B72F",
    "grid": "#D8DEE9",
    "text": "#1F2933",
    "muted": "#667085",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    rows = _load_rows(results_dir / "results.jsonl")
    if not rows:
        raise SystemExit(f"No runs found in {results_dir / 'results.jsonl'}")
    out = Path(args.out) if args.out else results_dir / "tool_sandbox_official_prelim.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    _plot(rows, out)
    print(f"[tool-sandbox:figures] wrote {out}")


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            official = item.get("official_metrics") or {}
            logs = item.get("logs") or []
            tokens = sum(
                int(log.get("prompt_tokens", 0)) + int(log.get("completion_tokens", 0))
                for log in logs
            )
            prompt_tokens = sum(int(log.get("prompt_tokens", 0)) for log in logs)
            completion_tokens = sum(int(log.get("completion_tokens", 0)) for log in logs)
            reasoning_tokens = sum(int(log.get("prompt_reasoning_tokens", 0)) for log in logs)
            expected_reasoning_turns = [
                log for log in logs if int(log.get("prompt_reasoning_expected_messages", 0) or 0) > 0
            ]
            effective_turns = [
                log for log in expected_reasoning_turns
                if bool(log.get("prompt_contains_preserved_reasoning", False))
            ]
            rows.append({
                "condition": item["condition"],
                "task_id": item["task_id"],
                "scenario": item["task_id"].split("/")[-1],
                "similarity": float(official.get("similarity", math.nan)),
                "milestone_similarity": float(official.get("milestone_similarity", math.nan)),
                "tokens": tokens,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_reasoning_tokens": reasoning_tokens,
                "pt_effective_rate": (
                    len(effective_turns) / len(expected_reasoning_turns)
                    if expected_reasoning_turns else math.nan
                ),
                "turns": int(official.get("turn_count", len(logs))),
                "exit_reason": item.get("exit_reason"),
            })
    return rows


def _plot(rows: list[dict], out: Path) -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        os.path.join(tempfile.gettempdir(), "cotmem-preserve-figures-mpl-cache"),
    )
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "cotmem-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    scenarios = sorted({row["scenario"] for row in rows}, key=_scenario_sort_key)
    x = np.arange(len(scenarios))
    width = 0.36
    by_key = {(row["scenario"], row["condition"]): row for row in rows}

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.0))
    axes = axes.ravel()
    fig.patch.set_facecolor("white")
    labels = [_short_label(s) for s in scenarios]

    _style_axis(axes[0])
    _grouped_bars(
        axes[0],
        x,
        width,
        scenarios,
        by_key,
        field="similarity",
        formatter=lambda v: f"{v:.2f}",
    )
    axes[0].set_title("Official milestone score", loc="left", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Similarity")
    axes[0].set_ylim(0, 1.05)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}"))

    _style_axis(axes[1])
    _stacked_token_bars(axes[1], x, width, scenarios, by_key)
    axes[1].set_title("Token cost", loc="left", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Tokens")
    max_tokens = max((row["tokens"] for row in rows), default=1)
    axes[1].set_ylim(0, max_tokens * 1.22)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _tokens_label(y)))

    _style_axis(axes[2])
    _grouped_bars(
        axes[2],
        x,
        width,
        scenarios,
        by_key,
        field="prompt_reasoning_tokens",
        formatter=_tokens_label,
    )
    axes[2].set_title("Preserved reasoning in prompt", loc="left", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Reasoning tokens")
    max_reasoning = max((row["prompt_reasoning_tokens"] for row in rows), default=1)
    axes[2].set_ylim(0, max(1, max_reasoning) * 1.25)
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda y, _: _tokens_label(y)))

    _plot_summary(axes[3], rows)

    for ax in axes[:3]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.tick_params(axis="x", length=0)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("ToolSandbox official Preserve Thinking mini-run", fontsize=17, fontweight="bold", color=COLORS["text"], y=1.02)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.94), w_pad=2.2, h_pad=2.4)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _grouped_bars(ax, x, width, scenarios, by_key, *, field: str, formatter) -> None:
    offsets = {
        VISIBLE_HISTORY: -width / 2,
        PRESERVE_THINKING: width / 2,
    }
    for condition in CONDITIONS:
        values = [
            float(by_key.get((scenario, condition), {}).get(field, math.nan))
            for scenario in scenarios
        ]
        bars = ax.bar(
            x + offsets[condition],
            values,
            width,
            label=LABELS[condition],
            color=COLORS[condition],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, value in zip(bars, values):
            if not math.isfinite(value):
                continue
            ax.annotate(
                formatter(value),
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=COLORS["text"],
            )


def _stacked_token_bars(ax, x, width, scenarios, by_key) -> None:
    offsets = {
        VISIBLE_HISTORY: -width / 2,
        PRESERVE_THINKING: width / 2,
    }
    for condition in CONDITIONS:
        prompt_values = [
            float(by_key.get((scenario, condition), {}).get("prompt_tokens", math.nan))
            for scenario in scenarios
        ]
        completion_values = [
            float(by_key.get((scenario, condition), {}).get("completion_tokens", math.nan))
            for scenario in scenarios
        ]
        bars = ax.bar(
            x + offsets[condition],
            prompt_values,
            width,
            label=f"{LABELS[condition]} prompt",
            color=COLORS[condition],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.bar(
            x + offsets[condition],
            completion_values,
            width,
            bottom=prompt_values,
            label=f"{LABELS[condition]} completion",
            color=COLORS[condition],
            alpha=0.42,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, prompt_value, completion_value in zip(bars, prompt_values, completion_values):
            total = prompt_value + completion_value
            if not math.isfinite(total):
                continue
            ax.annotate(
                _tokens_label(total),
                xy=(bar.get_x() + bar.get_width() / 2, total),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=COLORS["text"],
            )


def _plot_summary(ax, rows: list[dict]) -> None:
    ax.axis("off")
    grouped = {condition: [row for row in rows if row["condition"] == condition] for condition in CONDITIONS}
    sim_visible = _mean(row["similarity"] for row in grouped[VISIBLE_HISTORY])
    sim_pt = _mean(row["similarity"] for row in grouped[PRESERVE_THINKING])
    tok_visible = _mean(row["tokens"] for row in grouped[VISIBLE_HISTORY])
    tok_pt = _mean(row["tokens"] for row in grouped[PRESERVE_THINKING])
    prompt_visible = _mean(row["prompt_tokens"] for row in grouped[VISIBLE_HISTORY])
    prompt_pt = _mean(row["prompt_tokens"] for row in grouped[PRESERVE_THINKING])
    reasoning_visible = _mean(row["prompt_reasoning_tokens"] for row in grouped[VISIBLE_HISTORY])
    reasoning_pt = _mean(row["prompt_reasoning_tokens"] for row in grouped[PRESERVE_THINKING])
    pt_effective = _mean(row["pt_effective_rate"] for row in grouped[PRESERVE_THINKING])
    turns_visible = _mean(row["turns"] for row in grouped[VISIBLE_HISTORY])
    turns_pt = _mean(row["turns"] for row in grouped[PRESERVE_THINKING])
    exit_counts = {}
    for row in rows:
        exit_counts[row["exit_reason"]] = exit_counts.get(row["exit_reason"], 0) + 1

    lines = [
        f"Runs: {len(rows)} ({len(grouped[VISIBLE_HISTORY])} paired scenarios)",
        f"Official score: {sim_visible:.3f} -> {sim_pt:.3f}",
        f"Score delta: {sim_pt - sim_visible:+.3f}",
        f"Tokens: {_tokens_label(tok_visible)} -> {_tokens_label(tok_pt)}",
        f"Token delta: {_tokens_label(tok_pt - tok_visible, signed=True)}",
        f"Prompt tokens: {_tokens_label(prompt_visible)} -> {_tokens_label(prompt_pt)}",
        f"Preserved reasoning: {_tokens_label(reasoning_visible)} -> {_tokens_label(reasoning_pt)}",
        f"PT effective rate: {pt_effective:.2f}" if math.isfinite(pt_effective) else "PT effective rate: n/a",
        f"Turns: {turns_visible:.1f} -> {turns_pt:.1f}",
        "",
        "Exit reasons:",
    ]
    lines.extend(f"  {key}: {value}" for key, value in sorted(exit_counts.items()))
    ax.text(0.0, 0.98, "Readout", transform=ax.transAxes, ha="left", va="top", fontsize=12, fontweight="bold", color=COLORS["text"])
    ax.text(0.0, 0.84, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=9.5, linespacing=1.55, color=COLORS["muted"])


def _style_axis(ax) -> None:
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


def _mean(values) -> float:
    vals = [float(v) for v in values if v == v]
    return sum(vals) / len(vals) if vals else float("nan")


def _tokens_label(value: float, *, signed: bool = False) -> str:
    if not math.isfinite(value):
        return "n/a"
    sign = ""
    if signed:
        sign = "+" if value >= 0 else "-"
        value = abs(value)
    if value >= 1000:
        return f"{sign}{value / 1000:.1f}k"
    return f"{sign}{value:.0f}"


def _short_label(scenario: str) -> str:
    return (
        scenario
        .replace("send_message_with_contact_content_cellular_off", "cellular_off")
        .replace("_distraction_tools", " distractors")
        .replace("_", " ")
    )


def _scenario_sort_key(scenario: str) -> tuple[int, str]:
    if "_10_distraction_tools" in scenario:
        return (10, scenario)
    if "_3_distraction_tools" in scenario:
        return (3, scenario)
    return (0, scenario)


if __name__ == "__main__":
    main()
