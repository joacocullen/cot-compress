"""Generate figures for the Qwen Preserve Thinking pilot results."""

from __future__ import annotations

import argparse
import os

from cotmem.analysis.preserve_figures import plot_preserve_thinking_overview


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--out-stem", default=None)
    ap.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf", "svg"],
        help="Output formats supported by matplotlib.",
    )
    ap.add_argument(
        "--benchmark",
        action="append",
        default=None,
        help="Optional key:label:dirname spec. Repeat to override the default benchmark set.",
    )
    args = ap.parse_args()

    out_stem = args.out_stem or os.path.join(args.results_root, "preserve_thinking_overview")
    benchmarks = _parse_benchmarks(args.benchmark)
    paths = plot_preserve_thinking_overview(
        results_root=args.results_root,
        out_stem=out_stem,
        benchmarks=benchmarks,
        formats=args.formats,
    )
    for path in paths:
        print(f"[preserve:figures] wrote {path}")


def _parse_benchmarks(specs):
    if not specs:
        return None
    out = []
    for spec in specs:
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise SystemExit("--benchmark debe tener formato key:label:dirname")
        out.append((parts[0], parts[1], parts[2]))
    return out


if __name__ == "__main__":
    main()
