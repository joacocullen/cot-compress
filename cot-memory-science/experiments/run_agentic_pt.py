"""Run the common agentic Preserve Thinking harness."""

from __future__ import annotations

import argparse

from cotmem.agentic.runner import run_agentic_sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/agentic_qwen36_all.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--benchmarks",
        default=None,
        help="coma-separado: tool_sandbox_official,tau2_bench,terminal_bench",
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_agentic_sweep(
        args.config,
        out_dir=args.out,
        dry_run=args.dry_run,
        limit=args.limit,
        benchmarks=args.benchmarks,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
