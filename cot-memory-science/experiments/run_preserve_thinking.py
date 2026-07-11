"""Run the Qwen Preserve Thinking pilot.

This entrypoint does not use the compression-strategy sweep. It compares native
visible chat history against Qwen's ``preserve_thinking`` chat-template mode.
"""

from __future__ import annotations

import argparse

from cotmem.preserve_thinking import run_preserve_sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preserve_thinking_paper_math_mlx_local.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--benchmarks",
        default=None,
        help="coma-separado: paper_math,mtr_bench,tool_sandbox,tool_sandbox_official",
    )
    args = ap.parse_args()
    run_preserve_sweep(
        args.config,
        out_dir=args.out,
        dry_run=args.dry_run,
        limit=args.limit,
        benchmarks=args.benchmarks,
    )


if __name__ == "__main__":
    main()
