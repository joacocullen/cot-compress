"""Plot metrics from an agentic PT run directory."""

from __future__ import annotations

import argparse

from cotmem.agentic.figures import plot_agentic_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Run directory containing metrics.json")
    args = parser.parse_args()
    for path in plot_agentic_metrics(out_dir=args.out):
        print(path)


if __name__ == "__main__":
    main()
