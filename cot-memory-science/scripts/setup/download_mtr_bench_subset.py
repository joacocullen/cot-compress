#!/usr/bin/env python3
"""Download a small local MTR-Bench subset for experiments.

The upstream repository does not declare a license as of the manifest date, so
the downloaded files are meant for local use and are not tracked by default.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import date
from pathlib import Path


SOURCE_COMMIT = "e9c06087b7fede99e9847eb11b1d78847ad500b0"
FILES = {
    "information_query/BitQuery/test.jsonl": (
        "https://raw.githubusercontent.com/LittleCirc1e/mtr_bench/main/"
        "problem/information_query/BitQuery/test.jsonl"
    ),
    "dynamic_adaptation/FindHidden/test.jsonl": (
        "https://raw.githubusercontent.com/LittleCirc1e/mtr_bench/main/"
        "problem/dynamic_adaptation/FindHidden/test.jsonl"
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/mtr_bench/upstream_local")
    ap.add_argument("--manifest", default="data/mtr_bench/upstream_local_manifest.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for rel, url in FILES.items():
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        written.append(str(dest))

    manifest = {
        "name": "mtr_bench_local_subset",
        "source_repo": "https://github.com/LittleCirc1e/mtr_bench",
        "source_commit": SOURCE_COMMIT,
        "source_license": None,
        "retrieved_date": date.today().isoformat(),
        "note": "Upstream has no explicit license; keep downloaded files local unless permissions change.",
        "files": written,
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(written)} local files under {out_dir}")


if __name__ == "__main__":
    main()
