#!/usr/bin/env python3
"""Download and normalize Lost-in-Conversation Math/GSM8K shards.

The normalized JSONL is small enough to version, unlike the full 600-task source.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import date
from pathlib import Path

from cotmem.tasks.paper_math import normalized_math_records


SOURCE_URL = (
    "https://raw.githubusercontent.com/microsoft/lost_in_conversation/"
    "main/data/sharded_instructions_600.json"
)
SOURCE_COMMIT = "c865793fe34a929d316119b0451d01bd9183bcfd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lost_in_conversation/math_gsm8k_shards.jsonl")
    ap.add_argument("--manifest", default="data/lost_in_conversation/manifest.json")
    args = ap.parse_args()

    rows = json.loads(urllib.request.urlopen(SOURCE_URL, timeout=60).read())
    normalized = normalized_math_records(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in normalized:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "name": "lost_in_conversation_math_gsm8k_shards",
        "source_url": SOURCE_URL,
        "source_repo": "https://github.com/microsoft/lost_in_conversation",
        "source_commit": SOURCE_COMMIT,
        "source_license": "MIT",
        "retrieved_date": date.today().isoformat(),
        "filter": {"task": "math"},
        "records": len(normalized),
        "output": str(out),
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(normalized)} records to {out}")


if __name__ == "__main__":
    main()
