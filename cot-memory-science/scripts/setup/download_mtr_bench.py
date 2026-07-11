#!/usr/bin/env python3
"""Download the official MTR-Bench repo into an ignored local directory."""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory


SOURCE_REPO = "https://github.com/LittleCirc1e/mtr_bench"
SOURCE_COMMIT = "e9c06087b7fede99e9847eb11b1d78847ad500b0"
SOURCE_ZIP = f"{SOURCE_REPO}/archive/{SOURCE_COMMIT}.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/mtr_bench/upstream_local")
    ap.add_argument("--manifest", default="data/mtr_bench/upstream_local_manifest.json")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"MTR-Bench ya existe en {out_dir}. Usá --force para reemplazarlo.")
        return

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "mtr_bench.zip"
        zip_path.write_bytes(urllib.request.urlopen(SOURCE_ZIP, timeout=120).read())
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        extracted = next(Path(tmp).glob("mtr_bench-*"))
        shutil.copytree(extracted, out_dir)

    manifest = {
        "name": "mtr_bench_upstream_local",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_license": None,
        "source_zip": SOURCE_ZIP,
        "retrieved_date": date.today().isoformat(),
        "local_path": str(out_dir),
        "note": "Upstream has no explicit license; keep this local path ignored by git.",
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"MTR-Bench descargado en {out_dir}")
    print(f"Manifest local escrito en {args.manifest}")


if __name__ == "__main__":
    main()
