"""Fetch the tau2-bench checkout used by the agentic PT harness."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


DEFAULT_URL = "https://github.com/sierra-research/tau2-bench.git"
DEFAULT_PATH = Path("data/tau2_bench/upstream_local")
MANIFEST_PATH = Path("data/tau2_bench/upstream_local_manifest.json")


def _run(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--path", default=str(DEFAULT_PATH))
    parser.add_argument("--ref", default=None)
    args = parser.parse_args()

    path = Path(args.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (path / ".git").exists():
        if path.exists() and any(path.iterdir()):
            raise SystemExit(f"{path} exists and is not an empty git checkout.")
        _run(["git", "clone", "--depth", "1", args.url, str(path)])
    else:
        _run(["git", "fetch", "--depth", "1", "origin"], cwd=path)
    if args.ref:
        _run(["git", "checkout", args.ref], cwd=path)

    manifest = {
        "name": "sierra-research/tau2-bench",
        "url": args.url,
        "local_path": str(path),
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=path),
        "commit_date": _run(["git", "log", "-1", "--format=%ci"], cwd=path),
        "license_file": "LICENSE",
        "license_note": "Upstream checkout is ignored and recreated with this script.",
        "python_note": "tau2-bench currently declares Python >=3.12,<3.14.",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
