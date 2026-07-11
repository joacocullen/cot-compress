"""Fetch the official Apple ToolSandbox checkout used by the PT benchmark.

The upstream repository is intentionally not vendored in git. This script keeps
the local checkout reproducible and writes a small manifest with the exact commit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_URL = "https://github.com/apple/ToolSandbox.git"
DEFAULT_PATH = Path("data/tool_sandbox/upstream_local")
MANIFEST_PATH = Path("data/tool_sandbox/upstream_local_manifest.json")
REQUIREMENTS_PATH = Path("requirements-tool_sandbox_official.txt")


def _run(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--path", default=str(DEFAULT_PATH))
    parser.add_argument("--ref", default=None, help="Optional branch, tag, or commit to checkout.")
    parser.add_argument(
        "--install-deps",
        action="store_true",
        help="Install the minimal official ToolSandbox runtime deps into the selected Python.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use with --install-deps.",
    )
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
        "name": "apple/ToolSandbox",
        "url": args.url,
        "local_path": str(path),
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=path),
        "commit_date": _run(["git", "log", "-1", "--format=%ci"], cwd=path),
        "license_file": "LICENSE",
        "license_note": (
            "Apple personal, non-exclusive software license. The upstream checkout "
            "is intentionally ignored and should be recreated with this script."
        ),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.install_deps:
        _run([args.python, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)])
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
