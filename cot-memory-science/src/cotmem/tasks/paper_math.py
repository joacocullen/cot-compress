"""Math/GSM8K shards from *LLMs Get Lost in Multi-Turn Conversation*.

The current `tasks.sharding` module builds an artificial reasoning probe from a
full GSM8K problem. This module instead loads paper-style sharded instructions:
the original problem is revealed as ordered user shards, one turn at a time.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


DEFAULT_MATH_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "lost_in_conversation"
    / "math_gsm8k_shards.jsonl"
)


@dataclass
class ShardedInstructionTask:
    task_id: str
    shards: List[str]
    reference_answer: Optional[str]
    original_question: str = ""
    original_answer: str = ""
    meta: dict = field(default_factory=dict)


def load_paper_math(
    n: Optional[int] = None,
    *,
    path: Optional[str | Path] = None,
) -> List[ShardedInstructionTask]:
    """Load normalized or upstream Lost-in-Conversation Math/GSM8K shards."""
    fp = Path(path) if path else DEFAULT_MATH_PATH
    records = []
    for row in _iter_records(fp):
        normalized = normalize_math_record(row)
        if normalized is not None:
            records.append(_task_from_record(normalized))
    return records[:n] if n else records


def normalize_math_record(row: dict) -> Optional[dict]:
    """Return the stable local schema for one upstream or normalized record."""
    if row.get("task") not in (None, "math"):
        return None
    if "shards" not in row:
        return None

    shards = _normalize_shards(row["shards"])
    if not shards:
        return None

    answer = row.get("answer") or row.get("original_answer") or ""
    reference = row.get("reference_answer") or _final_answer(answer)
    question = row.get("question") or row.get("prompt") or row.get("original_question") or ""
    return {
        "task_id": str(row["task_id"]),
        "task": "math",
        "source": row.get("source", "microsoft/lost_in_conversation"),
        "question": question,
        "answer": answer,
        "reference_answer": reference,
        "shards": [
            {"shard_id": i + 1, "text": text}
            for i, text in enumerate(shards)
        ],
    }


def normalized_math_records(rows: Iterable[dict]) -> List[dict]:
    out = []
    for row in rows:
        normalized = normalize_math_record(row)
        if normalized is not None:
            out.append(normalized)
    return out


def _iter_records(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de shards Math: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return
    if text[0] == "[":
        for row in json.loads(text):
            yield row
    else:
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)


def _normalize_shards(raw_shards) -> List[str]:
    if not isinstance(raw_shards, list):
        return []
    if all(isinstance(s, str) for s in raw_shards):
        return [s.strip() for s in raw_shards if s.strip()]
    out = []
    dict_shards = [s for s in raw_shards if isinstance(s, dict)]
    for shard in sorted(dict_shards, key=lambda s: int(s.get("shard_id", len(out) + 1))):
        text = shard.get("text") or shard.get("shard") or shard.get("content")
        if text and str(text).strip():
            out.append(str(text).strip())
    return out


def _task_from_record(row: dict) -> ShardedInstructionTask:
    shards = [s["text"] for s in row["shards"]]
    return ShardedInstructionTask(
        task_id=row["task_id"],
        shards=shards,
        reference_answer=row.get("reference_answer"),
        original_question=row.get("question", ""),
        original_answer=row.get("answer", ""),
        meta={
            "grade_kind": "gsm8k",
            "task_family": "paper_math",
            "benchmark": "lost_in_conversation",
            "n_shards": len(shards),
        },
    )


def _final_answer(answer: str) -> Optional[str]:
    match = re.search(r"####\s*(.+)", answer or "")
    return match.group(1).strip() if match else None
