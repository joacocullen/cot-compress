"""Store SQLite por defecto. STUB."""

from __future__ import annotations

from .base import ConversationState, MemoryStore
from ..compression.base import CompressionResult


class SQLiteStore(MemoryStore):
    def __init__(self, path: str = "cotcompress.db"):
        self.path = path
        # TODO: crear tabla (conversation_id, turn_idx, text, strategy, tokens, ts)

    def get(self, conversation_id: str) -> ConversationState:
        raise NotImplementedError

    def append(self, conversation_id: str, compressed: CompressionResult) -> None:
        raise NotImplementedError

    def evict(self, conversation_id, *, max_turns=None, max_tokens=None) -> None:
        raise NotImplementedError
