"""Interfaz del memory store."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from ..compression.base import CompressionResult


@dataclass
class ConversationState:
    conversation_id: str
    turns: List[CompressionResult] = field(default_factory=list)


class MemoryStore(ABC):
    @abstractmethod
    def get(self, conversation_id: str) -> ConversationState: ...

    @abstractmethod
    def append(self, conversation_id: str, compressed: CompressionResult) -> None: ...

    @abstractmethod
    def evict(self, conversation_id: str, *, max_turns: int | None = None,
              max_tokens: int | None = None) -> None: ...
