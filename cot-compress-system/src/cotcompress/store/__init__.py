"""Memory store por conversación: guarda el estado comprimido entre turnos.

Backends intercambiables (SQLite por defecto, Redis para multi-proceso).
Política de evicción configurable (n turnos, presupuesto de tokens).
"""

from .base import MemoryStore, ConversationState
from .sqlite import SQLiteStore

__all__ = ["MemoryStore", "ConversationState", "SQLiteStore"]
