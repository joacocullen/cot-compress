"""Identificación de conversación + ensamblado del contexto reinyectado.

Resuelve el problema central del proxy stateless (ver ARCHITECTURE.md):
- `identify_conversation`: deriva un id estable (header custom, o hash del
  prefijo del historial, o previous_response_id de la Responses API).
- `rewrite_history`: reemplaza en `messages` los CoT verbosos de turnos previos
  por su versión comprimida c(·), dejando intactas las respuestas a_N.
"""

from .assembler import assemble_chat_messages, identify_conversation, rewrite_history

__all__ = ["assemble_chat_messages", "identify_conversation", "rewrite_history"]
