"""Normalización segura de tool calls antes de renderizar prompts científicos."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any


def normalize_openai_tool_arguments(
    messages: list[dict[str, Any]],
    *,
    strict: bool,
) -> list[dict[str, Any]]:
    """Convierte ``function.arguments`` JSON-string a mappings sin mutar la entrada.

    OpenAI serializa esos argumentos como un string JSON, mientras los templates
    fijados esperan un objeto para iterar sus parámetros. La versión validada de
    llama.cpp acepta ambas representaciones en historiales; normalizar de forma
    explícita evita depender de su conversión implícita. En una corrida científica,
    cualquier valor inválido debe detener la llamada: dejarlo pasar podría borrar
    argumentos del transcript sin que el fidelity gate lo detecte.
    """

    normalized = copy.deepcopy(messages)
    for message_index, message in enumerate(normalized):
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call_index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                if strict:
                    raise RuntimeError(
                        _invalid_tool_call_message(message_index, call_index, "no es un objeto")
                    )
                continue
            function = call.get("function")
            target = function if isinstance(function, dict) else call
            if "arguments" not in target:
                continue
            arguments = target.get("arguments")
            if isinstance(arguments, str):
                try:
                    decoded = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    if strict:
                        raise RuntimeError(
                            _invalid_tool_call_message(
                                message_index,
                                call_index,
                                f"contiene JSON inválido ({exc.msg})",
                            )
                        ) from exc
                    continue
                if not isinstance(decoded, Mapping):
                    if strict:
                        raise RuntimeError(
                            _invalid_tool_call_message(
                                message_index,
                                call_index,
                                "debe decodificar a un objeto JSON",
                            )
                        )
                    continue
                arguments = decoded
            if not isinstance(arguments, Mapping):
                if strict:
                    raise RuntimeError(
                        _invalid_tool_call_message(
                            message_index,
                            call_index,
                            "debe decodificar a un objeto JSON",
                        )
                    )
                continue
            target["arguments"] = dict(arguments)
    return normalized


def _invalid_tool_call_message(message_index: int, call_index: int, detail: str) -> str:
    return (
        "fidelity tool arguments: "
        f"messages[{message_index}].tool_calls[{call_index}] {detail}"
    )
