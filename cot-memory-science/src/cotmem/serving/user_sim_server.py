"""Servidor HTTP OpenAI-compatible in-process para el user-simulator de tau2.

tau2-bench (dominio airline) exige un LLM real para el user-simulator via
litellm; no soporta un modo "solo" sin usuario simulado. En una corrida 100%
local, no hay RAM para cargar el modelo MLX dos veces (agente + user-sim) ni
disco para bajar un segundo modelo. La solucion es servir el MISMO modelo MLX
ya cargado (el mismo ``MLXModelClient`` que usa el agente) a traves de un
servidor HTTP minimo, en un thread daemon, dentro del propio proceso de la
corrida. litellm (via ``openai/<model>`` + ``api_base``) le pega a este
servidor como si fuera un backend OpenAI cualquiera.

Concurrencia: MLX no es thread-safe. Todo el trabajo de generacion (agente Y
user-sim) se serializa con un ``threading.Lock`` compartido. Por default este
modulo reusa el lock del propio ``mlx_client`` (``client._generation_lock``,
el mismo que envuelve el punto unico de ``generate()`` en
``serving/mlx_client.py``), asi que ambos caminos -- el ``model_call``
principal del agente y este shim -- serializan contra el MISMO candado sin
wiring adicional. Se puede pasar un lock explicito via el parametro ``lock``
de ``start_user_sim_server`` si el llamador prefiere controlarlo. Como tau2 es
half-duplex (agente y usuario nunca generan al mismo tiempo en la practica),
esto no genera contencion real, solo evita una carrera de acceso concurrente
al modelo si el runtime de tau2 llegara a paralelizar client calls.

Uso tipico (wiring en ``cotmem.agentic.runner``):

    from .serving.mlx_client import MLXModelClient
    from .serving.user_sim_server import start_user_sim_server

    client = MLXModelClient.from_config(cfg)
    port = cfg.get("model", {}).get("user_sim_server", {}).get("port")
    if port:
        start_user_sim_server(client, port=int(port))
"""

from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from ..extraction import extract


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Lock de proceso compartido por default: si el llamador no pasa uno propio,
# todas las instancias de servidor levantadas sin lock explicito comparten
# este candado global, que sigue sirviendo para serializar generate() dentro
# del mismo proceso. RLock por la misma razon que MLXModelClient._generation_lock
# (ver ese modulo): este mismo lock envuelve tanto la mutacion de max_tokens
# como la llamada a chat(), que puede volver a tomar un lock equivalente.
_DEFAULT_GENERATION_LOCK = threading.RLock()


def strip_think_blocks(text: str) -> str:
    """Remueve bloques ``<think>...</think>`` residuales de una generacion.

    El user-sim se genera con ``enable_thinking=False``, pero algunos chat
    templates igual dejan pasar un bloque de razonamiento vacio o el modelo
    lo emite de todos modos; lo sacamos para no ensuciar el output que ve
    litellm/tau2.
    """
    if not text:
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Si quedo un <think> abierto sin cierre (generacion cortada), tambien lo
    # recortamos usando el extractor compartido del producto.
    ext = extract(cleaned)
    return (ext.answer or cleaned).strip()


class _UserSimState:
    """Estado compartido entre requests: el cliente MLX y el lock de generacion."""

    def __init__(self, mlx_client: Any, lock: Optional[threading.Lock] = None):
        self.mlx_client = mlx_client
        if lock is not None:
            self.lock = lock
        else:
            # Reusa el lock del propio cliente si lo tiene (MLXModelClient real);
            # si no (p.ej. un fake client de test), cae al lock global de modulo.
            self.lock = getattr(mlx_client, "_generation_lock", None) or _DEFAULT_GENERATION_LOCK


def _messages_from_payload(payload: dict) -> list[dict]:
    messages = payload.get("messages") or []
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            # Formato de "content parts" (algunos clientes OpenAI lo mandan asi).
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        out.append({"role": role, "content": content})
    return out


def _openai_chat_completion(
    *, model: str, content: str, prompt_tokens: int, completion_tokens: int
) -> dict:
    now = int(time.time())
    return {
        "id": f"chatcmpl-user-sim-{now}",
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_handler(state: _UserSimState) -> type:
    class Handler(BaseHTTPRequestHandler):
        server_version = "cotmem-user-sim-shim/1.0"

        def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
            # Silenciar el logging de acceso por default; ruidoso en corridas largas.
            pass

        def do_POST(self) -> None:  # noqa: N802 - stdlib signature
            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": {"message": f"not found: {self.path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw_body = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw_body or b"{}")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": f"invalid request: {exc}"}})
                return

            requested_model = payload.get("model", "user-sim-local")
            messages = _messages_from_payload(payload)
            max_tokens = int(payload.get("max_tokens") or 512)

            try:
                content = self._generate(messages, max_tokens=max_tokens)
            except Exception as exc:  # pragma: no cover - defensive, red-cort real
                self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
                return

            usage = getattr(state.mlx_client, "last_usage", {}) or {}
            body = _openai_chat_completion(
                model=requested_model,
                content=content,
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            )
            self._send_json(200, body)

        def _generate(self, messages: list[dict], *, max_tokens: int) -> str:
            # El shim IGNORA el nombre de modelo del request: litellm manda
            # model="user-sim-local" (openai/user-sim-local) pero este server
            # siempre responde con el modelo MLX ya cargado en `state.mlx_client`.
            client = state.mlx_client
            prev_max_tokens = getattr(client, "max_tokens", None)
            with state.lock:
                try:
                    if max_tokens and prev_max_tokens is not None:
                        client.max_tokens = max_tokens
                    raw = client.chat(
                        messages,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                finally:
                    if prev_max_tokens is not None:
                        client.max_tokens = prev_max_tokens
            return strip_think_blocks(raw)

        def _send_json(self, status: int, body: dict) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def start_user_sim_server(
    mlx_client: Any,
    *,
    port: int,
    lock: Optional[threading.Lock] = None,
    host: str = "127.0.0.1",
) -> threading.Thread:
    """Levanta el shim en un thread daemon y devuelve el thread ya iniciado.

    ``mlx_client`` es el mismo ``MLXModelClient`` (o cualquier objeto con un
    metodo ``.chat(messages, chat_template_kwargs=...)`` y atributo
    ``last_usage``) usado por el agente principal, para no cargar el modelo
    dos veces. ``lock`` permite compartir el candado de generacion del
    llamador; si no se pasa, se usa un lock global de modulo.
    """
    state = _UserSimState(mlx_client, lock=lock)
    handler_cls = _make_handler(state)
    httpd = ThreadingHTTPServer((host, int(port)), handler_cls)
    thread = threading.Thread(
        target=httpd.serve_forever,
        name=f"user-sim-shim-{port}",
        daemon=True,
    )
    thread.httpd = httpd  # type: ignore[attr-defined]
    thread.start()
    return thread
