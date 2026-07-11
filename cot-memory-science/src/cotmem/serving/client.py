"""Cliente HTTP mínimo (stdlib) para un servidor vLLM OpenAI-compatible.

Usa solo `urllib` para no depender de `openai` dentro del contenedor offline.
Provee las callables que el runner espera:
  - model_call(context)     -> salida cruda del modelo (incluye <think>...</think>)
  - compressor_call(prompt) -> texto post-razonamiento (sin <think>) para c(·)
  - count_tokens(text)      -> tokens (tokenizer del modelo si está; si no, heurística)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import List, Optional

from ..extraction import extract


class ServingClient:
    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8000/v1",
        model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        temperature: float = 0.6,
        max_tokens: int = 4096,
        api_key: str = "EMPTY",
        tokenizer_path: Optional[str] = None,
        timeout: float = 600.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.timeout = timeout
        self._tok = _load_tokenizer(tokenizer_path or model)
        self.last_usage = {}

    # --- API ---------------------------------------------------------------

    @classmethod
    def from_env(cls) -> "ServingClient":
        return cls(
            base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
            model=os.environ.get("MODEL", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
            temperature=float(os.environ.get("TEMPERATURE", "0.6")),
            max_tokens=int(os.environ.get("MAX_TOKENS", "4096")),
            tokenizer_path=os.environ.get("TOKENIZER_PATH"),
        )

    def chat(
        self,
        messages: List[dict],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        chat_template_kwargs: Optional[dict] = None,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        # Extensión de vLLM al endpoint OpenAI: deja pasar kwargs al chat template
        # (p.ej. enable_thinking / preserve_thinking de Qwen3.x). Sin esto el piloto
        # Preserve Thinking no puede correr sobre vLLM, solo sobre MLX.
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        self.last_usage = body.get("usage") or {}
        msg = body["choices"][0]["message"]
        # vLLM nuevo usa `reasoning`; versiones anteriores, `reasoning_content`.
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
        if reasoning:
            content = f"<think>{reasoning}</think>{content}"
        self._dump_transcript(payload, content, body)
        return content

    def _dump_transcript(self, payload: dict, content: str, body: dict) -> None:
        """Dump opt-in de cada request/respuesta completa (auditoría de conversaciones).

        Se activa con la env var COTMEM_TRANSCRIPT_DIR; sin ella no hace nada.
        Guarda los `messages` exactos enviados (historial completo del turno),
        los chat_template_kwargs, la respuesta cruda y el usage, en un JSONL
        append-only. Nunca debe romper la corrida.
        """
        out_dir = os.environ.get("COTMEM_TRANSCRIPT_DIR")
        if not out_dir:
            return
        try:
            os.makedirs(out_dir, exist_ok=True)
            rec = {
                "ts": time.time(),
                "model": self.model,
                "request": {k: v for k, v in payload.items() if k != "model"},
                "response_content": content,
                "usage": body.get("usage") or {},
                # llama.cpp expone timings: prompt_n = tokens realmente prefilleados
                # (los que NO estaban en KV cache) -> mide reuso de cache por request.
                "timings": body.get("timings"),
            }
            with open(os.path.join(out_dir, "transcripts.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def model_call(self, context: str, *, seed: Optional[int] = None, temperature: Optional[float] = None) -> str:
        """Generación principal: el contexto ya trae el system + transcript.

        Si el contexto es un ``NativeChatContext`` (piloto Preserve Thinking) trae
        ``chat_template_kwargs``; los reenviamos para que el server aplique el modo
        thinking correcto. Igual que hace el backend MLX.

        ``temperature`` permite override por request (p.ej. retry anti-loop con
        sampling en vez del greedy de la config) sin tocar el server.
        """
        messages = getattr(context, "messages", None)
        if messages is None:
            messages = [{"role": "user", "content": context}]
        return self.chat(
            messages,
            seed=seed,
            temperature=temperature,
            chat_template_kwargs=getattr(context, "chat_template_kwargs", None),
        )

    def compressor_call(self, prompt: str, *, seed: Optional[int] = None) -> str:
        """Compresión vía LLM: devolvemos solo la parte post-<think> (limpia)."""
        raw = self.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=min(self.max_tokens, 1024),
            seed=seed,
        )
        return extract(raw).answer

    def count_tokens(self, text: str) -> int:
        if self._tok is not None:
            try:
                return len(self._tok.encode(text))
            except Exception:
                pass
        return max(1, len(text) // 4)  # heurística ~4 chars/token


def _load_tokenizer(name_or_path: str):
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
    except Exception:
        return None


def wait_for_server(base_url: str = "http://localhost:8000/v1", *, timeout: float = 1800.0, interval: float = 3.0) -> bool:
    """Espera a que el endpoint /models responda (servidor listo)."""
    url = base_url.rstrip("/") + "/models"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(interval)
    return False
