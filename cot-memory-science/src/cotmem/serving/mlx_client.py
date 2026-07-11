"""Local MLX backend for Mac experiments.

The client is intentionally lazy: importing or constructing it does not load a
large model. The model is loaded once on the first generation call.

Thread-safety: MLX (mlx-lm) is not thread-safe. When a single ``MLXModelClient``
is shared across threads -- e.g. the agentic runner's main generation path and
the in-process user-sim shim server (``serving/user_sim_server.py``) both
driving the *same* loaded model -- every call to ``generate()`` is serialized
through ``self._generation_lock``. tau2-bench is half-duplex (agent and
user-sim never generate concurrently in practice), so this lock does not cost
real throughput; it only prevents a data race if two threads ever did overlap.
"""

from __future__ import annotations

import copy
import os
import random
import threading
from pathlib import Path
from typing import List, Optional

from ..extraction import extract
from .prompt_diagnostics import (
    inject_preserved_reasoning,
    preserved_reasoning_diagnostics,
    reasoning_snippets,
)


DEFAULT_MLX_MODEL_PATH = (
    "/Users/matiasgomez/.cache/huggingface/hub/"
    "models--mlx-community--Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit"
)


class MLXModelClient:
    def __init__(
        self,
        *,
        model_path: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.0,
        top_k: int = 0,
        min_p: float = 0.0,
        max_tokens: int = 512,
        disable_thinking: bool = False,
        chat_template_kwargs: Optional[dict] = None,
        lazy: bool = True,
    ):
        self.model_path = _resolve_model_path(
            model_path or os.environ.get("MLX_MODEL_PATH", DEFAULT_MLX_MODEL_PATH)
        )
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.last_usage = {}
        self.last_prompt_text = ""
        self._last_prompt_fallback_applied = False
        self._model = None
        self._tokenizer = None
        # Serializa toda generacion (ver docstring del modulo); un caller externo
        # (p.ej. el shim del user-sim) puede compartir este mismo lock. RLock
        # (reentrante) porque un caller externo puede necesitar mantener el
        # lock tomado alrededor de su propia seccion critica (p.ej. mutar
        # max_tokens temporalmente) mientras tambien llama a chat(), que
        # vuelve a tomarlo internamente desde el mismo thread.
        self._generation_lock = threading.RLock()
        if not lazy:
            self.load()

    @classmethod
    def from_config(cls, cfg: dict) -> "MLXModelClient":
        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
        return cls(
            model_path=model_cfg.get("path") or model_cfg.get("name"),
            temperature=float(model_cfg.get("temperature", 0.0)),
            top_p=float(model_cfg.get("top_p", 0.0)),
            top_k=int(model_cfg.get("top_k", 0)),
            min_p=float(model_cfg.get("min_p", 0.0)),
            max_tokens=int(model_cfg.get("max_tokens", 512)),
            disable_thinking=bool(model_cfg.get("disable_thinking", False)),
            chat_template_kwargs=model_cfg.get("chat_template_kwargs") or {},
        )

    def load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        try:
            from mlx_lm import load
        except ModuleNotFoundError as exc:  # pragma: no cover - optional local backend
            raise ModuleNotFoundError(
                "Falta mlx-lm para usar backend MLX. Instalalo en el env local antes "
                "de correr modelos reales."
            ) from exc
        self._model, self._tokenizer = load(
            self.model_path,
            tokenizer_config={"fix_mistral_regex": True},
        )
        return self._model, self._tokenizer

    def model_call(self, context: str, *, seed: Optional[int] = None) -> str:
        return self.chat(
            getattr(context, "messages", None),
            fallback_prompt=str(context),
            seed=seed,
            chat_template_kwargs=getattr(context, "chat_template_kwargs", None),
        )

    def compressor_call(self, prompt: str, *, seed: Optional[int] = None) -> str:
        raw = self.chat([{"role": "user", "content": prompt}], seed=seed)
        return extract(raw).answer

    def chat(
        self,
        messages: Optional[List[dict]] = None,
        *,
        fallback_prompt: str = "",
        seed: Optional[int] = None,
        chat_template_kwargs: Optional[dict] = None,
    ) -> str:
        if seed is not None:
            random.seed(seed)
        model, tokenizer = self.load()
        prompt = self._format_prompt(
            tokenizer,
            messages,
            fallback_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )
        self.last_prompt_text = prompt
        prompt_tokens = self.count_tokens(prompt)
        try:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_sampler
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError("Falta mlx-lm para generar con backend MLX.") from exc
        sampler = None
        if self.temperature > 0 or self.top_p > 0 or self.top_k > 0 or self.min_p > 0:
            sampler = make_sampler(
                temp=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
            )
        with self._generation_lock:
            text = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=self.max_tokens,
                sampler=sampler,
                verbose=False,
            )
        text = _trim_generation(text)
        diagnostics = self._prompt_diagnostics(prompt, messages, chat_template_kwargs)
        diagnostics["prompt_template_fallback_applied"] = self._last_prompt_fallback_applied
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": self.count_tokens(text),
            **diagnostics,
        }
        return text

    def count_tokens(self, text: str) -> int:
        if self._tokenizer is not None:
            try:
                encoded = self._tokenizer.encode(text)
                return max(1, len(encoded))
            except Exception:
                pass
        return max(1, len(str(text)) // 4)

    def _format_prompt(
        self,
        tokenizer,
        messages: Optional[List[dict]],
        fallback: str,
        *,
        chat_template_kwargs: Optional[dict] = None,
    ) -> str:
        if messages:
            self._last_prompt_fallback_applied = False
            template_kwargs = copy.deepcopy(self.chat_template_kwargs)
            if chat_template_kwargs:
                template_kwargs.update(chat_template_kwargs)
            if self.disable_thinking:
                template_kwargs["enable_thinking"] = False
            preserve = bool(template_kwargs.get("preserve_thinking"))
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
                if self._needs_preserve_fallback(prompt, messages, preserve=preserve):
                    self._last_prompt_fallback_applied = True
                    fallback_messages = inject_preserved_reasoning(messages, preserve=preserve)
                    prompt = tokenizer.apply_chat_template(
                        fallback_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **template_kwargs,
                    )
                if self.disable_thinking:
                    prompt = _disable_qwen_thinking_prefill(prompt)
                return prompt
            except Exception:
                pass
            fallback_messages = inject_preserved_reasoning(messages, preserve=preserve)
            self._last_prompt_fallback_applied = bool(
                preserve and reasoning_snippets(messages, preserve=True)
            )
            return "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in fallback_messages
            )
        self._last_prompt_fallback_applied = False
        return fallback

    @staticmethod
    def _needs_preserve_fallback(prompt: str, messages: Optional[List[dict]], *, preserve: bool) -> bool:
        snippets = reasoning_snippets(messages or [], preserve=preserve)
        return bool(snippets) and not all(snippet in (prompt or "") for snippet in snippets)

    def _prompt_diagnostics(
        self,
        prompt: str,
        messages: Optional[List[dict]],
        chat_template_kwargs: Optional[dict],
    ) -> dict:
        template_kwargs = copy.deepcopy(self.chat_template_kwargs)
        if chat_template_kwargs:
            template_kwargs.update(chat_template_kwargs)
        if self.disable_thinking:
            template_kwargs["enable_thinking"] = False
        return preserved_reasoning_diagnostics(
            prompt,
            messages or [],
            preserve=bool(template_kwargs.get("preserve_thinking")),
            token_counter=self.count_tokens,
        )


def _resolve_model_path(path: str) -> str:
    """Accept either an MLX snapshot path or the Hugging Face cache repo root."""
    p = Path(path).expanduser()
    if (p / "config.json").exists():
        return str(p)
    snapshots = p / "snapshots"
    if snapshots.is_dir():
        candidates = sorted(
            (s for s in snapshots.iterdir() if (s / "config.json").exists()),
            key=lambda s: s.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return str(candidates[0])
    return str(p)


def _trim_generation(text: str) -> str:
    for marker in ("<|endoftext|>", "<|im_end|>", "</s>"):
        if marker in text:
            return text.split(marker, 1)[0]
    return text


def _disable_qwen_thinking_prefill(prompt: str) -> str:
    """Remove Qwen-style assistant `<think>` prefill for action-only runs."""
    for suffix in (
        "<|im_start|>assistant\n<think>\n",
        "<|im_start|>assistant\r\n<think>\r\n",
    ):
        if prompt.endswith(suffix):
            return prompt[: -len(suffix)] + "<|im_start|>assistant\n"
    return prompt
