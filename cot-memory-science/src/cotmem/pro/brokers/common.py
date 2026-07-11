"""Shared HTTP model client, compression engine and fidelity helpers."""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ..schema import ModelCallStat


DEFAULT_CONTROL_PLANE = "http://127.0.0.1:8010"


class BrokerHTTPError(RuntimeError):
    pass


class CompressionFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class GenerationSettings:
    max_tokens: int = 1536
    max_turns: int = 30
    temperature: float = 0.6
    compression_timeout_seconds: int = 180

    @classmethod
    def from_context(cls, context: Mapping[str, Any]) -> "GenerationSettings":
        cell = dict(context.get("cell") or {})
        generation = dict(cell.get("generation") or {})
        return cls(
            max_tokens=int(generation.get("max_tokens") or 1536),
            max_turns=int(generation.get("max_turns") or 30),
            temperature=float(
                generation.get("temperature")
                if generation.get("temperature") is not None
                else 0.6
            ),
            compression_timeout_seconds=int(
                generation.get("compression_timeout_seconds") or 180
            ),
        )


def control_plane_url() -> str:
    return os.environ.get("COTCOMPRESS_PRO_API_BASE_URL", DEFAULT_CONTROL_PLANE).rstrip(
        "/"
    )


def runtime_benchmark_path(benchmark: str) -> Path:
    runtime = Path(os.environ.get("COTCOMPRESS_RUNTIME_DIR", ".runtime")).expanduser()
    return (runtime / "benchmarks" / benchmark).resolve()


def broker_url_from_context(context: Mapping[str, Any]) -> str:
    manifest = dict(context.get("manifest") or {})
    llama = dict(manifest.get("llama_cpp") or {})
    return str(
        llama.get("model_broker_url")
        or os.environ.get("COTCOMPRESS_PRO_API_BASE_URL")
        or DEFAULT_CONTROL_PLANE
    ).rstrip("/")


def verify_template_canary(context: Mapping[str, Any]) -> dict[str, Any]:
    """Mechanically verify native reasoning preservation through `/apply-template`."""

    manifest = dict(context.get("manifest") or {})
    llama = dict(manifest.get("llama_cpp") or {})
    base_url = str(llama.get("base_url") or "").rstrip("/")
    if not base_url:
        raise BrokerHTTPError(
            "control manifest is missing llama_cpp.base_url for the canary gate"
        )
    sentinel = "COTMEM_PRO_NATIVE_CANARY_7F3A"
    preserved = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "visible", "reasoning_content": sentinel},
        {"role": "user", "content": "y"},
    ]
    stripped = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "visible"},
        {"role": "user", "content": "y"},
    ]
    prompts = []
    for messages, preserve in ((preserved, True), (stripped, False)):
        request = urllib.request.Request(
            base_url + "/apply-template",
            data=json.dumps(
                {
                    "messages": messages,
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "preserve_thinking": preserve,
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = json.loads(response.read())
        except Exception as exc:
            raise BrokerHTTPError(f"template canary request failed: {exc}") from exc
        prompts.append(_find_template_text(body))
    result = {
        "ok": sentinel in prompts[0] and sentinel not in prompts[1],
        "preserved": sentinel in prompts[0],
        "absent_from_answer_only": sentinel not in prompts[1],
    }
    if not result["ok"]:
        raise BrokerHTTPError(f"native reasoning template canary failed: {result}")
    return result


class ResearchModelClient:
    """Synchronous client for the control plane's globally serialized model."""

    def __init__(
        self,
        *,
        run_id: str,
        cell_id: str,
        group_id: str,
        strategy_id: str,
        settings: GenerationSettings,
        next_turn_index: int = 0,
        base_url: Optional[str] = None,
    ):
        self.run_id = run_id
        self.cell_id = cell_id
        self.group_id = group_id
        self.strategy_id = strategy_id
        self.settings = settings
        self.next_turn_index = int(next_turn_index)
        self.base_url = (base_url or control_plane_url()).rstrip("/")
        self.calls: list[ModelCallStat] = []
        self.responses: list[dict[str, Any]] = []
        self.last_usage: dict[str, Any] = {}
        self.last_prompt_text = ""

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/internal/model/chat") or self.base_url.endswith(
            "/internal/research/model/chat"
        ):
            return self.base_url
        if self.base_url.endswith("/api/research"):
            return self.base_url + "/internal/model/chat"
        return self.base_url + "/api/research/internal/model/chat"

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        actor: str = "agent",
        turn_index: Optional[int] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        think: bool = True,
        freeze_first_turn: Optional[bool] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if turn_index is None:
            turn_index = self.next_turn_index
            if actor == "agent":
                self.next_turn_index += 1
        if freeze_first_turn is None:
            freeze_first_turn = actor == "agent" and turn_index == 0
        payload = {
            "run_id": self.run_id,
            "cell_id": self.cell_id,
            "group_id": self.group_id,
            "turn_index": int(turn_index),
            "actor": actor,
            "strategy_id": self.strategy_id,
            "messages": [dict(message) for message in messages],
            "seed": seed,
            "temperature": self.settings.temperature
            if temperature is None
            else float(temperature),
            "max_tokens": int(max_tokens or self.settings.max_tokens),
            "think": bool(think),
            "freeze_first_turn": bool(freeze_first_turn),
        }
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = dict(response_format)
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=None) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise BrokerHTTPError(f"model broker HTTP {exc.code}: {detail}") from exc
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise BrokerHTTPError(f"model broker unavailable: {exc}") from exc
        if not isinstance(body, dict):
            raise BrokerHTTPError("model broker returned a non-object response")
        latency = float(
            body.get("latency_ms") or ((time.perf_counter() - started) * 1000.0)
        )
        usage = dict(body.get("logical_usage") or {})
        timings = dict(body.get("timings") or {})
        stat = ModelCallStat(
            actor=actor,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cache_n=int(body.get("cache_n") or 0),
            prompt_n=int(body.get("prompt_n") or usage.get("prompt_tokens") or 0),
            # TTFT is only scientifically meaningful when the control plane measured
            # it from a streamed response. llama.cpp's ``prompt_ms`` is prefill time,
            # not TTFT, so an unavailable TTFT must remain null.
            ttft_ms=_number(body.get("ttft_ms")),
            prefill_ms=_number(
                body.get("prefill_ms")
                if body.get("prefill_ms") is not None
                else (timings.get("prompt_ms") or timings.get("prompt_time_ms"))
            ),
            decode_ms=_number(
                body.get("decode_ms")
                if body.get("decode_ms") is not None
                else (timings.get("predicted_ms") or timings.get("generation_ms"))
            ),
            total_ms=latency,
            decode_tokens_per_second=_number(
                body.get("decode_tokens_per_second")
                if body.get("decode_tokens_per_second") is not None
                else (
                    timings.get("predicted_per_second")
                    or timings.get("tokens_per_second")
                )
            ),
            context_tokens=int(usage.get("total_tokens") or 0) or None,
            call_id=str(
                body.get("request_hash") or f"{self.cell_id}:{actor}:{turn_index}"
            ),
            timestamp=str(body.get("completed_at") or ""),
        )
        self.calls.append(stat)
        self.responses.append(body)
        self.last_usage = {
            **usage,
            "cache_n": stat.cache_n,
            "prompt_n": stat.prompt_n,
        }
        return body

    def __call__(self, context, *, seed=None, temperature=None) -> str:
        messages = getattr(context, "messages", None)
        if not messages:
            messages = [{"role": "user", "content": str(context)}]
        self.last_prompt_text = str(context)
        body = self.chat(
            messages,
            actor="agent",
            seed=seed,
            temperature=temperature,
            think=True,
        )
        return response_as_tagged_text(body)


def response_as_tagged_text(body: Mapping[str, Any]) -> str:
    reasoning = str(body.get("reasoning") or "").strip()
    content = str(body.get("content") or "").strip()
    if reasoning:
        return f"<think>\n{reasoning}\n</think>\n{content}".strip()
    return content


class CompressionEngine:
    """Canonical/custom c(.) implementation backed by the same serialized model."""

    def __init__(
        self,
        *,
        client: ResearchModelClient,
        strategy_spec: Mapping[str, Any],
        settings: GenerationSettings,
    ):
        self.client = client
        self.strategy_spec = dict(strategy_spec)
        self.strategy_id = str(self.strategy_spec.get("id") or "")
        self.kind = str(self.strategy_spec.get("kind") or "canonical")
        self.settings = settings
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms = 0.0
        self.call_count = 0
        self.fallback_count = 0
        self._cache: dict[str, str] = {}

    @property
    def effective_strategy(self) -> str:
        return (
            f"custom:{self.strategy_id}" if self.kind == "custom" else self.strategy_id
        )

    @property
    def calls(self) -> list[ModelCallStat]:
        return [call for call in self.client.calls if call.actor == "compressor"]

    def compress(self, reasoning: str, _strategy: str = "", _context=None) -> str:
        if not reasoning:
            return ""
        if reasoning in self._cache:
            return self._cache[reasoning]
        started = time.perf_counter()
        before_calls = len(self.client.calls)
        if self.kind == "custom":
            text, custom_calls = _run_custom(
                code=str(self.strategy_spec.get("code") or ""),
                reasoning=reasoning,
                timeout_seconds=int(
                    self.strategy_spec.get("timeout_seconds")
                    or self.settings.compression_timeout_seconds
                ),
                client_config={
                    "run_id": self.client.run_id,
                    "cell_id": self.client.cell_id,
                    "group_id": self.client.group_id,
                    "strategy_id": self.client.strategy_id,
                    "settings": asdict(self.settings),
                    "base_url": self.client.base_url,
                },
            )
            self.client.calls.extend(
                ModelCallStat.from_dict(row) for row in custom_calls
            )
        else:
            try:
                from cotcompress.compression import CompressionSource, get_strategy
                from cotcompress.compression.base import TurnReasoning
            except ImportError as exc:
                raise CompressionFailure(
                    "cotcompress canonical strategies are not installed"
                ) from exc
            source_name = str(self.strategy_spec.get("source") or "self")
            source = CompressionSource(source_name)

            def llm_call(prompt: str) -> str:
                body = self.client.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Transform only the supplied reasoning. Do not answer the original task, "
                                "explain the transformation, or add a preamble."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    actor="compressor",
                    seed=10_000 + self.client.next_turn_index,
                    temperature=0.0,
                    max_tokens=min(2048, self.settings.max_tokens),
                    think=False,
                    freeze_first_turn=False,
                )
                return str(body.get("content") or "")

            result = get_strategy(self.strategy_id).compress(
                TurnReasoning(cot=reasoning, answer=""),
                source=source,
                llm_call=llm_call,
            )
            if not result.ok:
                self.fallback_count += 1
                raise CompressionFailure(
                    f"{self.strategy_id} degraded: {result.fallback_reason or 'unknown fallback'}"
                )
            text = result.text
        elapsed = (time.perf_counter() - started) * 1000.0
        new_calls = self.client.calls[before_calls:]
        self.call_count += max(1, len(new_calls))
        self.input_tokens += _rough_tokens(reasoning)
        self.output_tokens += _rough_tokens(text)
        self.latency_ms += sum(call.total_ms or 0.0 for call in new_calls) or elapsed
        self._cache[reasoning] = text
        return text


def memory_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    engine: CompressionEngine,
) -> list[dict[str, Any]]:
    from ..message_history import apply_message_history_v3

    return apply_message_history_v3(
        [dict(message) for message in messages],
        strategy=engine.effective_strategy,
        compressor=engine.compress
        if engine.effective_strategy not in {"full_cot", "answer_only", "discard"}
        else None,
    )


def _run_custom(
    *,
    code: str,
    reasoning: str,
    timeout_seconds: int,
    client_config: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    if not code.strip():
        raise CompressionFailure("custom strategy has empty code")
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=_custom_child,
        args=(code, reasoning, dict(client_config), writer),
    )
    process.start()
    writer.close()
    status = payload = calls = None
    try:
        if reader.poll(max(1, timeout_seconds)):
            status, payload, calls = reader.recv()
    except EOFError:
        pass
    finally:
        reader.close()
    if status is None:
        process.terminate()
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
        raise CompressionFailure(f"custom compression timeout ({timeout_seconds}s)")
    process.join(timeout=2)
    if status != "ok":
        raise CompressionFailure(str(payload))
    return str(payload), list(calls or ())


def _custom_child(
    code: str, reasoning: str, client_config: Mapping[str, Any], writer
) -> None:
    try:
        from cotcompress.compression.custom_strategy import (
            _code_embeds_reasoning_in_llm_call,
            _safe_builtins,
            build_reasoning_bound_prompt,
            morse_encode,
            sample_words,
        )

        client = ResearchModelClient(
            run_id=str(client_config["run_id"]),
            cell_id=str(client_config["cell_id"]),
            group_id=str(client_config["group_id"]),
            strategy_id=str(client_config["strategy_id"]),
            settings=GenerationSettings(**dict(client_config["settings"])),
            base_url=str(client_config["base_url"]),
        )
        embeds = _code_embeds_reasoning_in_llm_call(code)

        def llm_call(instruction: str) -> str:
            prompt = build_reasoning_bound_prompt(
                str(instruction),
                reasoning,
                reasoning_embedded=embeds,
            )
            body = client.chat(
                [
                    {"role": "system", "content": "Return only transformed reasoning."},
                    {"role": "user", "content": prompt},
                ],
                actor="compressor",
                temperature=0.0,
                think=False,
                freeze_first_turn=False,
            )
            text = str(body.get("content") or "")
            match = re.search(
                r"<transformed_reasoning>(.*?)</transformed_reasoning>", text, re.S
            )
            return match.group(1).strip() if match else text.strip()

        namespace = {
            "__builtins__": _safe_builtins(),
            "morse_encode": morse_encode,
            "sample_words": sample_words,
            "llm_call": llm_call,
        }
        exec(compile(code, "<custom_strategy>", "exec"), namespace)
        compress_fn = namespace.get("compress")
        if not callable(compress_fn):
            raise ValueError("custom code must define compress(reasoning: str) -> str")
        text = compress_fn(reasoning)
        if not isinstance(text, str):
            raise TypeError("custom compress must return str")
        writer.send(("ok", text, [asdict(call) for call in client.calls]))
    except Exception as exc:
        writer.send(("error", f"{type(exc).__name__}: {exc}", []))
    finally:
        writer.close()


def _number(value: Any) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _rough_tokens(text: str) -> int:
    words = str(text or "").split()
    return max(1, len(words)) if text else 0


def _find_template_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("prompt", "content", "text"):
            if isinstance(value.get(key), str):
                return str(value[key])
        return "\n".join(_find_template_text(item) for item in value.values())
    if isinstance(value, list):
        return "\n".join(_find_template_text(item) for item in value)
    return ""
