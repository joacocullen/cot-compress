"""Puerta única a llama.cpp: serialización, fidelity replay y telemetría."""

from __future__ import annotations

import asyncio
import copy
import time
from pathlib import Path
from typing import Any

import httpx

from cotcompress.extraction import extract
from cotcompress.serving.llamacpp_backend import LLAMA_GENERATION_LOCK, acquire_generation_lock

from .artifacts import append_jsonl, atomic_write_json, stable_digest
from .runtime import MemoryProbe, RuntimeManager, _reasoning_in_think_block
from .schemas import BrokerChatRequest
from .settings import ResearchSettings
from .storage import utc_now
from .tool_payload import normalize_openai_tool_arguments


class ModelBroker:
    def __init__(self, settings: ResearchSettings, runtime: RuntimeManager):
        self.settings = settings
        self.runtime = runtime

    async def chat(self, request: BrokerChatRequest) -> dict[str, Any]:
        request_id = stable_digest(
            {
                "messages": request.messages,
                "tools": request.tools,
                "tool_choice": request.tool_choice,
                "response_format": request.response_format,
                "seed": request.seed,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "think": request.think,
            }
        )
        frozen_path = self._frozen_path(request)
        if frozen_path and frozen_path.exists():
            frozen = _load_json(frozen_path)
            if frozen.get("request_hash") != request_id:
                raise RuntimeError(
                    "fidelity gate: el prompt del primer turno difiere entre brazos "
                    f"({request_id[:12]} != {str(frozen.get('request_hash'))[:12]})"
                )
            replay = copy.deepcopy(frozen["response"])
            replay["replayed"] = True
            replay["physical_usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            self._record(request, replay)
            return replay

        await acquire_generation_lock()
        try:
            result = await self._call_llama(request)
        finally:
            LLAMA_GENERATION_LOCK.release()
        result["request_hash"] = request_id
        result["replayed"] = False
        result["physical_usage"] = copy.deepcopy(result["logical_usage"])
        if frozen_path:
            atomic_write_json(
                frozen_path,
                {"request_hash": request_id, "response": result, "created_at": utc_now()},
            )
        self._record(request, result)
        return result

    async def _call_llama(self, request: BrokerChatRequest) -> dict[str, Any]:
        MemoryProbe.require(self.settings.memory_cell_min_gb, operation="generar con el modelo")
        normalized_messages = normalize_openai_tool_arguments(
            request.messages,
            strict=bool(request.run_id),
        )
        if request.run_id:
            runtime_status = await asyncio.to_thread(self.runtime.status)
            if not runtime_status.get("healthy") or not runtime_status.get("profile"):
                raise RuntimeError(
                    "model mismatch: llama-server no está saludable o verificable"
                )
            profile = runtime_status["profile"]
            manifest_path = self.settings.artifact_root / request.run_id / "manifest.json"
            if not manifest_path.is_file():
                raise RuntimeError(
                    f"model mismatch: falta el manifest de la corrida {request.run_id}"
                )
            expected_profile_id = str(
                (_load_json(manifest_path).get("model") or {}).get("id") or ""
            )
            if expected_profile_id != profile["id"]:
                raise RuntimeError(
                    "model mismatch: la corrida fijó "
                    f"{expected_profile_id or 'sin perfil'}; el runtime cargó {profile['id']}"
                )
        else:
            profile = self.runtime.loaded_profile()
        payload = {
            "model": profile["id"],
            "messages": normalized_messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {
                "enable_thinking": request.think,
                "preserve_thinking": request.think,
            },
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        for key in ("tools", "tool_choice", "response_format"):
            value = getattr(request, key)
            if value is not None:
                payload[key] = value
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=None) as client:
            template_gate = await self._verify_template_payload(
                request,
                client,
                messages=normalized_messages,
            )
            task = asyncio.create_task(
                client.post(f"{self.settings.llama_base_url}/v1/chat/completions", json=payload)
            )
            critical_samples = 0
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=1.0)
                if task in done:
                    break
                memory = MemoryProbe.sample()
                available = memory.get("available_gb")
                critical_samples = critical_samples + 1 if (
                    available is not None and available < self.settings.memory_critical_gb
                ) else 0
                if critical_samples >= 3:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    await asyncio.to_thread(self.runtime.stop)
                    raise MemoryError(
                        "guard de RAM: tres muestras consecutivas debajo de "
                        f"{self.settings.memory_critical_gb:g} GiB; se descargó el modelo"
                    )
            response = task.result()
            status_code = int(getattr(response, "status_code", 200))
            if status_code >= 400:
                detail = str(getattr(response, "text", "")).strip()
                if len(detail) > 2000:
                    detail = detail[:2000] + "…"
                raise RuntimeError(
                    "llama.cpp /v1/chat/completions devolvió "
                    f"HTTP {status_code}: {detail or 'sin detalle'}"
                )
            body = response.json()
        elapsed_ms = (time.perf_counter() - started) * 1000
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("llama.cpp devolvió una respuesta sin choices")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "")
        reasoning_field = message.get("reasoning_content") or message.get("reasoning")
        parsed = extract(content, reasoning_field=str(reasoning_field) if reasoning_field is not None else None)
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        logical_usage = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        if not logical_usage["total_tokens"]:
            logical_usage["total_tokens"] = logical_usage["prompt_tokens"] + logical_usage["completion_tokens"]
        return {
            "content": parsed.answer,
            "reasoning": parsed.cot,
            "raw_content": content,
            "tool_calls": message.get("tool_calls") or [],
            "finish_reason": choices[0].get("finish_reason"),
            "had_explicit_reasoning": parsed.had_explicit_cot,
            "logical_usage": logical_usage,
            "timings": timings,
            "cache_n": int(timings.get("cache_n") or 0),
            "prompt_n": int(timings.get("prompt_n") or logical_usage["prompt_tokens"]),
            "ttft_ms": _optional_float(timings.get("ttft_ms")),
            "prefill_ms": _optional_float(timings.get("prompt_ms")),
            "decode_ms": _optional_float(timings.get("predicted_ms")),
            "decode_tokens_per_second": _optional_float(
                timings.get("predicted_per_second")
            ),
            "latency_ms": elapsed_ms,
            "template_gate": template_gate,
            "model_profile_id": profile["id"],
            "completed_at": utc_now(),
        }

    async def _verify_template_payload(
        self,
        request: BrokerChatRequest,
        client: httpx.AsyncClient,
        *,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Verify the exact scientific payload before every physical inference."""

        if request.actor != "agent" or not request.run_id:
            return {"ok": True, "skipped": "non_scientific_actor"}
        messages = messages or normalize_openai_tool_arguments(
            request.messages,
            strict=True,
        )
        strategy = str(request.strategy_id or "")
        reasoning_values = [
            str(message.get("reasoning_content") or "")
            for message in messages
            if message.get("role") == "assistant" and message.get("reasoning_content")
        ]
        assistant_content = "\n".join(
            str(message.get("content") or "")
            for message in messages
            if message.get("role") == "assistant"
        )
        if "<assistant_internal_memory" in assistant_content:
            raise RuntimeError(
                "fidelity template gate: se detectó un tag interno dentro del contenido visible"
            )
        if strategy in {"answer_only", "discard"} and reasoning_values:
            raise RuntimeError(
                f"fidelity template gate: {strategy} recibió reasoning_content inesperado"
            )
        template_payload: dict[str, Any] = {
            "messages": messages,
            "chat_template_kwargs": {
                "enable_thinking": request.think,
                "preserve_thinking": request.think,
            },
        }
        if request.tools is not None:
            template_payload["tools"] = request.tools
        response = await client.post(
            f"{self.settings.llama_base_url}/apply-template",
            json=template_payload,
        )
        response.raise_for_status()
        prompt = _template_text(response.json())
        missing = [
            value
            for value in reasoning_values
            if not _reasoning_in_think_block(prompt, value)
        ]
        if missing:
            raise RuntimeError(
                "fidelity apply-template gate: el template descartó reasoning_content "
                "o lo sacó del bloque think "
                f"({len(missing)} de {len(reasoning_values)} bloques)"
            )
        if strategy in {"answer_only", "discard"} and "<assistant_internal_memory" in prompt:
            raise RuntimeError(
                f"fidelity apply-template gate: {strategy} filtró razonamiento al prompt"
            )
        return {
            "ok": True,
            "strategy": strategy,
            "expected_reasoning_blocks": len(reasoning_values),
            "prompt_sha256": stable_digest(prompt),
        }

    def _frozen_path(self, request: BrokerChatRequest) -> Path | None:
        if not (
            request.freeze_first_turn
            and request.actor == "agent"
            and request.turn_index == 0
            and request.run_id
            and request.group_id
        ):
            return None
        return self.settings.artifact_root / request.run_id / "groups" / request.group_id / "turn0.json"

    def _record(self, request: BrokerChatRequest, response: dict[str, Any]) -> None:
        if not request.run_id:
            return
        base = self.settings.artifact_root / request.run_id
        if request.cell_id:
            path = base / "cells" / request.cell_id / "model_calls.jsonl"
        else:
            path = base / "model_calls.jsonl"
        append_jsonl(
            path,
            {
                "timestamp": utc_now(),
                "run_id": request.run_id,
                "cell_id": request.cell_id,
                "group_id": request.group_id,
                "turn_index": request.turn_index,
                "actor": request.actor,
                "request": request.model_dump(mode="json", exclude={"messages"}),
                "messages": request.messages,
                "response": response,
            },
        )


def _load_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text())


def _optional_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _template_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("prompt", "content", "text"):
            if isinstance(value.get(key), str):
                return str(value[key])
        return "\n".join(_template_text(item) for item in value.values())
    if isinstance(value, list):
        return "\n".join(_template_text(item) for item in value)
    return ""
