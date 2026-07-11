"""Readiness, memory guards, setup jobs y proceso administrado de llama.cpp."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from .artifacts import atomic_write_json, sha256_file
from .catalog import (
    BENCHMARKS,
    MODEL_PROFILE,
    MODEL_PROFILES,
    get_model_profile,
)
from .settings import ResearchSettings
from .storage import ResearchStore, utc_now
from .tool_payload import normalize_openai_tool_arguments


GIB = 1024**3
_MODEL_DOWNLOAD_MARGIN_BYTES = 2 * GIB
_REQUIRED_LLAMA_FLAGS = {
    "gpu_layers": ("-ngl", "--gpu-layers", "--n-gpu-layers"),
    "context": ("-c", "--ctx-size"),
    "parallel": ("-np", "--parallel"),
    "flash_attention": ("--flash-attn", "-fa"),
    "cache_k": ("-ctk", "--cache-type-k"),
    "cache_v": ("-ctv", "--cache-type-v"),
    "prompt_cache_ram": ("--cache-ram",),
    "jinja": ("--jinja",),
    "chat_template_file": ("--chat-template-file",),
    "reasoning_format": ("--reasoning-format",),
    "metrics": ("--metrics",),
    "slots": ("--slots",),
    "model_alias": ("--alias",),
}


class MemoryProbe:
    @staticmethod
    def sample() -> dict[str, Optional[float]]:
        total = _total_memory_bytes()
        pressure = _mac_pressure_free_percent() if platform.system() == "Darwin" else None
        available = total * pressure / 100.0 if total and pressure is not None else _available_memory_bytes()
        return {
            "total_gb": round(total / GIB, 2) if total else None,
            "available_gb": round(available / GIB, 2) if available is not None else None,
            "pressure_free_percent": pressure,
        }

    @classmethod
    def require(cls, minimum_gb: float, *, operation: str) -> dict[str, Optional[float]]:
        sample = cls.sample()
        available = sample.get("available_gb")
        if available is None and minimum_gb > 0:
            raise RuntimeError(f"no se pudo medir RAM disponible antes de {operation}; se bloquea por seguridad")
        if available is not None and available < minimum_gb:
            raise RuntimeError(
                f"RAM insuficiente para {operation}: {available:.1f} GiB disponibles; "
                f"se requieren {minimum_gb:.1f} GiB"
            )
        return sample


class RuntimeManager:
    def __init__(self, settings: ResearchSettings):
        self.settings = settings
        self.settings.ensure_directories()
        self._lock = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._state_path = settings.runtime_dir / "llama-runtime.json"
        self._lock_path = settings.runtime_dir / "llama-server.lock"
        self._state = self._load_state()

    def llama_binary(self) -> Optional[str]:
        configured = os.environ.get("COTCOMPRESS_LLAMA_BIN")
        if configured:
            return configured if Path(configured).is_file() else None
        return shutil.which("llama-server")

    def model_path(self, profile_id: Optional[str] = None) -> Optional[Path]:
        profile = get_model_profile(profile_id)
        state_profile = self._state.get("profile")
        state_profile_id = state_profile.get("id") if isinstance(state_profile, dict) else None
        state_path = self._state.get("model_path")
        if state_profile_id == profile["id"] and state_path:
            active = Path(str(state_path)).expanduser()
            if active.is_file():
                return active.resolve()
        configured = os.environ.get("COTCOMPRESS_GGUF_PATH")
        if configured and Path(configured).expanduser().is_file():
            configured_path = Path(configured).expanduser().resolve()
            if _profile_for_path(configured_path, require_hash=False) == profile:
                return configured_path
        candidate = self.settings.model_dir / profile["filename"]
        if candidate.is_file():
            return candidate.resolve()
        return self._last_verified_model_path(profile)

    def loaded_profile(self) -> dict[str, Any]:
        """Perfil que respalda el alias del server actual (o el default detenido)."""

        profile = self._state.get("profile")
        profile_id = profile.get("id") if isinstance(profile, dict) else None
        try:
            return get_model_profile(profile_id)
        except ValueError:
            return MODEL_PROFILE

    def capabilities(self, binary: Optional[str] = None) -> dict[str, Any]:
        binary = binary or self.llama_binary()
        if not binary:
            return {"ok": False, "binary": None, "flags": {}, "missing": list(_REQUIRED_LLAMA_FLAGS)}
        try:
            result = subprocess.run(
                [binary, "--help"], capture_output=True, text=True, timeout=15, check=False
            )
            help_text = (result.stdout or "") + "\n" + (result.stderr or "")
        except Exception as exc:
            return {"ok": False, "binary": binary, "flags": {}, "missing": [], "error": str(exc)}
        flags = {
            name: next((alias for alias in aliases if alias in help_text), None)
            for name, aliases in _REQUIRED_LLAMA_FLAGS.items()
        }
        missing = [name for name, alias in flags.items() if alias is None]
        version = _first_line(help_text)
        return {
            "ok": result.returncode == 0 and not missing,
            "binary": binary,
            "version": version,
            "flags": flags,
            "missing": missing,
        }

    def build_command(
        self,
        *,
        binary: str,
        model_path: Path,
        capabilities: dict[str, Any],
        profile: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        profile = profile or MODEL_PROFILE
        if not capabilities.get("ok"):
            raise RuntimeError(
                "llama-server no expone todas las capacidades requeridas: "
                + ", ".join(capabilities.get("missing") or [])
            )
        flag = capabilities["flags"]
        template_path = _pinned_chat_template_path(profile)
        command = [
            binary,
            "-m",
            str(model_path),
            flag["gpu_layers"],
            "99",
            flag["context"],
            str(profile["context_size"]),
            flag["parallel"],
            "1",
            flag["flash_attention"],
            "on",
            flag["cache_k"],
            "q8_0",
            flag["cache_v"],
            "q8_0",
            flag["prompt_cache_ram"],
            "2048",
            "--host",
            self.settings.llama_host,
            "--port",
            str(self.settings.llama_port),
            flag["jinja"],
        ]
        if template_path is not None:
            command.extend([flag["chat_template_file"], str(template_path)])
        command.extend(
            [
                flag["reasoning_format"],
                str(profile.get("reasoning_format") or "none"),
                flag["metrics"],
                flag["slots"],
                flag["model_alias"],
                profile["id"],
            ]
        )
        if "--no-webui" in self._help_text(binary):
            command.append("--no-webui")
        return command

    def start(
        self,
        model_path: Optional[str] = None,
        *,
        profile_id: Optional[str] = None,
        attach_if_compatible: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            current = self.status(refresh=True)
            if current["state"] == "starting" and current.get("pid") and _pid_alive(int(current["pid"])):
                raise RuntimeError("llama-server ya se está iniciando")
            explicit_path = Path(model_path).expanduser().resolve() if model_path else None
            if explicit_path is not None and not explicit_path.is_file():
                raise RuntimeError("la ruta GGUF seleccionada no existe o no es un archivo")
            if profile_id is not None:
                profile = get_model_profile(profile_id)
            elif explicit_path is not None:
                profile = _profile_for_path(explicit_path, require_hash=True)
                if profile is None:
                    raise RuntimeError("el GGUF seleccionado no coincide con ningún perfil validado")
            elif current["healthy"]:
                profile = self.loaded_profile()
            else:
                profile = MODEL_PROFILE
            if current.get("server_reachable") and not current["healthy"]:
                raise RuntimeError(
                    current.get("error")
                    or "hay un llama-server incompatible en el puerto configurado"
                )
            if current["healthy"]:
                state_model_path = (
                    Path(str(current["model_path"])).expanduser().resolve()
                    if current.get("model_path")
                    and self.loaded_profile()["id"] == profile["id"]
                    else None
                )
                selected = explicit_path or state_model_path or self.model_path(profile["id"])
                if selected is not None:
                    self._verify_model(selected, profile)
                compatibility = self.inspect_server(
                    expected_model_path=selected,
                    expected_profile=profile,
                )
                if attach_if_compatible and compatibility["compatible"]:
                    managed = bool(current.get("managed"))
                    self._state.update(
                        state="running" if managed else "external",
                        managed=managed,
                        model_path=str(selected) if selected else compatibility.get("model_path"),
                        profile=profile,
                        compatibility=compatibility,
                    )
                    self._sync_serving_alias(profile)
                    self._save_state()
                    return self.status(refresh=False)
                if attach_if_compatible:
                    raise RuntimeError(
                        "hay un llama-server incompatible en el puerto configurado: "
                        + "; ".join(compatibility["reasons"])
                    )
                raise RuntimeError("ya hay un llama-server escuchando en el puerto configurado")
            MemoryProbe.require(self.settings.memory_load_min_gb, operation="cargar el modelo")
            binary = self.llama_binary()
            if not binary:
                raise RuntimeError("llama-server no está instalado o COTCOMPRESS_LLAMA_BIN es inválido")
            selected = explicit_path or self.model_path(profile["id"])
            if selected is None or not selected.is_file():
                raise RuntimeError(
                    f"no se encontró el GGUF para {profile['label']}; "
                    "descargalo o seleccioná una ruta válida"
                )
            self._verify_model(selected, profile)
            capabilities = self.capabilities(binary)
            command = self.build_command(
                binary=binary,
                model_path=selected,
                capabilities=capabilities,
                profile=profile,
            )
            self._acquire_process_lock()
            log_path = self.settings.runtime_dir / "llama-server.log"
            log_handle = log_path.open("ab", buffering=0)
            try:
                self._process = subprocess.Popen(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except BaseException:
                log_handle.close()
                self._release_process_lock()
                raise
            self._state = {
                "state": "starting",
                "managed": True,
                "pid": self._process.pid,
                "base_url": self.settings.llama_base_url,
                "model_path": str(selected),
                "profile": profile,
                "capabilities": capabilities,
                "command": command,
                "started_at": utc_now(),
                "error": None,
                "log_path": str(log_path),
            }
            self._sync_serving_alias(profile)
            self._save_state()
        deadline = time.monotonic() + float(os.environ.get("COTCOMPRESS_LLAMA_START_TIMEOUT", "120"))
        while time.monotonic() < deadline:
            with self._lock:
                if self._process and self._process.poll() is not None:
                    self._state.update(
                        state="error", error=f"llama-server terminó con código {self._process.returncode}"
                    )
                    self._save_state()
                    self._release_process_lock()
                    return self.status(refresh=False)
            if self._health():
                template = self.validate_reasoning_template(profile)
                with self._lock:
                    if not template["ok"]:
                        self.stop()
                        self._state.update(state="error", error=template["error"])
                    else:
                        self._state.update(state="running", template_validation=template)
                    self._save_state()
                return self.status(refresh=False)
            time.sleep(0.5)
        self.stop()
        with self._lock:
            self._state.update(state="error", error="timeout esperando /health de llama-server")
            self._save_state()
        return self.status(refresh=False)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            current = self.status(refresh=True)
            if current.get("server_reachable") and not current.get("managed"):
                raise RuntimeError(
                    "llama-server es externo y no puede detenerse desde CoT-Compress; "
                    "detenelo desde el proceso que lo inició"
                )
            pid = int(self._state.get("pid") or 0)
            managed = bool(self._state.get("managed"))
            process = self._process
            if managed and pid and _pid_alive(pid):
                try:
                    os.killpg(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline and _pid_alive(pid):
                    time.sleep(0.1)
                if _pid_alive(pid):
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
            if process is not None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            self._process = None
            self._release_process_lock()
            self._state = self._empty_state()
            self._sync_serving_alias(self._state["profile"])
            self._save_state()
            return self.status(refresh=False)

    def status(self, *, refresh: bool = True) -> dict[str, Any]:
        with self._lock:
            pid = int(self._state.get("pid") or 0)
            managed_alive = bool(self._state.get("managed") and pid and _pid_alive(pid))
            server_reachable = self._health() if refresh else bool(
                self._state.get("server_reachable")
                or self._state.get("state") in {"running", "external"}
            )
            healthy = self._state.get("state") in {"running", "external"} if not refresh else False
            if not refresh:
                pass
            elif server_reachable and managed_alive:
                # Durante `starting`, el loop de start todavía debe pasar el
                # template gate antes de publicar el runtime como listo.
                healthy = not (
                    self._state.get("state") == "starting"
                    and not self._state.get("template_validation")
                )
                if healthy:
                    self._state["state"] = "running"
            elif server_reachable:
                compatibility = self.inspect_server()
                detected_profile = compatibility.get("profile")
                healthy = bool(compatibility.get("compatible") and detected_profile)
                self._state.update(
                    state="external" if healthy else "error",
                    managed=False,
                    pid=None,
                    base_url=self.settings.llama_base_url,
                    model_path=compatibility.get("model_path"),
                    profile=detected_profile,
                    compatibility=compatibility,
                    error=(
                        None
                        if healthy
                        else "llama-server externo incompatible: "
                        + "; ".join(compatibility.get("reasons") or [])
                    ),
                )
                if healthy:
                    self._sync_serving_alias(detected_profile)
                self._save_state()
            elif self._state.get("state") in {"running", "starting"} and pid and not _pid_alive(pid):
                self._state.update(state="error", error="el proceso llama-server dejó de existir")
            elif not self._state.get("managed") and self._state.get("compatibility"):
                self._state = self._empty_state()
                self._sync_serving_alias(self._state["profile"])
                self._save_state()
            result = dict(self._state)
            result.setdefault("state", "stopped")
            result.setdefault("managed", False)
            result["healthy"] = bool(healthy)
            result["server_reachable"] = bool(server_reachable)
            result["base_url"] = self.settings.llama_base_url
            if result.get("profile") is not None:
                result["profile"] = self.loaded_profile()
            result.setdefault("capabilities", self.capabilities())
            result.setdefault("command", [])
            result.setdefault("pid", None)
            result.setdefault("model_path", None)
            result.setdefault("started_at", None)
            result.setdefault("error", None)
            return result

    def validate_reasoning_template(
        self, profile: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Prueba presencia, descarte y canal de thinking sobre `/apply-template`.

        `preserve_thinking=false` se prueba con el mismo payload que contiene
        reasoning; quitar el campo antes del test daría un falso positivo. La
        cadena de tools cubre además el caso posterior al último user, donde el
        template embebido de Qwen preserva thinking por defecto.
        """

        profile = profile or self.loaded_profile()
        sentinel = "COTCOMPRESS_REASONING_SENTINEL_7F3A"
        tool_sentinel = "COTCOMPRESS_TOOL_REASONING_SENTINEL_91C2"
        tool_argument_sentinel = "COTCOMPRESS_TOOL_ARGUMENT_SENTINEL_6B4D"
        preserved = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "visible", "reasoning_content": sentinel},
            {"role": "user", "content": "y"},
        ]
        raw_tool_chain = [
            {"role": "user", "content": "buscá x"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": tool_sentinel,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": json.dumps({"query": tool_argument_sentinel}),
                        },
                    }
                ],
            },
            {"role": "tool", "content": "resultado"},
        ]
        tool_chain = normalize_openai_tool_arguments(raw_tool_chain, strict=True)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "fixture",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]

        def payload(
            messages: list[dict[str, Any]],
            *,
            enable_thinking: bool = True,
            preserve_thinking: Optional[bool] = None,
            include_tools: bool = False,
        ) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
            if preserve_thinking is not None:
                kwargs["preserve_thinking"] = preserve_thinking
            body: dict[str, Any] = {
                "messages": messages,
                "chat_template_kwargs": kwargs,
            }
            if include_tools:
                body["tools"] = tools
            return body

        try:
            with httpx.Client(timeout=10) as client:
                responses = {
                    "keep": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(preserved, preserve_thinking=True),
                    ),
                    "drop": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(preserved, preserve_thinking=False),
                    ),
                    "tool_drop": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(
                            tool_chain,
                            preserve_thinking=False,
                            include_tools=True,
                        ),
                    ),
                    "tool_keep": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(
                            tool_chain,
                            preserve_thinking=True,
                            include_tools=True,
                        ),
                    ),
                    "tool_default": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(tool_chain, include_tools=True),
                    ),
                    "no_think": client.post(
                        f"{self.settings.llama_base_url}/apply-template",
                        json=payload(
                            [{"role": "user", "content": "x"}],
                            enable_thinking=False,
                            preserve_thinking=False,
                        ),
                    ),
                }
                for response in responses.values():
                    response.raise_for_status()

            prompts = {
                name: _template_text(response.json())
                for name, response in responses.items()
            }
            checks = {
                "preserved_in_think": _reasoning_in_think_block(prompts["keep"], sentinel),
                "preserve_false_absent": sentinel not in prompts["drop"],
                "tool_preserve_false_absent": tool_sentinel not in prompts["tool_drop"],
                "tool_default_preserved": _reasoning_in_think_block(
                    prompts["tool_default"], tool_sentinel
                ),
                "tool_argument_preserved_true": tool_argument_sentinel
                in prompts["tool_keep"],
                "tool_argument_preserved_false": tool_argument_sentinel
                in prompts["tool_drop"],
                "visible_content_preserved": all(
                    "visible" in prompts[name] for name in ("keep", "drop")
                ),
                "thinking_enabled_open": prompts["keep"].endswith("<think>\n"),
                "thinking_disabled_closed": prompts["no_think"].endswith(
                    "<think>\n\n</think>\n\n"
                ),
            }
            failures = [name for name, passed in checks.items() if not passed]
            ok = not failures
            template_config = profile.get("chat_template") or {}
            return {
                "ok": ok,
                **checks,
                "profile_id": profile.get("id"),
                "reasoning_format": profile.get("reasoning_format"),
                "chat_template_sha256": (
                    template_config.get("sha256")
                    or template_config.get("source_sha256")
                ),
                "prompt_sha256": {
                    name: hashlib.sha256(prompt.encode()).hexdigest()
                    for name, prompt in prompts.items()
                },
                "error": (
                    None
                    if ok
                    else "chat template incompatible: " + ", ".join(failures)
                ),
            }
        except Exception as exc:
            return {
                "ok": False,
                "preserved_in_think": False,
                "preserve_false_absent": False,
                "tool_preserve_false_absent": False,
                "tool_default_preserved": False,
                "tool_argument_preserved_true": False,
                "tool_argument_preserved_false": False,
                "thinking_enabled_open": False,
                "thinking_disabled_closed": False,
                "profile_id": profile.get("id"),
                "reasoning_format": profile.get("reasoning_format"),
                "error": str(exc),
            }

    def inspect_server(
        self,
        *,
        expected_model_path: Optional[Path] = None,
        expected_profile: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Valida un server externo antes de adoptarlo; `/health` solo no alcanza."""
        reasons: list[str] = []
        props: dict[str, Any] = {}
        models: dict[str, Any] = {}
        slots: Any = None
        try:
            with httpx.Client(timeout=5) as client:
                props_response = client.get(f"{self.settings.llama_base_url}/props")
                models_response = client.get(f"{self.settings.llama_base_url}/v1/models")
                slots_response = client.get(f"{self.settings.llama_base_url}/slots")
                props_response.raise_for_status()
                models_response.raise_for_status()
                slots_response.raise_for_status()
                props = props_response.json()
                models = models_response.json()
                slots = slots_response.json()
        except Exception as exc:
            reasons.append(f"faltan endpoints de capabilities: {exc}")

        slot_rows = slots if isinstance(slots, list) else []
        if len(slot_rows) != 1:
            reasons.append(f"slots={len(slot_rows)}; se requiere exactamente 1")

        model_path = _find_string(props, "model_path", "model", "model_file")
        model_rows = models.get("data", []) if isinstance(models, dict) else []
        model_id = model_rows[0].get("id") if model_rows and isinstance(model_rows[0], dict) else None
        profile: Optional[dict[str, Any]] = None
        if not model_rows:
            reasons.append("/v1/models no reportó un modelo")
        if expected_profile is not None:
            try:
                profile = get_model_profile(str(expected_profile.get("id") or ""))
            except ValueError as exc:
                reasons.append(str(exc))
            if model_id != expected_profile.get("id"):
                reasons.append(
                    f"alias de modelo={model_id}; se esperaba {expected_profile.get('id')}"
                )
        elif model_id:
            try:
                profile = get_model_profile(str(model_id))
            except ValueError:
                reasons.append(f"alias de modelo no reconocido: {model_id}")

        reported_template = (
            props.get("chat_template")
            if isinstance(props, dict) and isinstance(props.get("chat_template"), str)
            else None
        )
        reported_template_sha256 = (
            hashlib.sha256(reported_template.encode()).hexdigest()
            if reported_template is not None
            else None
        )
        reported_reasoning_format = (
            _find_string(slot_rows[0], "reasoning_format") if slot_rows else None
        )
        reasoning_format_source = "slots" if reported_reasoning_format is not None else None
        if profile is not None:
            template_config = profile.get("chat_template") or {}
            expected_template_sha256 = (
                template_config.get("sha256")
                or template_config.get("source_sha256")
            )
            accepted_template_hashes = {expected_template_sha256}
            pinned_template_path = _pinned_chat_template_path(profile)
            if pinned_template_path is not None:
                # `/props` normaliza el archivo y omite su newline final.
                normalized_template = pinned_template_path.read_text().rstrip("\n")
                accepted_template_hashes.add(
                    hashlib.sha256(normalized_template.encode()).hexdigest()
                )
            if reported_template_sha256 is None:
                reasons.append("/props no reportó el chat template activo")
            elif reported_template_sha256 not in accepted_template_hashes:
                reasons.append(
                    "chat template SHA-256="
                    f"{reported_template_sha256}; se esperaba {expected_template_sha256}"
                )
            expected_reasoning_format = str(profile.get("reasoning_format") or "none")
            if reported_reasoning_format is None and self._state.get("managed"):
                state_profile = self._state.get("profile") or {}
                if state_profile.get("id") == profile.get("id"):
                    reported_reasoning_format = _command_flag_value(
                        self._state.get("command"),
                        _REQUIRED_LLAMA_FLAGS["reasoning_format"],
                    )
                    if reported_reasoning_format is not None:
                        reasoning_format_source = "managed_command"
            if reported_reasoning_format is None:
                reasons.append("/slots no reportó reasoning_format")
            elif reported_reasoning_format != expected_reasoning_format:
                reasons.append(
                    f"reasoning_format={reported_reasoning_format}; "
                    f"se esperaba {expected_reasoning_format}"
                )

        context = _find_int(props, "n_ctx", "n_ctx_train", "context_length")
        if context is None and slot_rows:
            context = _find_int(slot_rows[0], "n_ctx", "n_ctx_slot", "context_size")
        expected_context = int((profile or MODEL_PROFILE)["context_size"])
        if context != expected_context:
            reasons.append(f"contexto={context}; se requiere {expected_context}")

        if expected_model_path is not None:
            if model_path:
                try:
                    same_model = Path(model_path).expanduser().resolve() == expected_model_path.resolve()
                except OSError:
                    same_model = Path(model_path).name == expected_model_path.name
                if not same_model:
                    reasons.append(f"modelo cargado={model_path}; esperado={expected_model_path}")
            else:
                reasons.append("el server no reportó la ruta del GGUF cargado")

        verification_path = expected_model_path
        if verification_path is None and model_path:
            verification_path = Path(model_path).expanduser()
        if profile is not None:
            if verification_path is None:
                reasons.append("el server no reportó una ruta GGUF verificable")
            elif not verification_path.is_file():
                reasons.append(f"la ruta GGUF reportada no es accesible: {verification_path}")
            else:
                try:
                    self._verify_model(verification_path.resolve(), profile)
                except (OSError, RuntimeError) as exc:
                    reasons.append(f"verificación GGUF: {exc}")

        template = self.validate_reasoning_template(profile) if not reasons else {
            "ok": False,
            "error": "omitido por incompatibilidades previas",
        }
        if not template.get("ok"):
            reasons.append(f"template gate: {template.get('error')}")
        return {
            "compatible": not reasons,
            "reasons": reasons,
            "context_size": context,
            "slots": len(slot_rows),
            "model_path": model_path,
            "model_id": model_id,
            "profile": profile,
            "chat_template_sha256": reported_template_sha256,
            "reasoning_format": reported_reasoning_format,
            "reasoning_format_source": reasoning_format_source,
            "template": template,
        }

    def _health(self) -> bool:
        try:
            response = httpx.get(f"{self.settings.llama_base_url}/health", timeout=0.5)
            return response.status_code == 200
        except Exception:
            return False

    def _verify_model(self, path: Path, profile: dict[str, Any]) -> None:
        path = path.expanduser().resolve()
        stat_result = path.stat()
        size = stat_result.st_size
        if size != profile["expected_size_bytes"]:
            raise RuntimeError(
                f"el GGUF seleccionado pesa {size} bytes; se esperaban "
                f"{profile['expected_size_bytes']} para {profile['label']}"
            )
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        cached_hash = None
        cached_verification: Optional[dict[str, Any]] = None
        try:
            manifest = json.loads(manifest_path.read_text())
            if _verification_matches(manifest, path, profile, stat_result=stat_result):
                cached_hash = manifest.get("sha256")
                cached_verification = manifest
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        # Un manifest con identidad correcta pero hash ajeno al perfil también
        # se considera stale: rehashear evita falsos negativos por metadata vieja.
        digest = cached_hash if cached_hash == profile["sha256"] else sha256_file(path)
        if digest != profile["sha256"]:
            raise RuntimeError(
                f"SHA-256 del GGUF no coincide con {profile['label']}: {digest}"
            )
        verification = (
            cached_verification
            if cached_hash == digest and cached_verification is not None
            else _verification_payload(path, profile, digest, stat_result=stat_result)
        )
        if cached_hash != digest:
            try:
                atomic_write_json(manifest_path, verification)
            except OSError:
                atomic_write_json(
                    self.settings.runtime_dir / "verified-models" / f"{digest}.json",
                    verification,
                )
        self._remember_verified_model(profile, verification)

    def _remember_verified_model(
        self,
        profile: dict[str, Any],
        verification: dict[str, Any],
    ) -> None:
        registry_path = self.settings.runtime_dir / "verified-models" / "registry.json"
        try:
            registry = json.loads(registry_path.read_text())
            if not isinstance(registry, dict):
                registry = {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            registry = {}
        if registry.get(profile["id"]) == verification:
            return
        registry[profile["id"]] = verification
        atomic_write_json(registry_path, registry)

    def _last_verified_model_path(self, profile: dict[str, Any]) -> Optional[Path]:
        registry_path = self.settings.runtime_dir / "verified-models" / "registry.json"
        try:
            registry = json.loads(registry_path.read_text())
            entry = registry.get(profile["id"]) if isinstance(registry, dict) else None
            path = Path(str((entry or {}).get("path") or "")).expanduser()
            if entry and path.is_file() and _verification_matches(entry, path, profile):
                return path.resolve()
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        return None

    def _help_text(self, binary: str) -> str:
        try:
            completed = subprocess.run(
                [binary, "--help"], capture_output=True, text=True, timeout=15, check=False
            )
            return (completed.stdout or "") + "\n" + (completed.stderr or "")
        except Exception:
            return ""

    def _load_state(self) -> dict[str, Any]:
        try:
            state = json.loads(self._state_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            state = self._empty_state()
        if state.get("managed") and state.get("pid") and not _pid_alive(int(state["pid"])):
            state = self._empty_state()
        profile = state.get("profile")
        profile_id = profile.get("id") if isinstance(profile, dict) else None
        try:
            state["profile"] = get_model_profile(profile_id)
        except ValueError:
            state["profile"] = MODEL_PROFILE
        self._sync_serving_alias(state["profile"])
        return state

    def _save_state(self) -> None:
        atomic_write_json(self._state_path, self._state)

    def _empty_state(self) -> dict[str, Any]:
        return {
            "state": "stopped",
            "managed": False,
            "pid": None,
            "base_url": self.settings.llama_base_url,
            "model_path": None,
            "profile": MODEL_PROFILE,
            "capabilities": {},
            "command": [],
            "started_at": None,
            "error": None,
        }

    @staticmethod
    def _sync_serving_alias(profile: dict[str, Any]) -> None:
        # LlamaCppBackend se cachea durante toda la vida de FastAPI. Mantener
        # este alias mutable evita tener que reiniciar el control plane al
        # cambiar de GGUF.
        os.environ["COTCOMPRESS_LLAMA_MODEL"] = str(profile["id"])

    def _acquire_process_lock(self) -> None:
        try:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                pid = int(self._lock_path.read_text().strip())
            except (OSError, ValueError):
                pid = 0
            if pid and _pid_alive(pid):
                raise RuntimeError(f"otro control plane posee el lock de llama.cpp (pid {pid})")
            self._lock_path.unlink(missing_ok=True)
            return self._acquire_process_lock()
        with os.fdopen(fd, "w") as handle:
            handle.write(str(os.getpid()))
            handle.flush()
            os.fsync(handle.fileno())

    def _release_process_lock(self) -> None:
        self._lock_path.unlink(missing_ok=True)


class SetupManager:
    def __init__(self, settings: ResearchSettings, store: ResearchStore):
        self.settings = settings
        self.store = store
        self._threads: dict[str, threading.Thread] = {}
        self._resource_jobs: dict[str, str] = {}
        self._lock = threading.Lock()

    def start_model_download(self, request: dict[str, Any]) -> dict[str, Any]:
        profile = get_model_profile(request.get("profile_id"))
        resolved = {
            "profile_id": profile["id"],
            "url": profile["download_url"],
            "filename": profile["filename"],
        }
        job = self.store.create_setup_job(str(uuid.uuid4()), "model", resolved)
        self._spawn(f"model:{profile['id']}", job["id"], self._download_model, resolved)
        return job

    def start_benchmark_setup(self, benchmark_id: str) -> dict[str, Any]:
        if benchmark_id not in BENCHMARKS:
            raise KeyError(benchmark_id)
        request = {"benchmark": benchmark_id, "commit": BENCHMARKS[benchmark_id]["commit"]}
        job = self.store.create_setup_job(str(uuid.uuid4()), "benchmark", request)
        self._spawn(f"benchmark:{benchmark_id}", job["id"], self._setup_benchmark, request)
        return job

    def _spawn(
        self,
        resource: str,
        job_id: str,
        target: Callable[[str, dict[str, Any]], None],
        request: dict[str, Any],
    ) -> None:
        def run() -> None:
            try:
                target(job_id, request)
            finally:
                with self._lock:
                    if self._resource_jobs.get(resource) == job_id:
                        self._resource_jobs.pop(resource, None)

        with self._lock:
            previous = self._resource_jobs.get(resource)
            if previous and self._threads.get(previous) and self._threads[previous].is_alive():
                self.store.update_setup_job(
                    job_id,
                    state="failed",
                    error_json={"type": "setup_conflict", "message": f"ya hay un setup activo para {resource}"},
                    finished_at=utc_now(),
                )
                raise RuntimeError(f"ya hay un setup activo para {resource}")
            thread = threading.Thread(target=run, daemon=True)
            self._threads[job_id] = thread
            self._resource_jobs[resource] = job_id
        thread.start()

    def _download_model(self, job_id: str, request: dict[str, Any]) -> None:
        profile = get_model_profile(request.get("profile_id"))
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        target = self.settings.model_dir / profile["filename"]
        partial = target.with_suffix(target.suffix + ".partial")
        try:
            self.store.update_setup_job(job_id, state="running", progress_json={"stage": "connecting"})
            expected_size = int(profile["expected_size_bytes"])
            existing = partial.stat().st_size if partial.exists() else 0
            if existing > expected_size:
                quarantined = _quarantine_partial(partial)
                raise RuntimeError(
                    f"el partial excedía el tamaño fijado y fue aislado en {quarantined.name}"
                )
            if existing == expected_size:
                digest = sha256_file(partial)
                if digest == profile["sha256"]:
                    self._promote_model(job_id, partial, target, profile, digest)
                    return
                quarantined = _quarantine_partial(partial)
                raise RuntimeError(
                    "el partial completo tenía SHA-256 inválido y fue aislado en "
                    f"{quarantined.name}; reintentá para descargar desde cero"
                )

            required_disk = expected_size - existing + _MODEL_DOWNLOAD_MARGIN_BYTES
            free_disk = shutil.disk_usage(self.settings.model_dir).free
            if free_disk < required_disk:
                raise RuntimeError(
                    "espacio insuficiente para completar el GGUF con margen seguro: "
                    f"{free_disk} bytes libres; se requieren {required_disk}"
                )

            req = urllib.request.Request(profile["download_url"])
            if existing:
                req.add_header("Range", f"bytes={existing}-")
            with urllib.request.urlopen(req, timeout=60) as response:
                status = int(getattr(response, "status", 0) or 0)
                append = existing > 0
                if append:
                    content_range = str(response.headers.get("Content-Range") or "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    valid_range = bool(
                        status == 206
                        and match
                        and int(match.group(1)) == existing
                        and int(match.group(2)) == expected_size - 1
                        and int(match.group(3)) == expected_size
                    )
                    if not valid_range:
                        quarantined = _quarantine_partial(partial)
                        raise RuntimeError(
                            "respuesta Range inválida; el partial fue aislado en "
                            f"{quarantined.name} para evitar un loop de reanudación"
                        )
                elif status != 200:
                    raise RuntimeError(f"status HTTP inesperado al descargar GGUF: {status}")

                content_length = int(response.headers.get("Content-Length") or 0)
                expected_remaining = expected_size - existing
                if content_length and content_length != expected_remaining:
                    if partial.exists():
                        quarantined = _quarantine_partial(partial)
                        suffix = f"; partial aislado en {quarantined.name}"
                    else:
                        suffix = ""
                    raise RuntimeError(
                        f"Content-Length={content_length}; se esperaban {expected_remaining}{suffix}"
                    )
                total = expected_size
                mode = "ab" if append else "wb"
                last_update = 0.0
                with partial.open(mode) as handle:
                    downloaded = existing
                    while chunk := response.read(4 * 1024 * 1024):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded > int(profile["expected_size_bytes"]):
                            raise RuntimeError("la descarga excede el tamaño esperado del GGUF fijado")
                        now = time.monotonic()
                        if now - last_update >= 0.5:
                            self.store.update_setup_job(
                                job_id,
                                progress_json={
                                    "stage": "downloading",
                                    "downloaded_bytes": downloaded,
                                    "total_bytes": total,
                                    "fraction": downloaded / total if total else None,
                                },
                            )
                            last_update = now
                    handle.flush()
                    os.fsync(handle.fileno())
            actual_size = partial.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"tamaño GGUF inválido: {actual_size}; esperado {expected_size}. "
                    "Se conserva .partial para reanudar."
                )
            digest = sha256_file(partial)
            if digest != profile["sha256"]:
                quarantined = _quarantine_partial(partial)
                raise RuntimeError(
                    f"SHA-256 GGUF inválido: {digest}; esperado {profile['sha256']}. "
                    f"El archivo fue aislado en {quarantined.name}."
                )
            self._promote_model(job_id, partial, target, profile, digest)
        except Exception as exc:
            self.store.update_setup_job(
                job_id,
                state="failed",
                error_json={"type": type(exc).__name__, "message": str(exc)},
                finished_at=utc_now(),
            )

    def _promote_model(
        self,
        job_id: str,
        partial: Path,
        target: Path,
        profile: dict[str, Any],
        digest: str,
    ) -> None:
        os.replace(partial, target)
        verification = {
            **_verification_payload(target, profile, digest),
            "url": profile["download_url"],
            "completed_at": utc_now(),
        }
        atomic_write_json(
            target.with_suffix(target.suffix + ".manifest.json"),
            verification,
        )
        # Persistir también la ruta permite reencontrar un GGUF manual fuera
        # de model_dir después de descargar/detener el runtime.
        runtime_registry = self.settings.runtime_dir / "verified-models" / "registry.json"
        try:
            registry = json.loads(runtime_registry.read_text())
            if not isinstance(registry, dict):
                registry = {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            registry = {}
        registry[profile["id"]] = verification
        atomic_write_json(runtime_registry, registry)
        self.store.update_setup_job(
            job_id,
            state="completed",
            progress_json={
                "stage": "completed",
                "path": str(target),
                "size_bytes": target.stat().st_size,
                "sha256": digest,
                "fraction": 1.0,
            },
            finished_at=utc_now(),
        )

    def _setup_benchmark(self, job_id: str, request: dict[str, Any]) -> None:
        benchmark = BENCHMARKS[request["benchmark"]]
        target = self.settings.benchmark_dir / request["benchmark"]
        env_path = self.settings.env_dir / request["benchmark"]
        try:
            self.store.update_setup_job(job_id, state="running", progress_json={"stage": "checkout"})
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not (target / ".git").is_dir():
                raise RuntimeError(f"{target} existe pero no es un checkout git")
            if not target.exists():
                target.mkdir(parents=True)
                _run(["git", "init", "-q"], cwd=target)
                _run(["git", "remote", "add", "origin", benchmark["repo"]], cwd=target)
            _run(["git", "fetch", "--depth", "1", "origin", benchmark["commit"]], cwd=target)
            _run(["git", "checkout", "--detach", "--force", "FETCH_HEAD"], cwd=target)
            actual = _run(["git", "rev-parse", "HEAD"], cwd=target).strip()
            if actual != benchmark["commit"]:
                raise RuntimeError(f"commit inesperado: {actual}")

            uv = shutil.which("uv")
            if not uv:
                raise RuntimeError("uv no está instalado")
            self.store.update_setup_job(job_id, progress_json={"stage": "creating_environment"})
            env_path.parent.mkdir(parents=True, exist_ok=True)
            if not (env_path / "bin" / "python").exists():
                _run([uv, "venv", "--python", "3.12", str(env_path)])
            python = env_path / "bin" / "python"
            root = Path(__file__).resolve().parents[4]
            install = [
                uv,
                "pip",
                "install",
                "--python",
                str(python),
                "-e",
                str(root / "cot-compress-system"),
                "-e",
                str(root / "cot-memory-science"),
            ]
            self.store.update_setup_job(job_id, progress_json={"stage": "installing_core"})
            _run(install)
            if request["benchmark"] == "tool_sandbox_official":
                _run(
                    [
                        uv,
                        "pip",
                        "install",
                        "--python",
                        str(python),
                        "-r",
                        str(root / "cot-memory-science" / "requirements-tool_sandbox_official.txt"),
                    ]
                )
            elif request["benchmark"] in {"tau2_bench", "terminal_bench"}:
                _run([uv, "pip", "install", "--python", str(python), "-e", str(target)])
            _clear_hidden_pth_files(env_path)
            _run(
                [
                    str(python),
                    "-c",
                    "import cotcompress, cotmem; "
                    "from cotmem.pro import worker as _pro_worker",
                ]
            )
            manifest = {
                "benchmark": request["benchmark"],
                "repo": benchmark["repo"],
                "commit": actual,
                "checkout": str(target),
                "python": str(python),
                "completed_at": utc_now(),
            }
            atomic_write_json(target / ".cotcompress-runtime-manifest.json", manifest)
            self.store.update_setup_job(
                job_id,
                state="completed",
                progress_json={"stage": "completed", **manifest, "fraction": 1.0},
                finished_at=utc_now(),
            )
        except Exception as exc:
            self.store.update_setup_job(
                job_id,
                state="failed",
                error_json={"type": type(exc).__name__, "message": str(exc)},
                finished_at=utc_now(),
            )


def build_readiness(settings: ResearchSettings, runtime: RuntimeManager) -> dict[str, Any]:
    memory = MemoryProbe.sample()
    disk = shutil.disk_usage(settings.runtime_dir)
    checks: list[dict[str, Any]] = []

    def add(check_id: str, label: str, status: str, detail: str, action: Optional[str] = None):
        row = {"id": check_id, "label": label, "status": status, "detail": detail}
        if action:
            row["action"] = action
        checks.append(row)

    # El control plane puede correr con el Python del demo básico. Lo que
    # realmente exige 3.12 es cada worker aislado (en especial tau2), y
    # SetupManager crea esos entornos con ``uv venv --python 3.12``. Mirar
    # ``sys.version_info`` acá marcaba falsamente bloqueada una Mac que sí
    # tenía python3.12 instalado cuando FastAPI se había levantado con 3.10.
    python_runtime = _python312_status()
    python_ok = python_runtime["ready"]
    add(
        "python",
        "Python 3.12",
        "ready" if python_ok else "blocked",
        python_runtime["detail"],
        "Instalar Python 3.12" if not python_ok else None,
    )
    uv = shutil.which("uv")
    add("uv", "uv", "ready" if uv else "blocked", uv or "No encontrado", "Instalar uv" if not uv else None)
    binary = runtime.llama_binary()
    caps = runtime.capabilities(binary)
    add(
        "llama_cpp",
        "llama.cpp",
        "ready" if caps.get("ok") else "blocked",
        binary or "llama-server no encontrado",
        "brew install llama.cpp" if not binary else None,
    )
    model_states: list[dict[str, Any]] = []
    for profile in MODEL_PROFILES.values():
        model = runtime.model_path(profile["id"])
        model_verified = False
        if model:
            try:
                runtime._verify_model(model, profile)
                model_verified = True
            except (OSError, RuntimeError):
                model_verified = False
        detail = (
            str(model)
            if model_verified
            else ("GGUF presente pero sin hash verificado" if model else "GGUF no descargado")
        )
        state = {
            "profile_id": profile["id"],
            "status": "ready" if model_verified else "missing",
            "verified": model_verified,
            "path": str(model) if model else None,
            "detail": detail,
        }
        model_states.append(state)
        add(
            f"model:{profile['id']}",
            profile["label"],
            "ready" if model_verified else "warning",
            detail,
            "Descargar modelo" if not model_verified else None,
        )
    verified_models = [state for state in model_states if state["verified"]]
    add(
        "model",
        "Modelo local validado",
        "ready" if verified_models else "blocked",
        (
            f"{len(verified_models)} de {len(model_states)} perfiles verificados"
            if verified_models
            else "No hay ningún GGUF verificado"
        ),
        "Descargar al menos un modelo" if not verified_models else None,
    )
    available = memory.get("available_gb")
    runtime_loaded = runtime.status(refresh=False).get("healthy", False)
    memory_minimum = (
        settings.memory_cell_min_gb if runtime_loaded else settings.memory_load_min_gb
    )
    memory_ok = available is None or available >= memory_minimum
    memory_detail = (
        f"{available:.1f} GiB disponibles · mínimo "
        f"{memory_minimum:g} GiB para {'ejecutar una celda' if runtime_loaded else 'cargar el modelo'}"
        if available is not None
        else "No medible"
    )
    add(
        "memory",
        "Memoria disponible",
        "ready" if memory_ok else "blocked",
        memory_detail,
        "Cerrar aplicaciones pesadas" if not memory_ok else None,
    )
    disk_gb = disk.free / GIB
    disk_ok = disk_gb >= 24
    add(
        "disk",
        "Espacio en disco",
        "ready" if disk_ok else "blocked",
        f"{disk_gb:.1f} GiB libres",
    )
    docker = _docker_status()
    add(
        "docker",
        "Docker",
        "ready" if docker["ready"] else "warning",
        docker["detail"],
        "Abrir Docker Desktop" if not docker["ready"] else None,
    )
    for benchmark_id, benchmark in BENCHMARKS.items():
        checkout = settings.benchmark_dir / benchmark_id
        actual = _git_head(checkout)
        env_python = settings.env_dir / benchmark_id / "bin" / "python"
        adapter = _adapter_readiness(
            benchmark_id,
            env_python,
            checkout=checkout,
            runtime_dir=settings.runtime_dir,
        )
        ok = actual == benchmark["commit"] and env_python.is_file() and adapter["ready"]
        if actual != benchmark["commit"]:
            detail = "checkout no preparado"
        elif not env_python.is_file():
            detail = "entorno Python aislado no preparado"
        else:
            detail = adapter["detail"]
        add(
            f"benchmark:{benchmark_id}",
            benchmark["label"],
            "ready" if ok else "blocked",
            detail,
            "Preparar benchmark" if not ok else None,
        )
    blockers = [row["detail"] for row in checks if row["status"] == "blocked"]
    return {
        "ready_for_fake": python_ok and disk_ok,
        "ready_for_real": not blockers,
        "checked_at": utc_now(),
        "checks": checks,
        "memory": memory,
        "disk": {"free_gb": round(disk_gb, 2)},
        "models": model_states,
        "blockers": blockers,
    }


def _template_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("prompt", "content", "formatted_prompt"):
            if isinstance(value.get(key), str):
                return value[key]
    return json.dumps(value, ensure_ascii=False)


def _reasoning_in_think_block(prompt: str, reasoning: str) -> bool:
    value = reasoning.strip()
    if not value:
        return False
    return re.search(
        rf"<think>\s*{re.escape(value)}\s*</think>",
        prompt,
        flags=re.DOTALL,
    ) is not None


def _pinned_chat_template_path(profile: dict[str, Any]) -> Optional[Path]:
    config = profile.get("chat_template") or {}
    if config.get("mode") != "pinned":
        return None
    filename = str(config.get("filename") or "")
    if not filename or Path(filename).name != filename:
        raise RuntimeError("el perfil declara un chat template fijado inválido")
    root = Path(__file__).resolve().parent / "chat_templates"
    path = root / filename
    if not path.is_file():
        raise RuntimeError(f"falta el chat template fijado para {profile['label']}: {path}")
    expected = str(config.get("sha256") or "")
    digest = sha256_file(path)
    if not expected or digest != expected:
        raise RuntimeError(
            f"SHA-256 del chat template no coincide con {profile['label']}: {digest}"
        )
    return path


def _verification_payload(
    path: Path,
    profile: dict[str, Any],
    digest: str,
    *,
    stat_result: Optional[os.stat_result] = None,
) -> dict[str, Any]:
    stat_result = stat_result or path.stat()
    return {
        "path": str(path.resolve()),
        "filename": path.name,
        "size_bytes": stat_result.st_size,
        "mtime_ns": stat_result.st_mtime_ns,
        "ctime_ns": stat_result.st_ctime_ns,
        "st_dev": stat_result.st_dev,
        "st_ino": stat_result.st_ino,
        "sha256": digest,
        "profile_id": profile["id"],
        "revision": profile["revision"],
        "verified_at": utc_now(),
    }


def _verification_matches(
    manifest: dict[str, Any],
    path: Path,
    profile: dict[str, Any],
    *,
    stat_result: Optional[os.stat_result] = None,
) -> bool:
    try:
        stat_result = stat_result or path.stat()
        return (
            Path(str(manifest.get("path") or "")).expanduser().resolve() == path.resolve()
            and manifest.get("size_bytes") == stat_result.st_size
            and manifest.get("mtime_ns") == stat_result.st_mtime_ns
            and manifest.get("ctime_ns") == stat_result.st_ctime_ns
            and manifest.get("st_dev") == stat_result.st_dev
            and manifest.get("st_ino") == stat_result.st_ino
            and manifest.get("profile_id") == profile["id"]
            and manifest.get("revision") == profile["revision"]
        )
    except (OSError, TypeError, ValueError):
        return False


def _model_manifest_verified(
    path: Path,
    profile: dict[str, Any],
    *,
    fallback_dir: Optional[Path] = None,
) -> bool:
    manifests = [path.with_suffix(path.suffix + ".manifest.json")]
    if fallback_dir is not None:
        manifests.append(fallback_dir / f"{profile['sha256']}.json")
    for manifest_path in manifests:
        try:
            manifest = json.loads(manifest_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            continue
        if _verification_matches(manifest, path, profile) and (
            manifest.get("size_bytes") == profile["expected_size_bytes"]
            and manifest.get("sha256") == profile["sha256"]
        ):
            return True
    return False


def _quarantine_partial(path: Path) -> Path:
    quarantined = path.with_name(f"{path.name}.invalid-{uuid.uuid4().hex[:12]}")
    os.replace(path, quarantined)
    return quarantined


def _profile_for_path(path: Path, *, require_hash: bool) -> Optional[dict[str, Any]]:
    """Resuelve rutas elegidas manualmente sin confiar en el nombre del archivo."""

    try:
        size = path.stat().st_size
    except OSError:
        return None
    candidates = [
        profile
        for profile in MODEL_PROFILES.values()
        if int(profile["expected_size_bytes"]) == size
    ]
    if not candidates:
        return None
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text())
        cached_profile = next(
            (
                profile
                for profile in candidates
                if _verification_matches(manifest, path, profile)
                and manifest.get("sha256") == profile["sha256"]
            ),
            None,
        )
        if cached_profile is not None:
            return cached_profile
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    if not require_hash and len(candidates) == 1:
        return candidates[0]
    digest = sha256_file(path)
    return next((profile for profile in candidates if profile["sha256"] == digest), None)


def _total_memory_bytes() -> Optional[int]:
    if platform.system() == "Darwin":
        try:
            return int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL
                ).strip()
            )
        except Exception:
            pass
        try:
            output = subprocess.check_output(
                ["/usr/bin/memory_pressure", "-Q"], text=True, timeout=5
            )
            match = re.search(r"system has\s+(\d+)", output, re.I)
            if match:
                return int(match.group(1))
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * size)
    except (ValueError, OSError, AttributeError):
        return None


def _available_memory_bytes() -> Optional[int]:
    if Path("/proc/meminfo").exists():
        match = re.search(r"^MemAvailable:\s+(\d+)\s+kB", Path("/proc/meminfo").read_text(), re.M)
        return int(match.group(1)) * 1024 if match else None
    return None


def _mac_pressure_free_percent() -> Optional[float]:
    try:
        output = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=5)
        match = re.search(r"free percentage:\s*([0-9.]+)%", output, re.I)
        return float(match.group(1)) if match else None
    except Exception:
        return None


def _docker_status() -> dict[str, Any]:
    binary = shutil.which("docker")
    if not binary:
        return {"ready": False, "detail": "docker CLI no encontrado"}
    try:
        completed = subprocess.run(
            [binary, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        version = completed.stdout.strip()
        # Algunas versiones de Docker Desktop devuelven código 0 aun cuando
        # el daemon está apagado, dejando la versión vacía y el error en
        # stderr. Exigir una versión evita un readiness verde falso.
        if completed.returncode == 0 and version:
            return {"ready": True, "detail": f"Docker {version}"}
        return {"ready": False, "detail": (completed.stderr or completed.stdout).strip()[-300:]}
    except Exception as exc:
        return {"ready": False, "detail": str(exc)}


def _python312_status() -> dict[str, Any]:
    """Comprueba el intérprete de workers, no el del control plane."""

    binary = shutil.which("python3.12")
    if not binary:
        return {"ready": False, "detail": "python3.12 no encontrado"}
    try:
        completed = subprocess.run(
            [binary, "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        version_text = (completed.stdout or completed.stderr).strip().splitlines()[0]
        parts = tuple(int(part) for part in version_text.split(".")[:2])
        ready = completed.returncode == 0 and (3, 12) <= parts < (3, 14)
        return {
            "ready": ready,
            "detail": f"{version_text} · {binary}" if version_text else binary,
        }
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        return {"ready": False, "detail": f"python3.12 inválido: {exc}"}


def _git_head(path: Path) -> Optional[str]:
    if not (path / ".git").exists():
        return None
    try:
        return _run(["git", "rev-parse", "HEAD"], cwd=path).strip()
    except Exception:
        return None


def _clear_hidden_pth_files(env_path: Path) -> None:
    """Hace importables los editables creados por uv dentro de un dotdir macOS.

    CPython 3.12 omite archivos ``.pth`` con el flag UF_HIDDEN. En esta Mac el
    primer venv creado bajo ``.runtime`` heredó ese flag y el setup parecía
    completo aunque ``import cotmem`` fallaba. El import smoke posterior es la
    segunda barrera para no volver a publicar un worker roto.
    """

    if platform.system() != "Darwin" or not hasattr(os, "chflags"):
        return
    hidden = getattr(stat, "UF_HIDDEN", 0)
    if not hidden:
        return
    for path in env_path.glob("lib/python*/site-packages/*.pth"):
        try:
            flags = path.stat().st_flags
            if flags & hidden:
                os.chflags(path, flags & ~hidden)
        except (AttributeError, OSError):
            continue


def _adapter_readiness(
    benchmark_id: str,
    python: Path,
    *,
    checkout: Path,
    runtime_dir: Path,
) -> dict[str, Any]:
    if not python.is_file():
        return {"ready": False, "detail": "entorno Python aislado no preparado"}
    if benchmark_id in {"mtr_bench", "tool_sandbox_official"}:
        module = (
            "cotmem.pro.brokers.mtr"
            if benchmark_id == "mtr_bench"
            else "cotmem.pro.brokers.toolsandbox"
        )
        try:
            completed = subprocess.run(
                [str(python), "-c", f"import {module}"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if completed.returncode == 0:
                return {"ready": True, "detail": "adapter Pro instalado"}
            return {"ready": False, "detail": (completed.stderr or "adapter no importable")[-300:]}
        except Exception as exc:
            return {"ready": False, "detail": str(exc)}

    module = {
        "tau2_bench": "cotmem.pro.brokers.tau2",
        "terminal_bench": "cotmem.pro.brokers.terminal",
    }[benchmark_id]
    if benchmark_id == "terminal_bench":
        capability_call = (
            "runtime_capability("
            f"{{'checkout': {str(checkout)!r}, 'python_executable': sys.executable}}, "
            "python_executable=sys.executable)"
        )
    else:
        capability_call = "runtime_capability()"
    probe = (
        "import json, sys; from dataclasses import asdict; "
        f"from {module} import runtime_capability; cap={capability_call}; "
        "print(json.dumps({'ready': cap.pro_ready, 'blocker': cap.blocker, "
        "'details': asdict(cap).get('details', {})}, sort_keys=True))"
    )
    try:
        env = os.environ.copy()
        env["COTCOMPRESS_RUNTIME_DIR"] = str(runtime_dir)
        completed = subprocess.run(
            [str(python), "-c", probe],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        rows = [line for line in completed.stdout.splitlines() if line.strip()]
        payload = json.loads(rows[-1]) if rows else {}
        ready = completed.returncode == 0 and payload.get("ready") is True
        return {
            "ready": ready,
            "detail": "adapter Pro built-in verificado" if ready else (
                payload.get("blocker")
                or (completed.stderr or "adapter no probó capacidades Pro")[-500:]
            ),
        }
    except Exception as exc:
        return {"ready": False, "detail": f"adapter inválido: {exc}"}


def _run(command: list[str], *, cwd: Optional[Path] = None) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "command failed")[-4000:])
    return completed.stdout


def _command_flag_value(command: Any, aliases: tuple[str, ...]) -> Optional[str]:
    if not isinstance(command, list):
        return None
    parts = [str(part) for part in command]
    for alias in aliases:
        try:
            index = parts.index(alias)
        except ValueError:
            continue
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _first_line(text: str) -> Optional[str]:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:300]
    return None


def _walk_values(value: Any, key: str):
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for nested in value.values():
            yield from _walk_values(nested, key)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_values(nested, key)


def _find_int(value: Any, *keys: str) -> Optional[int]:
    for key in keys:
        for candidate in _walk_values(value, key):
            try:
                return int(candidate)
            except (TypeError, ValueError):
                continue
    return None


def _find_string(value: Any, *keys: str) -> Optional[str]:
    for key in keys:
        for candidate in _walk_values(value, key):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None
