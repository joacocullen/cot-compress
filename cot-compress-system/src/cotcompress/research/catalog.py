"""Catálogo versionado de benchmarks, estrategias y presets de CoT-Compress Pro."""

from __future__ import annotations

from typing import Any


TOOL_SANDBOX_VALIDATED = [
    "add_contact_with_name_and_phone_number",
    "add_reminder_content_and_date_and_time",
    "add_reminder_content_and_date_and_time_multiple_user_turn",
    "add_reminder_content_and_weekday_delta_and_time",
    "cellular_off",
    "find_days_till_holiday",
    "find_days_till_holiday_insufficient_information",
    "find_days_till_holiday_wifi_off",
    "get_cellular",
    "get_wifi",
    "modify_contact_with_message_recency",
    "modify_reminder_with_recency_latest",
    "search_message_with_recency_latest",
    "search_reminder_with_recency_upcoming_insufficient_information",
    "send_message_with_contact_content_cellular_off_multiple_user_turn",
]

MTR_VALIDATED = [
    "mtr-information_query-BitCompare-easy-1",
    "mtr-information_query-BitQuery-easy-1",
    "mtr-information_query-CircleFinding-easy-1",
    "mtr-information_query-FindTheImpostors-easy-1",
    "mtr-information_query-GuessMax-easy-1",
    "mtr-information_query-LegendaryTree-easy-1",
    "mtr-information_query-ListQuery-easy-1",
    "mtr-information_query-MedianQuery-easy-1",
    "mtr-information_query-MinMax-easy-1",
    "mtr-information_query-Wordle-easy-1",
]


BENCHMARKS: dict[str, dict[str, Any]] = {
    "mtr_bench": {
        "id": "mtr_bench",
        "label": "MTR-Bench",
        "description": "Razonamiento multiturno interactivo con feedback del entorno.",
        "commit": "e9c06087b7fede99e9847eb11b1d78847ad500b0",
        "repo": "https://github.com/LittleCirc1e/mtr_bench",
        "license": None,
        "requires_docker": False,
        "memory_min_gb": 5,
        "presets": {
            "smoke": ["fixture-bitquery-1"],
            "validated": MTR_VALIDATED,
        },
    },
    "tool_sandbox_official": {
        "id": "tool_sandbox_official",
        "label": "ToolSandbox",
        "description": "Escenarios oficiales de Apple con herramientas y estado.",
        "commit": "165848b9a78cead7ca7fe7c89c688b58e6501219",
        "repo": "https://github.com/apple/ToolSandbox",
        "license": "Apple personal, non-exclusive software license",
        "requires_docker": False,
        "memory_min_gb": 5,
        "presets": {
            "smoke": ["cellular_off"],
            "validated": TOOL_SANDBOX_VALIDATED,
        },
    },
    "tau2_bench": {
        "id": "tau2_bench",
        "label": "τ²-bench",
        "description": "Benchmark agéntico de conversación, políticas y herramientas.",
        "commit": "d8e915f7f46b56af9b14d5d0544ccc9fd5d71009",
        "repo": "https://github.com/sierra-research/tau2-bench",
        "license": "Apache-2.0",
        "requires_docker": False,
        "memory_min_gb": 5,
        "presets": {
            "smoke": ["7"],
            "validated": ["7", "8", "12", "17", "22", "29", "30", "32", "33", "37", "39", "42"],
        },
    },
    "terminal_bench": {
        "id": "terminal_bench",
        "label": "Terminal-Bench",
        "description": "Tareas de terminal reales dentro de contenedores Docker.",
        "commit": "1a6ffa9674b571da0ed040c470cb40c4d85f9b9b",
        "repo": "https://github.com/laude-institute/terminal-bench",
        "license": "Apache-2.0",
        "requires_docker": True,
        "memory_min_gb": 8,
        "presets": {"smoke": ["hello-world"], "validated": ["hello-world"]},
    },
}


STRATEGIES = [
    {"id": "full_cot", "label": "Full CoT", "kind": "canonical", "default_selected": True},
    {"id": "structured", "label": "Estructurado", "kind": "canonical", "default_selected": False},
    {"id": "summary", "label": "Resumen", "kind": "canonical", "default_selected": True},
    {"id": "caveman", "label": "Caveman", "kind": "canonical", "default_selected": False},
    {"id": "answer_only", "label": "Solo respuesta", "kind": "canonical", "default_selected": True},
    {"id": "discard", "label": "Discard estricto", "kind": "canonical", "default_selected": False},
]


DEFAULT_MODEL_PROFILE_ID = "qwen3.6-35b-a3b-ud-q3-k-xl"

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    DEFAULT_MODEL_PROFILE_ID: {
        "id": DEFAULT_MODEL_PROFILE_ID,
        "label": "Qwen3.6-35B-A3B · UD-Q3_K_XL",
        "repository": "unsloth/Qwen3.6-35B-A3B-GGUF",
        "download_url": (
            "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/"
            "d671c14ca65dc18b36542f62fe3cac78d9e942ed/"
            "Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf"
        ),
        "filename": "Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf",
        "revision": "d671c14ca65dc18b36542f62fe3cac78d9e942ed",
        "expected_size_bytes": 16_845_511_648,
        "sha256": "a832b9689925f1bd335bbe985cdfb06c36bf2cf268f4f8f6eceafa3ceb515617",
        "context_size": 65536,
        "slots": 1,
        "quantization": "UD-Q3_K_XL",
        "architecture": "moe",
        "active_parameters_billions": 3,
        "speed_note": "Más rápido; ~3B activos por token.",
        "quality_note": "Fallback local validado; menor capacidad activa.",
        "recommended": False,
        "reasoning_format": "none",
        "chat_template": {
            "mode": "pinned",
            "filename": "qwen3_6_35b_preserve_thinking.jinja",
            "sha256": "36c9923d1e54b43471049b9ee2f9ac928e745caed72659e8847ea83ca7550dc6",
            "source_embedded_sha256": "55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c",
            "patches": ["preserve_thinking_tristate"],
        },
    },
    "qwen3.5-27b-claude-opus-q4-k-m": {
        "id": "qwen3.5-27b-claude-opus-q4-k-m",
        "label": "Qwen3.5-27B Claude Opus · Q4_K_M",
        "repository": "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF",
        "download_url": (
            "https://huggingface.co/"
            "Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF/resolve/"
            "1d55f2c176098b40d36222078d84d5cd77bad13f/"
            "Qwen3.5-27B.Q4_K_M.gguf"
        ),
        "filename": "Qwen3.5-27B.Q4_K_M.gguf",
        "revision": "1d55f2c176098b40d36222078d84d5cd77bad13f",
        "expected_size_bytes": 16_540_267_968,
        "sha256": "050c89b0ff28bd17f60a204bb4b4035fda04717dcdb9271ebb71dad0e822fc82",
        "context_size": 65536,
        "slots": 1,
        "quantization": "Q4_K_M",
        "architecture": "dense",
        "active_parameters_billions": 27,
        "speed_note": "Más lento: 27B activos por token.",
        "quality_note": "Recomendado para evaluar mayor calidad de razonamiento.",
        "recommended": True,
        "reasoning_format": "deepseek",
        "chat_template": {
            "mode": "pinned",
            "filename": "qwen3_5_27b_preserve_thinking.jinja",
            "sha256": "ac17c4ee9a6255d1db097e18c65140e10cbd3849a8fe7f71c5df7f1d4c9cf73c",
            "source_embedded_sha256": "0800c03b537cb0d60244f37ac6d717b06c42c4828a40853b1f9853791f9afdae",
            "patches": [
                "preserve_thinking_tristate",
                "enable_thinking_false_generation_prompt",
            ],
        },
    },
}

# Alias de compatibilidad para consumidores de la primera versión de la API.
MODEL_PROFILE = MODEL_PROFILES[DEFAULT_MODEL_PROFILE_ID]


def get_model_profile(profile_id: str | None = None) -> dict[str, Any]:
    """Devuelve un perfil validado sin aceptar metadatos controlados por el cliente."""

    selected = profile_id or DEFAULT_MODEL_PROFILE_ID
    try:
        return MODEL_PROFILES[selected]
    except KeyError as exc:
        raise ValueError(f"perfil de modelo desconocido: {selected}") from exc


def catalog_payload() -> dict[str, Any]:
    benchmarks = []
    for benchmark in BENCHMARKS.values():
        row = dict(benchmark)
        row["presets"] = [
            {
                "id": preset_id,
                "label": {"smoke": "Smoke", "validated": "Corte validado"}.get(
                    preset_id, preset_id.title()
                ),
                "task_ids": task_ids,
            }
            for preset_id, task_ids in benchmark["presets"].items()
        ]
        row["presets"].extend(
            [
                {
                    "id": "complete",
                    "label": "Completo",
                    "task_ids": [],
                    "dynamic": True,
                },
                {
                    "id": "sample",
                    "label": "Muestra N",
                    "task_ids": [],
                    "dynamic": True,
                },
            ]
        )
        benchmarks.append(row)
    return {
        "schema_version": 1,
        "protocol_version": "message_history_v3",
        "benchmarks": benchmarks,
        "strategies": STRATEGIES,
        "model_profiles": list(MODEL_PROFILES.values()),
        "default_model_profile_id": DEFAULT_MODEL_PROFILE_ID,
        "model_profile": MODEL_PROFILE,
        "run_states": [
            "queued",
            "preflight",
            "running",
            "pause_requested",
            "paused",
            "finalizing",
            "completed",
            "completed_with_errors",
            "cancelling",
            "cancelled",
            "failed",
        ],
    }
