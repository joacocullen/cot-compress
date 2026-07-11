"""Contratos HTTP y worker del research control plane."""

from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .catalog import DEFAULT_MODEL_PROFILE_ID, MODEL_PROFILES, get_model_profile


class RunState(str, Enum):
    QUEUED = "queued"
    PREFLIGHT = "preflight"
    RUNNING = "running"
    PAUSE_REQUESTED = "pause_requested"
    PAUSED = "paused"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    COMPLETED_WITH_ERRORS = "completed_with_errors"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    FAILED = "failed"


TERMINAL_RUN_STATES = {
    RunState.COMPLETED.value,
    RunState.COMPLETED_WITH_ERRORS.value,
    RunState.CANCELLED.value,
    RunState.FAILED.value,
}


class CellState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    TRUNCATED = "truncated"
    ERROR = "error"
    INVALID = "invalid"
    CANCELLED = "cancelled"


class StrategySpec(BaseModel):
    id: str
    label: Optional[str] = None
    kind: Literal["canonical", "custom"] = "canonical"
    code: Optional[str] = None
    timeout_seconds: int = Field(default=180, ge=1, le=600)
    source: Literal["self", "rule", "external"] = "self"
    preset: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.:-]{0,79}", value):
            raise ValueError("id de estrategia inválido")
        return value

    @model_validator(mode="after")
    def custom_has_code(self):
        if self.kind == "custom" and not (self.code or "").strip():
            raise ValueError("una estrategia custom requiere code")
        if self.kind == "canonical" and self.id not in {
            "full_cot",
            "structured",
            "summary",
            "caveman",
            "answer_only",
            "discard",
        }:
            raise ValueError(f"estrategia canónica desconocida: {self.id}")
        return self

    @property
    def digest(self) -> str:
        payload = self.model_dump(mode="json", exclude_none=True)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
        ).hexdigest()


class BenchmarkSelection(BaseModel):
    id: Literal["mtr_bench", "tool_sandbox_official", "tau2_bench", "terminal_bench"]
    preset: Literal["smoke", "validated", "complete", "manual", "sample"] = "smoke"
    task_ids: list[str] = Field(default_factory=list)
    n_tasks: Optional[int] = Field(default=None, ge=1, le=10000)
    sample_seed: int = 0
    params: dict[str, Any] = Field(default_factory=dict)


class GenerationConfig(BaseModel):
    max_tokens: int = Field(default=1536, ge=1, le=65536)
    max_turns: int = Field(default=30, ge=1, le=1000)
    temperature: float = Field(default=0.6, ge=0, le=2)
    context_tokens: int = Field(default=65536, ge=4096, le=65536)
    compression_timeout_seconds: int = Field(default=180, ge=1, le=600)


class PricingConfig(BaseModel):
    label: str = Field(default="Perfil configurable", min_length=1, max_length=120)
    currency: Literal["USD"] = "USD"
    input_per_million: float = Field(default=0, ge=0)
    output_per_million: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def has_a_rate(self):
        if self.input_per_million == 0 and self.output_per_million == 0:
            raise ValueError("el perfil de precios requiere al menos una tarifa positiva")
        return self


class ExperimentConfig(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    hypothesis: str = Field(default="", max_length=4000)
    notes: str = Field(default="", max_length=12000)
    baseline: str = "answer_only"
    seeds: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=50)
    benchmarks: list[BenchmarkSelection] = Field(min_length=1, max_length=4)
    strategies: list[StrategySpec] = Field(min_length=2, max_length=24)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    pricing: Optional[PricingConfig] = None
    execution_mode: Literal["fake", "real"] = "fake"
    protocol: Literal["message_history_v3"] = "message_history_v3"

    @model_validator(mode="after")
    def consistent(self):
        strategy_ids = [item.id for item in self.strategies]
        if len(strategy_ids) != len(set(strategy_ids)):
            raise ValueError("los ids de estrategia deben ser únicos")
        if self.baseline not in strategy_ids:
            raise ValueError("baseline debe ser una estrategia seleccionada")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("los seeds deben ser únicos")
        benchmark_ids = [item.id for item in self.benchmarks]
        if len(benchmark_ids) != len(set(benchmark_ids)):
            raise ValueError("cada benchmark se selecciona una sola vez")
        return self


class ExperimentPatch(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    hypothesis: Optional[str] = Field(default=None, max_length=4000)
    notes: Optional[str] = Field(default=None, max_length=12000)
    baseline: Optional[str] = None
    seeds: Optional[list[int]] = None
    benchmarks: Optional[list[BenchmarkSelection]] = None
    strategies: Optional[list[StrategySpec]] = None
    generation: Optional[GenerationConfig] = None
    pricing: Optional[PricingConfig] = None
    execution_mode: Optional[Literal["fake", "real"]] = None


class ValidationIssue(BaseModel):
    level: Literal["blocker", "warning", "info"]
    code: str
    message: str
    benchmark: Optional[str] = None


class ValidationResult(BaseModel):
    valid: bool
    total_cells: int
    task_count: int
    issues: list[ValidationIssue] = Field(default_factory=list)
    expanded_tasks: dict[str, list[str]] = Field(default_factory=dict)
    estimated_seconds: Optional[float] = None
    estimated_disk_bytes: Optional[int] = None


class ModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: Optional[str] = None
    url: Optional[str] = None
    filename: Optional[str] = None

    @model_validator(mode="after")
    def resolve_registry_profile(self):
        if self.profile_id is not None:
            profile = get_model_profile(self.profile_id)
            if self.url is not None and self.url != profile["download_url"]:
                raise ValueError("url no coincide con el artifact fijado del perfil")
            if self.filename is not None and self.filename != profile["filename"]:
                raise ValueError("filename no coincide con el artifact fijado del perfil")
        elif self.url is None and self.filename is None:
            profile = get_model_profile(DEFAULT_MODEL_PROFILE_ID)
        elif self.url is not None and self.filename is not None:
            profile = next(
                (
                    item
                    for item in MODEL_PROFILES.values()
                    if item["download_url"] == self.url and item["filename"] == self.filename
                ),
                None,
            )
            if profile is None:
                raise ValueError("url/filename legacy no coinciden con un perfil validado")
        else:
            raise ValueError("el request legacy requiere url y filename juntos")
        self.profile_id = profile["id"]
        self.url = profile["download_url"]
        self.filename = profile["filename"]
        return self


class ImportRequest(BaseModel):
    path: str
    label: Optional[str] = None
    benchmark: Optional[str] = None
    model: Optional[str] = None
    provenance: dict[str, Any] = Field(default_factory=dict)


class RuntimeStartRequest(BaseModel):
    model_path: Optional[str] = None
    profile_id: Optional[str] = None
    attach_if_compatible: bool = True

    @field_validator("profile_id")
    @classmethod
    def known_profile(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            get_model_profile(value)
        return value


class BrokerChatRequest(BaseModel):
    run_id: Optional[str] = None
    cell_id: Optional[str] = None
    group_id: Optional[str] = None
    turn_index: int = Field(default=0, ge=0)
    actor: Literal["agent", "compressor", "user_sim", "judge", "report", "playground"] = "agent"
    strategy_id: Optional[str] = None
    messages: list[dict[str, Any]] = Field(min_length=1)
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[dict[str, Any]] = None
    seed: Optional[int] = None
    temperature: float = Field(default=0.6, ge=0, le=2)
    max_tokens: int = Field(default=1536, ge=1, le=65536)
    think: bool = True
    freeze_first_turn: bool = True


class CellSpec(BaseModel):
    schema_version: int = 2
    run_id: str
    cell_id: str
    group_id: str
    ordinal: int
    benchmark: str
    task_id: str
    strategy: StrategySpec
    seed: int
    generation: GenerationConfig
    execution_mode: Literal["fake", "real"]
    artifact_dir: str


class EventEnvelope(BaseModel):
    id: Optional[int] = None
    type: str
    run_id: Optional[str] = None
    cell_id: Optional[str] = None
    timestamp: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RunActionResult(BaseModel):
    run_id: str
    state: str
    accepted: bool = True
    message: str = ""
