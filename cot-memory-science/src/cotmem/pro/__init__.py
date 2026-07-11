"""Scientific control-plane contracts for CoT-Compress Pro.

This package is intentionally separate from :mod:`cotmem.agentic` and the
historical sweep runners.  Pro records are protocol-v2 artifacts; legacy rows
remain readable by their original modules but are never silently promoted to
scientific evidence.
"""

from .catalog import (
    BENCHMARK_CATALOG,
    STRATEGY_CATALOG,
    build_cells,
    compare_manifests,
    get_catalog,
    materialize_preset,
)
from .metrics import aggregate_pro_metrics
from .schema import (
    MESSAGE_HISTORY_PROTOCOL,
    PROTOCOL_VERSION,
    CellResult,
    ExperimentCell,
    ExperimentManifest,
    FidelityCheck,
    ModelCallStat,
    WorkerEvent,
)

__all__ = [
    "BENCHMARK_CATALOG",
    "STRATEGY_CATALOG",
    "MESSAGE_HISTORY_PROTOCOL",
    "PROTOCOL_VERSION",
    "CellResult",
    "ExperimentCell",
    "ExperimentManifest",
    "FidelityCheck",
    "ModelCallStat",
    "WorkerEvent",
    "aggregate_pro_metrics",
    "build_cells",
    "compare_manifests",
    "get_catalog",
    "materialize_preset",
]
