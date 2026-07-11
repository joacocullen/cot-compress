"""Re-export del núcleo de compresión compartido (canónico en cot-compress-system).

No reimplementamos las estrategias acá: la ciencia y el producto comparten EXACTAMENTE
la misma función c(·), de modo que el óptimo experimental se vuelve el default del proxy.

Requiere: pip install -e ../cot-compress-system
"""

try:
    from cotcompress.compression import (  # noqa: F401
        CompressionResult,
        CompressionSource,
        CompressionStrategy,
        REGISTRY,
        get_strategy,
        register,
    )
    from cotcompress.compression.base import TurnReasoning  # noqa: F401
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "Falta el núcleo compartido. Instalalo con:\n"
        "    pip install -e ../cot-compress-system"
    ) from e
