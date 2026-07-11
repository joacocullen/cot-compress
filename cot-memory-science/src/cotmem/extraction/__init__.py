"""Re-export del extractor de CoT compartido (canónico en cot-compress-system)."""

try:
    from cotcompress.extraction import extract, ExtractionResult  # noqa: F401
except ModuleNotFoundError as e:  # pragma: no cover
    raise ModuleNotFoundError(
        "Falta el núcleo compartido. Instalalo con:\n"
        "    pip install -e ../cot-compress-system"
    ) from e
