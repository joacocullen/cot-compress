"""Extracción de CoT: separar razonamiento de respuesta. NÚCLEO COMPARTIDO.

Punto delicado del proyecto. Cómo viene el razonamiento depende del proveedor:

  - Modelos de pesos abiertos vía vLLM (Qwen / DeepSeek-R1-distill): el CoT viene
    embebido entre etiquetas <think>...</think> en el texto. Es el caso que
    controlamos y la razón por la que el paper usa estos modelos.
  - APIs cerradas (OpenAI o-series, Anthropic): el razonamiento crudo NO se
    expone (solo summaries o reasoning tokens opacos). El extractor degrada a
    "answer_only" y lo marca en meta. Ver complicaciones en el README.
"""

from .extractor import extract, ExtractionResult

__all__ = ["extract", "ExtractionResult"]
