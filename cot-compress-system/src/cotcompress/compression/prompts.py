"""Prompts para las estrategias de compresión basadas en LLM (source=self/external).

Se mantienen acá, separados de la lógica, para poder versionarlos y citarlos en
el paper. Todos piden comprimir SOLO el razonamiento (CoT), nunca la respuesta
final, que siempre se conserva aparte.
"""

from __future__ import annotations

# Campos del estado estructurado (también la unidad de la "Descomposición" del paper).
STRUCTURED_FIELDS = ("plan", "hechos_derivados", "supuestos", "descartes", "conclusion")

STRUCTURED_PROMPT = """\
Sos un compresor de razonamiento. Te paso el razonamiento intermedio (CoT) de un
turno. Devolvé SOLO un objeto JSON válido con estos campos exactos:
  - "plan": lista de pasos del plan a seguir (strings cortos)
  - "hechos_derivados": lista de hechos/valores ya derivados que sirven después
  - "supuestos": lista de supuestos que se hicieron
  - "descartes": lista de caminos descartados (para no repetirlos)
  - "conclusion": string con la conclusión parcial del razonamiento
No incluyas la respuesta final, ni texto fuera del JSON, ni markdown.
Conservá literalmente las etiquetas [R1], [R2], etc. junto con sus valores.

RAZONAMIENTO:
{cot}

JSON:"""

SUMMARY_PROMPT = """\
Resumí el siguiente razonamiento intermedio (CoT) en prosa breve y fiel, en a lo
sumo {budget} palabras. Conservá los hechos y valores reutilizables; omití pasos
exploratorios o redundantes. No agregues la respuesta final. Devolvé solo el
resumen, sin preámbulo. Conservá literalmente las etiquetas [R1], [R2], etc.
junto con sus valores.

RAZONAMIENTO:
{cot}

RESUMEN:"""

CAVEMAN_PROMPT = """\
Transformá exclusivamente el razonamiento delimitado abajo en notas telegráficas
muy breves. Conservá solamente hechos, valores, operaciones y decisiones que
sirvan en turnos futuros. Usá una idea por línea, idealmente de 2 a 8 palabras,
sin oraciones completas.

Contrato obligatorio de salida:
- devolvé únicamente las notas transformadas;
- no expliques la tarea ni describas tu proceso;
- no agregues encabezados, preámbulos, comentarios ni una respuesta final;
- no uses frases como "pensamiento interno", "borrador" o "generando respuesta";
- no inventes información ni etiquetas;
- si aparece literalmente una etiqueta [R1], [R2], etc. en el input, conservala;
  de lo contrario no generes etiquetas con ese formato.

Ejemplo:
Input: Debo sumar 4 + 3. El resultado es 7 y debo conservarlo para responder.
Output:
sumar 4 + 3
resultado 7

<reasoning>
{cot}
</reasoning>

Output:"""
