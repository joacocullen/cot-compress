export type CustomPresetEngine = 'local' | 'llm'
export type CustomPresetKind = 'Compresión' | 'Transformación'

export const CUSTOM_DRAFT_STORAGE_KEY = 'cotcompress:customDraft'

export interface CustomPreset {
  id: string
  label: string
  description: string
  engine: CustomPresetEngine
  kind: CustomPresetKind
  code: string
  recommended?: boolean
}

export const CUSTOM_STARTER_CODE = `def compress(reasoning: str) -> str:
    # Escribí tu propia transformación.
    return reasoning
`

export const CUSTOM_PRESETS: CustomPreset[] = [
  {
    id: 'english',
    label: 'Traducir a inglés',
    description: 'Traduce únicamente la memoria interna y conserva su significado.',
    engine: 'llm',
    kind: 'Transformación',
    code: `def compress(reasoning: str) -> str:
    # llm_call agrega automáticamente el razonamiento actual.
    return llm_call("Traducí a inglés")
`,
  },
  {
    id: 'future_memory',
    label: 'Memoria para próximos turnos',
    description: 'Guarda sólo decisiones, restricciones y datos que probablemente sirvan después.',
    engine: 'llm',
    kind: 'Compresión',
    recommended: true,
    code: `def compress(reasoning: str) -> str:
    return llm_call(
        "Anotá únicamente lo que probablemente sea útil en turnos futuros: "
        "decisiones, objetivos, restricciones, nombres, números, pendientes y "
        "hechos descubiertos. Omití pasos ya consumidos, estilo y redundancias. "
        "Devolvé notas breves, sin explicar qué hiciste."
    )
`,
  },
  {
    id: 'barra_brava',
    label: 'Canción barrabrava',
    description: 'Convierte el CoT en una canción corta, conservando decisiones, nombres y números.',
    engine: 'llm',
    kind: 'Transformación',
    code: `def compress(reasoning: str) -> str:
    return llm_call(
        "Reescribí como una canción de barrabrava de máximo 6 versos. "
        "Conservá decisiones, nombres, números y conclusiones."
    )
`,
  },
  {
    id: 'haiku',
    label: 'Haiku de memoria',
    description: 'Resume el razonamiento en tres líneas breves sin perder la decisión central.',
    engine: 'llm',
    kind: 'Compresión',
    code: `def compress(reasoning: str) -> str:
    return llm_call(
        "Condensá el razonamiento en un haiku de exactamente 3 líneas. "
        "Preservá la decisión central y cualquier número importante."
    )
`,
  },
  {
    id: 'tweet_140',
    label: 'Tweet de 140 palabras',
    description: 'Condensa el CoT en un texto directo de hasta 140 palabras.',
    engine: 'llm',
    kind: 'Compresión',
    code: `def compress(reasoning: str) -> str:
    return llm_call(
        "Condensá el razonamiento en un tweet de máximo 140 palabras. "
        "Conservá decisiones, nombres, números y restricciones importantes."
    )
`,
  },
  {
    id: 'morse',
    label: 'Código Morse',
    description: 'Codificación determinística e inmediata; normalmente aumenta la cantidad de tokens.',
    engine: 'local',
    kind: 'Transformación',
    code: `def compress(reasoning: str) -> str:
    return morse_encode(reasoning)
`,
  },
  {
    id: 'random_half',
    label: '50% pseudoaleatorio',
    description: 'Conserva la mitad de las palabras con una selección reproducible.',
    engine: 'local',
    kind: 'Compresión',
    code: `def compress(reasoning: str) -> str:
    return sample_words(reasoning, ratio=0.5, seed=reasoning)
`,
  },
  {
    id: 'every_third',
    label: 'Una de cada tres',
    description: 'Conserva las palabras 1, 4, 7… respetando el orden original.',
    engine: 'local',
    kind: 'Compresión',
    code: `def compress(reasoning: str) -> str:
    words = reasoning.split()
    return " ".join(words[::3])
`,
  },
]

export function findCustomPreset(code: string): CustomPreset | undefined {
  return CUSTOM_PRESETS.find((preset) => preset.code === code)
}

export function rememberCustomDraft(code: string) {
  if (!findCustomPreset(code)) {
    localStorage.setItem(CUSTOM_DRAFT_STORAGE_KEY, code)
  }
}
