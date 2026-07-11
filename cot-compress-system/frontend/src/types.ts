export type Role = 'user' | 'assistant'

export type AppPhase = 'idle' | 'generating' | 'compressing'

export type Strategy =
  | 'full_cot'
  | 'structured'
  | 'summary'
  | 'caveman'
  | 'answer_only'
  | 'discard'
  | 'custom'

export interface StrategyInfo {
  id: Strategy
  label: string
  description: string
}

// Estrategias visibles en el demo. `answer_only` sigue siendo parte del tipo y
// del núcleo compartido, pero no se ofrece en esta interfaz.
export const STRATEGIES: StrategyInfo[] = [
  { id: 'full_cot', label: 'CoT completo', description: 'Sin compresión: se preserva todo el razonamiento.' },
  {
    id: 'structured',
    label: 'Estructurado',
    description: 'JSON: plan, hechos derivados, supuestos, descartes, conclusión.',
  },
  { id: 'summary', label: 'Resumen', description: 'Resumen breve en prosa del razonamiento.' },
  { id: 'caveman', label: 'Caveman', description: 'Telegráfico: solo palabras clave, sin conectores.' },
  {
    id: 'discard',
    label: 'Descartar',
    description: 'Sin razonamiento interno; conserva el historial visible.',
  },
  { id: 'custom', label: 'Custom', description: 'Tu propia función de compresión en Python.' },
]

export const DEFAULT_CUSTOM_CODE = `def compress(reasoning: str) -> str:
    # llm_call agrega automáticamente el razonamiento actual.
    return llm_call("Traducí a inglés")
`

export const LEGACY_DEFAULT_CUSTOM_CODE = `def compress(reasoning: str) -> str:
    # Escribí tu propia estrategia de compresión.
    # Podés llamar a llm_call(prompt: str) -> str para usar el modelo activo.
    return reasoning[:200]
`

export function isVisibleStrategy(value: string | null): value is Strategy {
  return STRATEGIES.some((strategy) => strategy.id === value)
}

export interface CompressionResult {
  text: string
  ok: boolean
  fallback_reason?: string | null
  input_tokens?: number | null
  output_tokens?: number | null
}

export interface ChatMessage {
  role: Role
  content: string
  thinking?: string
  compressions?: Record<string, CompressionResult>
}

export interface ChatDoneEvent {
  type: 'done'
  thinking: string
  content: string
}

export type StreamEvent =
  | { type: 'thinking' | 'content'; delta?: string }
  | ChatDoneEvent
  | {
      type: 'error'
      code?: string
      message?: string
      retryable?: boolean
      partial?: boolean
    }
  | {
      type: 'compression'
      turn_index?: number
      strategy?: string
      text?: string
      ok?: boolean
      fallback_reason?: string | null
      input_tokens?: number | null
      output_tokens?: number | null
    }
