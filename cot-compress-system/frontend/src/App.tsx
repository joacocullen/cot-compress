import { useEffect, useRef, useState } from 'react'
import { ChatInput } from './components/ChatInput'
import { ChatWindow } from './components/ChatWindow'
import { Sidebar } from './components/Sidebar'
import { streamChat } from './lib/chatStream'
import { compressTurn } from './lib/compressTurn'
import {
  DEFAULT_CUSTOM_CODE,
  LEGACY_DEFAULT_CUSTOM_CODE,
  isVisibleStrategy,
} from './types'
import type { AppPhase, ChatMessage, CompressionResult, Strategy } from './types'

const CUSTOM_CODE_STORAGE_KEY = 'cotcompress:customCode'
const STRATEGY_STORAGE_KEY = 'cotcompress:strategy'
const LEGACY_RETURN_ONLY = 'return reasoning[:200]'

interface CompressionTarget {
  strategy: Strategy
  customCode: string
}

function assistantIndices(messages: ChatMessage[]): number[] {
  return messages.reduce<number[]>((indices, message, index) => {
    if (message.role === 'assistant') indices.push(index)
    return indices
  }, [])
}

function loadStrategy(): Strategy {
  const stored = localStorage.getItem(STRATEGY_STORAGE_KEY)
  return isVisibleStrategy(stored) ? stored : 'full_cot'
}

function loadCustomCode(): string {
  const stored = localStorage.getItem(CUSTOM_CODE_STORAGE_KEY)
  if (
    stored === null ||
    stored === LEGACY_DEFAULT_CUSTOM_CODE ||
    stored === LEGACY_RETURN_ONLY
  ) {
    return DEFAULT_CUSTOM_CODE
  }
  return stored
}

function approximateTokens(text: string): number {
  return text ? Math.max(1, Math.ceil(text.length / 4)) : 0
}

function failedCompression(error: unknown, thinking: string): CompressionResult {
  const reason = error instanceof Error ? error.message : String(error)
  const tokens = approximateTokens(thinking)
  return {
    text: thinking,
    ok: false,
    fallback_reason: reason,
    input_tokens: tokens,
    output_tokens: tokens,
  }
}

function targetKey({ strategy, customCode }: CompressionTarget): string {
  return strategy === 'custom' ? `${strategy}:${customCode}` : strategy
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [strategy, setStrategy] = useState<Strategy>(loadStrategy)
  const [phase, setPhase] = useState<AppPhase>('idle')
  const [customCode, setCustomCode] = useState<string>(loadCustomCode)
  const strategyRef = useRef(strategy)
  const customCodeRef = useRef(customCode)
  const phaseRef = useRef<AppPhase>('idle')

  useEffect(() => {
    localStorage.setItem(CUSTOM_CODE_STORAGE_KEY, customCode)
  }, [customCode])

  useEffect(() => {
    localStorage.setItem(STRATEGY_STORAGE_KEY, strategy)
  }, [strategy])

  function changePhase(nextPhase: AppPhase) {
    phaseRef.current = nextPhase
    setPhase(nextPhase)
  }

  function currentTarget(): CompressionTarget {
    return { strategy: strategyRef.current, customCode: customCodeRef.current }
  }

  function updateMessageAt(index: number, update: (message: ChatMessage) => ChatMessage) {
    setMessages((previous) => {
      if (!previous[index]) return previous
      const updated = [...previous]
      updated[index] = update(updated[index])
      return updated
    })
  }

  function cacheCompression(index: number, strategyId: string, result: CompressionResult) {
    updateMessageAt(index, (message) => ({
      ...message,
      compressions: {
        ...(message.compressions ?? {}),
        [strategyId]: result,
      },
    }))
  }

  function handleStrategyChange(nextStrategy: Strategy) {
    strategyRef.current = nextStrategy
    setStrategy(nextStrategy)
  }

  function handleCustomCodeChange(code: string) {
    customCodeRef.current = code
    setCustomCode(code)
    setMessages((previous) =>
      previous.map((message) => {
        if (!message.compressions?.custom) return message
        const compressions = { ...message.compressions }
        delete compressions.custom
        return {
          ...message,
          compressions: Object.keys(compressions).length > 0 ? compressions : undefined,
        }
      }),
    )
  }

  async function compressLatestTurn(index: number, thinking: string, content: string) {
    changePhase('compressing')
    let target = currentTarget()

    for (;;) {
      const key = targetKey(target)
      let result: CompressionResult
      try {
        result = await compressTurn(
          target.strategy,
          thinking,
          content,
          target.customCode,
        )
      } catch (error) {
        result = failedCompression(error, thinking)
      }

      const latestTarget = currentTarget()
      const latestKey = targetKey(latestTarget)
      // Si el editor cambió mientras corría un custom, ese resultado ya no
      // representa el código vigente y no debe volver a poblar el cache ni
      // contar como una compresión completada.
      const resultIsCurrent =
        target.strategy !== 'custom' || target.customCode === customCodeRef.current
      if (resultIsCurrent) cacheCompression(index, target.strategy, result)
      if (resultIsCurrent && latestKey === key) return
      target = latestTarget
    }
  }

  async function handleSend(text: string) {
    if (phaseRef.current !== 'idle') return

    // `turn_index` de los eventos históricos cuenta solamente mensajes del
    // asistente; guardamos el mapeo antes de agregar el turno nuevo.
    const priorAssistantIndices = assistantIndices(messages)
    const history: ChatMessage[] = [...messages, { role: 'user', content: text }]
    const assistantIndex = history.length
    const generationStrategy = strategyRef.current
    const generationCustomCode = customCodeRef.current

    setMessages([...history, { role: 'assistant', content: '', thinking: '' }])
    changePhase('generating')

    try {
      const done = await streamChat(
        history,
        generationStrategy,
        (event) => {
          if (event.type === 'compression') {
            const index = priorAssistantIndices[event.turn_index ?? -1]
            const customResultIsCurrent =
              event.strategy !== 'custom' || generationCustomCode === customCodeRef.current
            if (index !== undefined && event.strategy && customResultIsCurrent) {
              cacheCompression(index, event.strategy, {
                text: event.text ?? '',
                ok: event.ok ?? true,
                fallback_reason: event.fallback_reason,
                input_tokens: event.input_tokens,
                output_tokens: event.output_tokens,
              })
            }
          } else if (event.type === 'thinking') {
            updateMessageAt(assistantIndex, (message) => ({
              ...message,
              thinking: (message.thinking ?? '') + (event.delta ?? ''),
            }))
          } else if (event.type === 'content') {
            updateMessageAt(assistantIndex, (message) => ({
              ...message,
              content: message.content + (event.delta ?? ''),
            }))
          } else if (event.type === 'done') {
            updateMessageAt(assistantIndex, (message) => ({
              ...message,
              thinking: event.thinking,
              content: event.content,
            }))
          }
        },
        undefined,
        generationCustomCode,
      )

      // El `done` completo es la fuente final para la compresión; la
      // respuesta ya queda visible mientras corre el postproceso.
      updateMessageAt(assistantIndex, (message) => ({
        ...message,
        thinking: done.thinking,
        content: done.content,
      }))
      await compressLatestTurn(assistantIndex, done.thinking, done.content)
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error)
      updateMessageAt(assistantIndex, (message) => ({
        ...message,
        content: message.content || `Error: ${reason}`,
      }))
    } finally {
      changePhase('idle')
    }
  }

  const activeIndex = phase === 'idle' ? null : messages.length - 1

  return (
    <div className="app">
      <Sidebar
        strategy={strategy}
        onChange={handleStrategyChange}
        customCode={customCode}
        onCustomCodeChange={handleCustomCodeChange}
      />
      <div className="app-main">
        <header className="app-header">
          <h1>CoT-Compress</h1>
          <p className="app-subtitle">Chat local · razonamiento y compresión en vivo</p>
        </header>
        <ChatWindow
          messages={messages}
          activeIndex={activeIndex}
          activeStrategy={strategy}
          phase={phase}
        />
        <ChatInput
          inputDisabled={phase === 'generating'}
          sendDisabled={phase !== 'idle'}
          phase={phase}
          onSend={handleSend}
        />
      </div>
    </div>
  )
}

export default App
