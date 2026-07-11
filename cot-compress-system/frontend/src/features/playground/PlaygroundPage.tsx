import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { ChatInput } from '../../components/ChatInput'
import { ChatWindow } from '../../components/ChatWindow'
import { Sidebar } from '../../components/Sidebar'
import { streamChat } from '../../lib/chatStream'
import { compressTurn } from '../../lib/compressTurn'
import {
  DEFAULT_CUSTOM_CODE,
  LEGACY_DEFAULT_CUSTOM_CODE,
  isVisibleStrategy,
} from '../../types'
import type { AppPhase, ChatMessage, CompressionResult, Strategy } from '../../types'
import { researchApi } from '../research/api'
import { researchKeys } from '../research/queryKeys'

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
  if (stored === null || stored === LEGACY_DEFAULT_CUSTOM_CODE || stored === LEGACY_RETURN_ONLY) {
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

export function PlaygroundPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [strategy, setStrategy] = useState<Strategy>(loadStrategy)
  const [phase, setPhase] = useState<AppPhase>('idle')
  const [customCode, setCustomCode] = useState<string>(loadCustomCode)
  const strategyRef = useRef(strategy)
  const customCodeRef = useRef(customCode)
  const phaseRef = useRef<AppPhase>('idle')
  const sendAllowedRef = useRef(false)
  const runtime = useQuery({
    queryKey: researchKeys.runtime(),
    queryFn: researchApi.runtime,
    refetchInterval: 3_000,
    refetchOnWindowFocus: true,
    retry: false,
  })
  const runs = useQuery({
    queryKey: researchKeys.runs(),
    queryFn: researchApi.runs,
    refetchInterval: 3_000,
    refetchOnWindowFocus: true,
    retry: false,
  })
  const activeRun = (runs.data ?? []).find((run) =>
    ['queued', 'preflight', 'running', 'pause_requested', 'finalizing', 'cancelling'].includes(run.state),
  )
  const modelBusy = Boolean(activeRun)
  const runtimeReady = runtime.isSuccess && runtime.data.status === 'ready'
  const sendAllowed = phase === 'idle' && runtimeReady && runs.isSuccess && !modelBusy
  sendAllowedRef.current = sendAllowed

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
      compressions: { ...(message.compressions ?? {}), [strategyId]: result },
    }))
  }

  function handleStrategyChange(nextStrategy: Strategy) {
    strategyRef.current = nextStrategy
    setStrategy(nextStrategy)
  }

  function handleCustomCodeChange(code: string) {
    customCodeRef.current = code
    setCustomCode(code)
    setMessages((previous) => previous.map((message) => {
      if (!message.compressions?.custom) return message
      const compressions = { ...message.compressions }
      delete compressions.custom
      return {
        ...message,
        compressions: Object.keys(compressions).length > 0 ? compressions : undefined,
      }
    }))
  }

  async function compressLatestTurn(index: number, thinking: string, content: string) {
    changePhase('compressing')
    let target = currentTarget()

    for (;;) {
      const key = targetKey(target)
      let result: CompressionResult
      try {
        result = await compressTurn(target.strategy, thinking, content, target.customCode)
      } catch (error) {
        result = failedCompression(error, thinking)
      }

      const latestTarget = currentTarget()
      const latestKey = targetKey(latestTarget)
      const resultIsCurrent = target.strategy !== 'custom' || target.customCode === customCodeRef.current
      if (resultIsCurrent) cacheCompression(index, target.strategy, result)
      if (resultIsCurrent && latestKey === key) return
      target = latestTarget
    }
  }

  async function handleSend(text: string) {
    if (phaseRef.current !== 'idle' || !sendAllowedRef.current) return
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
            const current = event.strategy !== 'custom' || generationCustomCode === customCodeRef.current
            if (index !== undefined && event.strategy && current) {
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
        content: message.content
          ? `${message.content}\n\nGeneración interrumpida: ${reason}`
          : `Error: ${reason}`,
      }))
    } finally {
      changePhase('idle')
    }
  }

  const activeIndex = phase === 'idle' ? null : messages.length - 1

  return (
    <div className="playground-page">
      <Sidebar
        strategy={strategy}
        onChange={handleStrategyChange}
        customCode={customCode}
        onCustomCodeChange={handleCustomCodeChange}
      />
      <div className="playground-main">
        <header className="playground-header">
          <div>
            <p className="eyebrow">Sandbox de estrategias</p>
            <h1>Playground</h1>
          </div>
          <p className="app-subtitle">Chat local · razonamiento y compresión en vivo</p>
        </header>
        <PlaygroundAvailabilityBanner
          activeRunId={activeRun?.id}
          runtimePending={runtime.isPending}
          runtimeError={runtime.isError}
          runtimeStatus={runtime.data?.status}
          runtimeMessage={runtime.data?.message}
          runsPending={runs.isPending}
          runsError={runs.isError}
        />
        <ChatWindow
          messages={messages}
          activeIndex={activeIndex}
          activeStrategy={strategy}
          phase={phase}
        />
        <ChatInput
          inputDisabled={phase === 'generating'}
          sendDisabled={!sendAllowed}
          phase={phase}
          onSend={handleSend}
        />
      </div>
    </div>
  )
}

function PlaygroundAvailabilityBanner({
  activeRunId,
  runtimePending,
  runtimeError,
  runtimeStatus,
  runtimeMessage,
  runsPending,
  runsError,
}: {
  activeRunId?: string
  runtimePending: boolean
  runtimeError: boolean
  runtimeStatus?: string
  runtimeMessage?: string | null
  runsPending: boolean
  runsError: boolean
}) {
  if (activeRunId) {
    return (
      <div className="playground-lease-banner" role="status" aria-live="polite">
        <span>Modelo reservado por una corrida. Podés preparar el próximo mensaje; Enviar se habilita cuando termine o quede en pausa.</span>
        <Link to={`/runs/${activeRunId}/monitor`}>Ver monitor</Link>
      </div>
    )
  }
  if (runtimePending) {
    return <div className="playground-lease-banner" role="status" aria-live="polite">Comprobando disponibilidad del modelo…</div>
  }
  if (runtimeError) {
    return (
      <div className="playground-lease-banner" role="status" aria-live="polite">
        <span>No pudimos consultar el runtime. Por seguridad, Enviar queda bloqueado.</span>
        <Link to="/setup">Revisar Entorno</Link>
      </div>
    )
  }
  if (runtimeStatus !== 'ready') {
    const copy = runtimeStatus === 'starting'
      ? 'llama.cpp se está iniciando. Podés escribir; Enviar se habilita cuando quede listo.'
      : runtimeStatus === 'stopping'
        ? 'llama.cpp se está deteniendo. Podés escribir mientras esperás.'
        : runtimeStatus === 'error'
          ? `El runtime falló${runtimeMessage ? `: ${runtimeMessage}` : '.'}`
          : 'El modelo está detenido. Podés escribir ahora; iniciá llama.cpp desde Entorno para enviar.'
    return (
      <div className="playground-lease-banner" role="status" aria-live="polite">
        <span>{copy}</span>
        <Link to="/setup">Ir a Entorno</Link>
      </div>
    )
  }
  if (runsPending) {
    return <div className="playground-lease-banner" role="status" aria-live="polite">Comprobando si el modelo está reservado…</div>
  }
  if (runsError) {
    return (
      <div className="playground-lease-banner" role="status" aria-live="polite">
        <span>No pudimos confirmar si hay una corrida activa. Por seguridad, Enviar queda bloqueado.</span>
        <Link to="/experiments">Revisar corridas</Link>
      </div>
    )
  }
  return null
}
