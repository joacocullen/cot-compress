import { useEffect, useMemo, useState } from 'react'
import { STRATEGIES } from '../types'
import type { AppPhase, CompressionResult, Strategy } from '../types'

interface ThinkingBlockProps {
  thinking: string
  phase: AppPhase
  compressions?: Record<string, CompressionResult>
  activeStrategy: Strategy
}

type Tab = 'original' | Strategy

export function ThinkingBlock({
  thinking,
  phase,
  compressions,
  activeStrategy,
}: ThinkingBlockProps) {
  const [expanded, setExpanded] = useState(true)
  const [tab, setTab] = useState<Tab>('original')
  const isBusy = phase !== 'idle'

  const availableTabs = useMemo(
    () => STRATEGIES.filter((strategy) => compressions?.[strategy.id]),
    [compressions],
  )

  // La pestaña sigue al selector: muestra el resultado activo cuando existe y
  // vuelve al original cuando esa estrategia todavía no fue calculada.
  useEffect(() => {
    if (compressions?.[activeStrategy]) {
      setTab(activeStrategy)
      setExpanded(true)
    } else {
      setTab('original')
    }
  }, [activeStrategy, compressions])

  if (!thinking && !isBusy && !compressions) return null

  const active = tab !== 'original' ? compressions?.[tab] : undefined
  const status =
    phase === 'generating'
      ? 'Pensando…'
      : phase === 'compressing'
        ? 'Comprimiendo…'
        : 'Razonamiento'

  return (
    <div className="thinking-block" data-busy={isBusy}>
      <div className="thinking-header">
        <button
          type="button"
          className="thinking-toggle"
          onClick={() => setExpanded((current) => !current)}
          aria-expanded={expanded}
        >
          <span className="thinking-caret" data-open={expanded} aria-hidden="true">
            ▸
          </span>
          <span aria-live="polite">{status}</span>
          {isBusy && <span className="thinking-pulse" aria-hidden="true" />}
        </button>
        {availableTabs.length > 0 && (
          <div className="thinking-tabs" role="tablist" aria-label="Versiones del razonamiento">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'original'}
              className="thinking-tab"
              onClick={() => setTab('original')}
            >
              Original
            </button>
            {availableTabs.map((strategy) => (
              <button
                key={strategy.id}
                type="button"
                role="tab"
                aria-selected={tab === strategy.id}
                className="thinking-tab"
                onClick={() => setTab(strategy.id)}
              >
                {strategy.label}
              </button>
            ))}
          </div>
        )}
      </div>
      {expanded && !active && <pre className="thinking-body">{thinking}</pre>}
      {expanded && active && (
        <CompressedView strategy={tab as Strategy} result={active} original={thinking} />
      )}
    </div>
  )
}

function approximateTokens(text: string): number {
  return text ? Math.max(1, Math.ceil(text.length / 4)) : 0
}

function tokenDelta(before: number, after: number): string {
  if (before === after) return '0% de cambio'
  const percentage = Math.max(1, Math.round((Math.abs(after - before) / Math.max(1, before)) * 100))
  return after < before ? `${percentage}% menos` : `${percentage}% más`
}

function CompressedView({
  strategy,
  result,
  original,
}: {
  strategy: Strategy
  result: CompressionResult
  original: string
}) {
  const before = result.input_tokens ?? approximateTokens(original)
  const after = result.output_tokens ?? approximateTokens(result.text)
  const failedText = result.text || original

  return (
    <>
      {!result.ok ? (
        <pre className="thinking-body">{failedText || '(vacío)'}</pre>
      ) : strategy === 'discard' ? (
        <p className="thinking-note">Descartado — el modelo no ve este razonamiento.</p>
      ) : strategy === 'full_cot' ? (
        <>
          <pre className="thinking-body">{result.text || original || '(vacío)'}</pre>
          <p className="thinking-note">Sin cambios — se preserva el razonamiento completo.</p>
        </>
      ) : (
        <pre className="thinking-body">{result.text || '(vacío)'}</pre>
      )}
      <p className="thinking-stats">
        <span>
          {before} → {after} tokens (aprox.) · {tokenDelta(before, after)}
        </span>
        {!result.ok && (
          <span className="thinking-warning">
            Compresión degradada: {result.fallback_reason || 'se preservó el razonamiento original'}
          </span>
        )}
      </p>
    </>
  )
}
