import { ArrowClockwiseIcon, FlaskIcon, WarningCircleIcon } from '@phosphor-icons/react'
import type { ReactNode } from 'react'

export function LoadingState({ label = 'Cargando datos…' }: { label?: string }) {
  return (
    <div className="page-state" role="status" aria-live="polite">
      <div className="skeleton-lines" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
      <p>{label}</p>
    </div>
  )
}
export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description: string
  action?: ReactNode
}) {
  return (
    <div className="page-state page-state-empty">
      <FlaskIcon size={28} weight="light" aria-hidden="true" />
      <h2>{title}</h2>
      <p>{description}</p>
      {action}
    </div>
  )
}

export function ErrorState({
  error,
  onRetry,
  title = 'No pudimos cargar esta vista',
}: {
  error: unknown
  onRetry?: () => void
  title?: string
}) {
  const detail = error instanceof Error ? error.message : String(error)
  const apiDetail = error && typeof error === 'object' && 'detail' in error
    ? String(error.detail || '')
    : ''

  return (
    <div className="page-state page-state-error" role="alert">
      <WarningCircleIcon size={28} weight="light" aria-hidden="true" />
      <h2>{title}</h2>
      <p>{detail}</p>
      {apiDetail && <details><summary>Detalle técnico</summary><pre>{apiDetail}</pre></details>}
      {onRetry && (
        <button className="button button-secondary" type="button" onClick={onRetry}>
          <ArrowClockwiseIcon size={16} aria-hidden="true" />
          Reintentar
        </button>
      )}
    </div>
  )
}
