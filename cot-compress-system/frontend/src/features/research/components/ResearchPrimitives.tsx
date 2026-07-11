import { ArrowLeftIcon } from '@phosphor-icons/react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'

export function ResearchPageHeader({
  eyebrow,
  title,
  description,
  actions,
  backTo,
}: {
  eyebrow: string
  title: string
  description?: string
  actions?: ReactNode
  backTo?: string
}) {
  return (
    <header className="research-page-header">
      <div>
        {backTo && <Link className="back-link" to={backTo}><ArrowLeftIcon size={15} /> Volver</Link>}
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        {description && <p className="page-description">{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </header>
  )
}
export function MetricStrip({ children }: { children: ReactNode }) {
  return <div className="metric-strip">{children}</div>
}

export function MetricItem({ label, value, detail }: { label: string; value: ReactNode; detail?: string }) {
  return (
    <div className="metric-item">
      <span>{label}</span>
      <strong>{value}</strong>
      {detail && <small>{detail}</small>}
    </div>
  )
}

export function InlineNotice({
  tone = 'neutral',
  title,
  children,
}: {
  tone?: 'neutral' | 'warning' | 'danger' | 'success'
  title: string
  children: ReactNode
}) {
  return (
    <div className="inline-notice" data-tone={tone}>
      <strong>{title}</strong>
      <div>{children}</div>
    </div>
  )
}
