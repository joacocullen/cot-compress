import type { RunState } from '../../features/research/types'

const LABELS: Record<string, string> = {
  queued: 'En cola',
  preflight: 'Validando',
  running: 'Ejecutando',
  pause_requested: 'Pausa solicitada',
  paused: 'En pausa',
  finalizing: 'Analizando',
  completed: 'Completa',
  completed_with_errors: 'Completa con errores',
  cancelling: 'Cancelando',
  cancelled: 'Cancelada',
  failed: 'Fallida',
  ready: 'Listo',
  warning: 'Advertencia',
  blocked: 'Bloqueado',
  missing: 'Falta configurar',
  checking: 'Verificando',
  stopped: 'Detenido',
  starting: 'Iniciando',
  busy: 'Ocupado',
  error: 'Error',
  valid: 'Apto para interpretación',
  interpretable: 'Apto para interpretación',
  diagnostic: 'Solo diagnóstico',
  pending: 'Pendiente',
  ok: 'Correcta',
  truncated: 'Truncada',
  invalid: 'Inválida',
}
export function StatusBadge({ status, label }: { status: RunState | string; label?: string }) {
  return (
    <span className="status-badge" data-status={status}>
      <span className="status-dot" aria-hidden="true" />
      {label ?? LABELS[status] ?? status}
    </span>
  )
}
