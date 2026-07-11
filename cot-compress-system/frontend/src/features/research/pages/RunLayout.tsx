/* oxlint-disable react/only-export-components */
import { ArrowClockwiseIcon, PauseIcon, PlayIcon, StopIcon } from '@phosphor-icons/react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { NavLink, Outlet, useOutletContext, useParams } from 'react-router-dom'
import { ConfirmDialog } from '../../../shared/components/ConfirmDialog'
import { ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { compactId } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { researchKeys } from '../queryKeys'
import type { RunDetail } from '../types'
import { ResearchPageHeader } from '../components/ResearchPrimitives'

interface RunContextValue {
  run: RunDetail
  refetchRun: () => void
}

const ACTIVE_STATES = new Set(['queued', 'preflight', 'running', 'pause_requested', 'finalizing', 'cancelling'])

export function RunLayout() {
  const { runId = '' } = useParams()
  const queryClient = useQueryClient()
  const [confirmCancel, setConfirmCancel] = useState(false)
  const run = useQuery({
    queryKey: researchKeys.run(runId),
    queryFn: () => researchApi.run(runId),
    refetchInterval: (query) => ACTIVE_STATES.has(query.state.data?.state ?? '') ? 3_000 : false,
  })
  const action = useMutation({
    mutationFn: async (kind: 'pause' | 'resume' | 'cancel' | 'retry') => {
      if (kind === 'pause') return researchApi.pauseRun(runId)
      if (kind === 'resume') return researchApi.resumeRun(runId)
      if (kind === 'retry') return researchApi.retryFailed(runId)
      return researchApi.cancelRun(runId)
    },
    onSuccess: async () => {
      setConfirmCancel(false)
      await queryClient.invalidateQueries({ queryKey: researchKeys.run(runId) })
      await queryClient.invalidateQueries({ queryKey: researchKeys.runs() })
    },
  })

  if (run.isPending) return <LoadingState label="Recuperando estado de la corrida…" />
  if (run.isError) return <ErrorState error={run.error} onRetry={() => void run.refetch()} />

  const current = run.data
  const canPause = current.state === 'running'
  const canResume = current.state === 'paused'
  const canRetry = ['failed', 'completed_with_errors'].includes(current.state) && current.progress.failed_cells > 0
  const canCancel = ACTIVE_STATES.has(current.state) || current.state === 'paused'

  return (
    <div className="research-page run-page">
      <ResearchPageHeader
        eyebrow={`Corrida ${compactId(current.id)}`}
        title={current.name}
        description={`Experimento ${compactId(current.experiment_id)} · artifacts persistentes y ejecución independiente del navegador.`}
        backTo="/experiments"
        actions={(
          <>
            <StatusBadge status={current.state} />
            {canPause && <button type="button" className="button button-secondary" onClick={() => action.mutate('pause')} disabled={action.isPending}><PauseIcon size={16} /> Pausar después de la celda</button>}
            {canResume && <button type="button" className="button button-primary" onClick={() => action.mutate('resume')} disabled={action.isPending}><PlayIcon size={16} /> Reanudar</button>}
            {canRetry && <button type="button" className="button button-secondary" onClick={() => action.mutate('retry')} disabled={action.isPending}><ArrowClockwiseIcon size={16} /> Reintentar fallidas</button>}
            {canCancel && <button type="button" className="button button-danger-ghost" onClick={() => setConfirmCancel(true)}><StopIcon size={16} /> Cancelar</button>}
          </>
        )}
      />

      {action.isError && <div className="action-error" role="alert">{action.error instanceof Error ? action.error.message : String(action.error)}</div>}

      <nav className="run-tabs" aria-label="Secciones de la corrida">
        <NavLink to="monitor">Monitor</NavLink>
        <NavLink to="results">Resultados</NavLink>
        <NavLink to="traces">Trazas</NavLink>
        <NavLink to="report">Reporte</NavLink>
      </nav>

      <Outlet context={{ run: current, refetchRun: () => void run.refetch() } satisfies RunContextValue} />

      <ConfirmDialog
        open={confirmCancel}
        title="Cancelar esta corrida"
        confirmLabel="Cancelar y preservar resultados"
        tone="danger"
        busy={action.isPending}
        onClose={() => setConfirmCancel(false)}
        onConfirm={() => action.mutate('cancel')}
      >
        <p>El worker terminará el grupo de procesos y conservará las celdas ya escritas. Después podrás inspeccionar o clonar la corrida.</p>
      </ConfirmDialog>
    </div>
  )
}

export function useRunContext() {
  return useOutletContext<RunContextValue>()
}
