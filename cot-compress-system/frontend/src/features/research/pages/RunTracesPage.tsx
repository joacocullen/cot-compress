import { ArrowsLeftRightIcon } from '@phosphor-icons/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { EmptyState, ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { formatNumber } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { researchKeys } from '../queryKeys'
import { useRunContext } from './RunLayout'

export function RunTracesPage() {
  const { run } = useRunContext()
  const [cellId, setCellId] = useState('')
  const results = useQuery({ queryKey: researchKeys.results(run.id, 1, 1000), queryFn: () => researchApi.results(run.id) })

  useEffect(() => {
    if (!cellId && results.data?.cells[0]) setCellId(results.data.cells[0].id)
  }, [cellId, results.data?.cells])

  const trace = useQuery({
    queryKey: researchKeys.trace(run.id, cellId),
    queryFn: () => researchApi.trace(run.id, cellId),
    enabled: Boolean(cellId),
  })

  if (results.isPending) return <LoadingState label="Indexando trazas…" />
  if (results.isError) return <ErrorState error={results.error} onRetry={() => void results.refetch()} />
  if (!results.data.cells.length) return <EmptyState title="Sin trazas todavía" description="Las conversaciones aparecerán cuando el primer brazo complete una tarea." />

  return (
    <div className="run-section traces-page">
      <div className="trace-toolbar">
        <label className="field"><span>Celda</span><select value={cellId} onChange={(event) => setCellId(event.target.value)}>{results.data.cells.map((cell) => <option key={cell.id} value={cell.id}>{cell.benchmark} · {cell.task_id} · {cell.strategy} · seed {cell.seed}</option>)}</select></label>
        <div className="trace-legend"><ArrowsLeftRightIcon size={16} /><span>Reasoning original</span><span>Memoria reintegrada</span><span>Respuesta visible</span></div>
      </div>
      {trace.isPending && <LoadingState label="Leyendo artifact de conversación…" />}
      {trace.isError && <ErrorState error={trace.error} onRetry={() => void trace.refetch()} />}
      {trace.data && (
        <>
          <div className="trace-meta"><strong>{trace.data.benchmark}</strong><span className="mono">{trace.data.task_id}</span><span className="mono">{trace.data.strategy}</span><span>seed {trace.data.seed}</span></div>
          {trace.data.turns.length === 0 ? <EmptyState title="Artifact sin detalle" description="La celda existe, pero este adapter no publicó turnos inspeccionables." /> : (
            <ol className="turn-list">{trace.data.turns.map((turn) => <li className="turn-card" key={`${turn.turn}:${turn.role}`}><header><span>Turno {turn.turn}</span><StatusBadge status={turn.role} label={turn.role} /><span>{formatNumber((turn.prompt_tokens ?? 0) + (turn.completion_tokens ?? 0), 0)} tokens</span></header><div className="turn-columns"><TraceField label="Reasoning original" text={turn.reasoning} /><TraceField label="Memoria reintegrada" text={turn.compressed_memory} /><TraceField label="Respuesta visible" text={turn.content} /></div>{turn.tool_name && <footer>Tool: <code>{turn.tool_name}</code></footer>}</li>)}</ol>
          )}
        </>
      )}
    </div>
  )
}
function TraceField({ label, text }: { label: string; text: string }) {
  return <section className="trace-field"><h3>{label}</h3><pre>{text || '(vacío)'}</pre></section>
}
