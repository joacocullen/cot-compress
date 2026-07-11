import { CheckCircleIcon, ClockIcon, CpuIcon, DatabaseIcon, WarningCircleIcon } from '@phosphor-icons/react'
import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { formatDateTime, formatDuration, formatNumber, formatPercent } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { MetricItem, MetricStrip } from '../components/ResearchPrimitives'
import { researchKeys } from '../queryKeys'
import { useRunEvents } from '../useRunEvents'
import type { ResultCell, RunEvent } from '../types'
import { useRunContext } from './RunLayout'

const TERMINAL = new Set(['completed', 'completed_with_errors', 'failed', 'cancelled'])

export function RunMonitorPage() {
  const { run } = useRunContext()
  const { events, connection } = useRunEvents(run.id, true, TERMINAL.has(run.state))
  const results = useQuery({
    queryKey: researchKeys.results(run.id, 1, 1000),
    queryFn: () => researchApi.results(run.id),
    refetchInterval: TERMINAL.has(run.state) ? false : 5_000,
    retry: false,
  })
  const metrics = useQuery({
    queryKey: researchKeys.metrics(run.id),
    queryFn: () => researchApi.metrics(run.id),
    refetchInterval: TERMINAL.has(run.state) ? false : 7_000,
    retry: false,
  })
  const currentEvent = [...events].reverse().find((event) => event.type === 'cell_started' || event.type === 'turn_completed')
  const resourceEvent = [...events].reverse().find((event) => event.type === 'resource_snapshot')
  const cells = results.data?.cells ?? []

  return (
    <div className="run-section">
      <div className="run-status-line">
        <div className="progress-copy">
          <strong>{formatPercent(run.progress.percent / 100, 0)}</strong>
          <span>{run.progress.completed_cells} de {run.progress.total_cells} celdas</span>
        </div>
        <div className="progress-track" role="progressbar" aria-valuenow={run.progress.percent} aria-valuemin={0} aria-valuemax={100}>
          <span style={{ transform: `scaleX(${run.progress.percent / 100})` }} />
        </div>
        <ConnectionBadge connection={connection} />
      </div>

      <MetricStrip>
        <MetricItem label="Elapsed" value={formatDuration(run.progress.elapsed_seconds)} detail={run.started_at ? `desde ${formatDateTime(run.started_at)}` : 'sin iniciar'} />
        <MetricItem label="ETA estimada" value={run.progress.eta_low_seconds ? `${formatDuration(run.progress.eta_low_seconds)}–${formatDuration(run.progress.eta_high_seconds)}` : 'Calculando'} detail="se activa tras 3 celdas" />
        <MetricItem label="Errores" value={formatNumber(run.progress.failed_cells, 0)} detail="no se convierten en score cero" />
        <MetricItem label="Cobertura pareada" value={formatPercent(metrics.data?.gate.paired_coverage)} detail={metrics.data?.provisional ? 'provisional' : 'actualizada'} />
      </MetricStrip>

      <div className="monitor-grid">
        <section className="monitor-primary">
          <div className="section-heading compact"><div><p className="eyebrow">Matriz en vivo</p><h2>Benchmark × estrategia</h2></div></div>
          <RunMatrix cells={cells} totalCells={run.progress.total_cells} />
        </section>
        <aside className="monitor-side">
          <CurrentCell event={currentEvent} />
          <ResourceSnapshot event={resourceEvent} />
        </aside>
      </div>

      <section className="live-events">
        <div className="section-heading compact"><div><p className="eyebrow">Auditoría operacional</p><h2>Eventos recientes</h2></div><span className="section-count">{events.length}</span></div>
        {events.length === 0 ? <div className="quiet-empty">Esperando el primer evento persistido del worker.</div> : (
          <ol className="event-list">
            {[...events].reverse().slice(0, 80).map((event) => <EventRow key={event.id} event={event} />)}
          </ol>
        )}
      </section>
    </div>
  )
}

function ConnectionBadge({ connection }: { connection: string }) {
  const label = connection === 'live' ? 'SSE en vivo' : connection === 'polling' ? 'Polling de respaldo' : connection === 'closed' ? 'Stream cerrado' : 'Reconectando'
  return <span className="connection-badge" data-state={connection}><span aria-hidden="true" />{label}</span>
}

function RunMatrix({ cells, totalCells }: { cells: ResultCell[]; totalCells: number }) {
  const groups = useMemo(() => {
    const grouped = new Map<string, { benchmark: string; strategy: string; cells: ResultCell[] }>()
    for (const cell of cells) {
      const key = `${cell.benchmark}::${cell.strategy}`
      const group = grouped.get(key) ?? { benchmark: cell.benchmark, strategy: cell.strategy, cells: [] }
      group.cells.push(cell)
      grouped.set(key, group)
    }
    return [...grouped.values()]
  }, [cells])

  if (groups.length === 0) return <div className="matrix-empty"><DatabaseIcon size={24} /><p>La matriz se puebla cuando el scheduler materializa resultados.</p><span>{totalCells} celdas planificadas</span></div>
  return (
    <div className="matrix-table-wrap"><table className="data-table matrix-table"><thead><tr><th>Benchmark</th><th>Estrategia</th><th>OK</th><th>Error</th><th>Score</th><th>Tokens</th><th>Duración</th></tr></thead><tbody>{groups.map((group) => {
      const valid = group.cells.filter((cell) => cell.status === 'ok')
      const mean = (values: Array<number | null | undefined>) => { const finite = values.filter((value): value is number => typeof value === 'number'); return finite.length ? finite.reduce((sum, value) => sum + value, 0) / finite.length : null }
      return <tr key={`${group.benchmark}:${group.strategy}`}><td>{group.benchmark}</td><td className="mono">{group.strategy}</td><td>{valid.length}</td><td>{group.cells.filter((cell) => cell.status === 'error').length}</td><td>{formatNumber(mean(valid.map((cell) => cell.score)), 3)}</td><td>{formatNumber(mean(valid.map((cell) => cell.total_tokens)), 0)}</td><td>{formatDuration(mean(valid.map((cell) => cell.latency_seconds)))}</td></tr>
    })}</tbody></table></div>
  )
}

function CurrentCell({ event }: { event?: RunEvent }) {
  const payload = event?.payload ?? {}
  return <section className="telemetry-block"><p className="eyebrow">Celda activa</p>{event ? <><strong>{String(payload.benchmark ?? 'benchmark')}</strong><dl><div><dt>Tarea</dt><dd>{String(payload.task_id ?? payload.cell_id ?? '—')}</dd></div><div><dt>Estrategia</dt><dd>{String(payload.strategy ?? payload.strategy_id ?? '—')}</dd></div><div><dt>Seed</dt><dd>{String(payload.seed ?? '—')}</dd></div><div><dt>Turno</dt><dd>{String(payload.turn ?? payload.turn_index ?? '—')}</dd></div></dl></> : <p className="muted-copy">No hay una celda ejecutándose.</p>}</section>
}

function ResourceSnapshot({ event }: { event?: RunEvent }) {
  const payload = event?.payload ?? {}
  const cacheN = Number(payload.cache_n ?? 0)
  const promptN = Number(payload.prompt_n ?? 0)
  const cacheRate = cacheN + promptN > 0 ? cacheN / (cacheN + promptN) : null
  return <section className="telemetry-block"><p className="eyebrow">Última llamada de modelo</p><dl className="resource-list"><div><dt><CpuIcon size={15} />RAM libre</dt><dd>{payload.available_memory_gb ? `${formatNumber(Number(payload.available_memory_gb))} GB` : '—'}</dd></div><div><dt><DatabaseIcon size={15} />Contexto</dt><dd>{payload.context_tokens ? formatNumber(Number(payload.context_tokens), 0) : '—'}</dd></div><div><dt><ClockIcon size={15} />TTFT</dt><dd>{payload.ttft_ms != null ? `${formatNumber(Number(payload.ttft_ms), 0)} ms` : 'no medido'}</dd></div><div><dt>Prefill</dt><dd>{payload.prefill_ms != null ? `${formatNumber(Number(payload.prefill_ms), 0)} ms` : '—'}</dd></div><div><dt>Decode</dt><dd>{payload.decode_tokens_per_second ? `${formatNumber(Number(payload.decode_tokens_per_second))} tok/s` : '—'}</dd></div><div><dt>Cache hit</dt><dd>{formatPercent(cacheRate)}</dd></div></dl>{!event && <p className="muted-copy">Esperando telemetría de llama.cpp.</p>}</section>
}

function EventRow({ event }: { event: RunEvent }) {
  const Icon = event.type === 'warning' ? WarningCircleIcon : event.type === 'cell_completed' ? CheckCircleIcon : event.type === 'cell_started' ? CpuIcon : ClockIcon
  const title = event.message || event.type.replaceAll('_', ' ')
  const detail = event.type === 'model_call_completed'
    ? `${String(event.payload.actor ?? 'modelo')} · TTFT ${event.payload.ttft_ms != null ? `${formatNumber(Number(event.payload.ttft_ms), 0)} ms` : 'n/d'} · ${event.payload.decode_tokens_per_second ? `${formatNumber(Number(event.payload.decode_tokens_per_second))} tok/s` : 'decode n/d'}`
    : event.type === 'resource_snapshot'
      ? `${event.payload.available_memory_gb ? `${formatNumber(Number(event.payload.available_memory_gb))} GB libres` : 'RAM n/d'}${event.payload.context_tokens ? ` · ctx ${formatNumber(Number(event.payload.context_tokens), 0)}` : ''}`
      : String(event.payload.cell_id ?? '')
  return <li className="event-row" data-type={event.type}><Icon size={16} aria-hidden="true" /><time dateTime={event.timestamp}>{formatDateTime(event.timestamp)}</time><div><strong>{title}</strong><span>{detail}</span></div></li>
}
