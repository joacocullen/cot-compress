import { DownloadSimpleIcon, InfoIcon } from '@phosphor-icons/react'
import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { formatDuration, formatNumber, formatPercent } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { ResultsCharts } from '../components/MetricCharts'
import { InlineNotice, MetricItem, MetricStrip } from '../components/ResearchPrimitives'
import { researchKeys } from '../queryKeys'
import type { ResultCell } from '../types'
import { useRunContext } from './RunLayout'

export function RunResultsPage() {
  const { run } = useRunContext()
  const [benchmark, setBenchmark] = useState('all')
  const [strategy, setStrategy] = useState('all')
  const metrics = useQuery({ queryKey: researchKeys.metrics(run.id), queryFn: () => researchApi.metrics(run.id) })
  const results = useQuery({ queryKey: researchKeys.results(run.id, 1, 1000), queryFn: () => researchApi.results(run.id) })

  const filtered = useMemo(() => (results.data?.cells ?? []).filter((cell) =>
    (benchmark === 'all' || cell.benchmark === benchmark) && (strategy === 'all' || cell.strategy === strategy),
  ), [benchmark, results.data?.cells, strategy])

  if (metrics.isPending || results.isPending) return <LoadingState label="Calculando resultados pareados…" />
  if (metrics.isError) return <ErrorState error={metrics.error} onRetry={() => void metrics.refetch()} />
  if (results.isError) return <ErrorState error={results.error} onRetry={() => void results.refetch()} />

  const data = metrics.data
  const totalTokens = data.strategy_summaries.reduce((sum, row) => sum + (row.total_tokens ?? 0) * row.n, 0)
  const pricedRows = data.strategy_summaries.filter((row) => row.monetary_cost != null)
  const totalCost = pricedRows.reduce((sum, row) => sum + (row.monetary_cost ?? 0) * row.n, 0)
  const costCurrency = pricedRows[0]?.monetary_currency ?? 'USD'
  const benchmarks = [...new Set(results.data.cells.map((cell) => cell.benchmark))]
  const strategies = [...new Set(results.data.cells.map((cell) => cell.strategy))]
  const resultsReady = ['completed', 'completed_with_errors', 'cancelled', 'failed'].includes(run.state)
  const resultsDownloadUrl = `/api/research/runs/${encodeURIComponent(run.id)}/results?download=true`

  return (
    <div className="run-section results-page">
      <section className="validity-gate" data-status={data.gate.status}>
        <div><p className="eyebrow">Gate científico</p><h2>{data.gate.label}</h2><p>{data.gate.reasons[0] ?? 'La comparación conserva pares completos y trazas verificadas.'}</p></div>
        <StatusBadge status={data.gate.status} />
      </section>

      {data.provisional && <InlineNotice tone="warning" title="Resultados provisionales"><p>La corrida sigue activa. n, intervalos y deltas pueden cambiar con cada celda completada.</p></InlineNotice>}

      <MetricStrip>
        <MetricItem label="Benchmarks evaluados" value={formatNumber(new Set(data.benchmark_summaries.map((row) => row.benchmark)).size, 0)} detail="scores separados por benchmark" />
        <MetricItem label="Cobertura pareada" value={formatPercent(data.gate.paired_coverage)} detail="solo pares válidos" />
        <MetricItem label="Tokens procesados" value={formatNumber(totalTokens, 0)} detail="agente + compresor + user-sim/juez" />
        {pricedRows.length > 0 && <MetricItem label="Costo configurado" value={formatMoney(totalCost, costCurrency)} detail="perfil congelado en el manifest" />}
        <MetricItem label="Celdas válidas" value={formatNumber(results.data.cells.filter((cell) => cell.status === 'ok').length, 0)} detail={`de ${results.data.total}`} />
      </MetricStrip>

      <ResultsCharts metrics={data} />

      <section className="section-block result-deltas">
        <div className="section-heading compact"><div><p className="eyebrow">Comparación preregistrada</p><h2>Deltas pareados contra baseline</h2></div></div>
        {data.paired_deltas.length === 0 ? <div className="quiet-empty">Todavía no hay pares completos para calcular deltas.</div> : (
          <div className="runs-table-wrap"><table className="data-table"><thead><tr><th>Benchmark</th><th>Estrategia</th><th>Baseline</th><th>n pares</th><th>Δ score</th><th>Δ éxito</th><th>Δ tokens</th><th>p exacto</th></tr></thead><tbody>{data.paired_deltas.map((delta) => <tr key={`${delta.benchmark}:${delta.strategy_id}`}><td className="mono">{delta.benchmark}</td><td className="mono">{delta.strategy_id}</td><td className="mono">{delta.baseline_id}</td><td>{delta.n_pairs}</td><td>{formatNumber(delta.score_delta, 3)}</td><td>{formatPercent(delta.success_delta)}</td><td>{formatNumber(delta.token_delta, 0)}</td><td>{formatNumber(delta.p_value, 4)}</td></tr>)}</tbody></table></div>
        )}
      </section>

      <section className="section-block raw-results">
        <div className="section-heading compact">
          <div><p className="eyebrow">Evidencia trazable</p><h2>Celdas experimentales</h2></div>
          {resultsReady ? (
            <a className="button button-ghost" href={resultsDownloadUrl} download={`cotcompress-${run.id}-results.json`}><DownloadSimpleIcon size={16} /> Resultados completos · JSON</a>
          ) : (
            <button type="button" className="button button-ghost" disabled title="La descarga se habilita cuando termina la corrida"><DownloadSimpleIcon size={16} /> JSON al finalizar</button>
          )}
        </div>
        <div className="table-filters">
          <label><span>Benchmark</span><select value={benchmark} onChange={(event) => setBenchmark(event.target.value)}><option value="all">Todos</option>{benchmarks.map((item) => <option key={item}>{item}</option>)}</select></label>
          <label><span>Estrategia</span><select value={strategy} onChange={(event) => setStrategy(event.target.value)}><option value="all">Todas</option>{strategies.map((item) => <option key={item}>{item}</option>)}</select></label>
          <span>{filtered.length} celdas visibles</span>
        </div>
        <CellsTable cells={filtered} />
        <p className="table-footnote"><InfoIcon size={14} /> Los errores y truncamientos se conservan, pero no entran al headline ni se convierten en cero.</p>
      </section>
    </div>
  )
}

function formatMoney(value: number, currency: string) {
  return new Intl.NumberFormat('es-AR', {
    style: 'currency',
    currency,
    minimumFractionDigits: 2,
    maximumFractionDigits: 6,
  }).format(value)
}

function CellsTable({ cells }: { cells: ResultCell[] }) {
  if (!cells.length) return <div className="quiet-empty">No hay celdas que coincidan con estos filtros.</div>
  return <div className="runs-table-wrap"><table className="data-table cells-table"><thead><tr><th>Benchmark / tarea</th><th>Estrategia</th><th>Seed</th><th>Estado</th><th>Score</th><th>Tokens</th><th>Latencia</th><th>Cache</th></tr></thead><tbody>{cells.map((cell) => <tr key={cell.id}><td><strong>{cell.benchmark}</strong><span>{cell.task_id}</span></td><td className="mono">{cell.strategy}</td><td>{cell.seed}</td><td><StatusBadge status={cell.status} /></td><td>{formatNumber(cell.score, 3)}</td><td>{formatNumber(cell.total_tokens, 0)}</td><td>{formatDuration(cell.latency_seconds)}</td><td>{formatPercent(cell.cache_hit_rate)}</td></tr>)}</tbody></table></div>
}
