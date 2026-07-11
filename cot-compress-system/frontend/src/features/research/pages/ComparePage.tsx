import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { EChart } from '../../../shared/charts/EChart'
import { EmptyState, ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { compactId, formatDateTime, formatNumber, formatPercent } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { InlineNotice, ResearchPageHeader } from '../components/ResearchPrimitives'
import { researchKeys } from '../queryKeys'

export function ComparePage() {
  const [selected, setSelected] = useState<string[]>([])
  const runs = useQuery({ queryKey: researchKeys.runs(), queryFn: researchApi.runs })
  const comparison = useQuery({
    queryKey: researchKeys.compare(selected),
    queryFn: () => researchApi.compare(selected),
    enabled: selected.length >= 2,
  })

  function toggle(id: string) {
    setSelected((current) => current.includes(id)
      ? current.filter((item) => item !== id)
      : current.length < 8 ? [...current, id] : current)
  }

  if (runs.isPending) return <LoadingState label="Leyendo manifests comparables…" />
  if (runs.isError) return <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />

  return (
    <div className="research-page compare-page">
      <ResearchPageHeader eyebrow="Análisis cruzado" title="Comparar corridas" description="Los deltas pareados solo se habilitan cuando protocolo, modelo, tareas, commits y user-sim coinciden." />
      <div className="compare-layout">
        <aside className="run-picker">
          <div className="section-heading compact"><div><p className="eyebrow">Selección</p><h2>2 a 8 corridas</h2></div><span className="section-count">{selected.length}</span></div>
          {runs.data.length === 0 ? <p className="muted-copy">Todavía no hay corridas.</p> : runs.data.map((run) => <label className="run-pick-row" key={run.id} data-selected={selected.includes(run.id)}><input type="checkbox" checked={selected.includes(run.id)} disabled={!selected.includes(run.id) && selected.length >= 8} onChange={() => toggle(run.id)} /><span><strong>{compactId(run.id)}</strong><small>{formatDateTime(run.created_at)}</small></span><StatusBadge status={run.state} /></label>)}
        </aside>
        <main className="compare-results">
          {selected.length < 2 && <EmptyState title="Elegí dos corridas" description="La compatibilidad se evalúa con sus manifests, no por el nombre visible." />}
          {comparison.isPending && selected.length >= 2 && <LoadingState label="Auditando confusores…" />}
          {comparison.isError && <ErrorState error={comparison.error} onRetry={() => void comparison.refetch()} />}
          {comparison.data && <ComparisonContent comparison={comparison.data} />}
        </main>
      </div>
    </div>
  )
}

function ComparisonContent({ comparison }: { comparison: Awaited<ReturnType<typeof researchApi.compare>> }) {
  const { chartRows, option } = useMemo(() => {
    const rows = comparison.metrics.flatMap((metrics) => metrics.strategy_summaries.map((row) => ({ runId: metrics.run_id, ...row })))
    const strategies = [...new Set(rows.map((row) => row.strategy_id))]
    const runIds = comparison.runs.map((run) => run.id)
    return { chartRows: rows, option: {
    legend: { bottom: 0 },
    xAxis: { type: 'category' as const, data: strategies },
    yAxis: { type: 'value' as const, name: 'score' },
    series: runIds.map((runId) => ({
      name: compactId(runId),
      type: 'bar' as const,
      data: strategies.map((strategy) => rows.find((row) => row.runId === runId && row.strategy_id === strategy)?.mean_score ?? null),
    })),
  } } }, [comparison])

  return (
    <>
      <InlineNotice tone={comparison.compatible ? 'success' : 'warning'} title={comparison.compatible ? 'Comparación pareada habilitada' : 'Comparación solo descriptiva'}>
        {comparison.issues.length ? <ul>{comparison.issues.map((issue) => <li key={issue}>{issue}</li>)}</ul> : <p>Los manifests relevantes coinciden.</p>}
      </InlineNotice>
      <section className="chart-panel compare-chart"><header><h3>Score por estrategia y corrida</h3><p>Cada color representa un manifest. No se infiere causalidad si hay confusores.</p></header>{chartRows.length ? <EChart option={option} height={340} ariaLabel="Comparación de score por corrida" /> : <div className="chart-unavailable">Las corridas no publicaron métricas comparables.</div>}</section>
      <div className="runs-table-wrap"><table className="data-table"><thead><tr><th>Corrida</th><th>Estrategia</th><th>n</th><th>Score</th><th>Éxito</th><th>Tokens</th><th>Cache</th></tr></thead><tbody>{chartRows.map((row) => <tr key={`${row.runId}:${row.strategy_id}`}><td className="mono">{compactId(row.runId)}</td><td className="mono">{row.strategy_id}</td><td>{row.n}</td><td>{formatNumber(row.mean_score, 3)}</td><td>{formatPercent(row.success_rate)}</td><td>{formatNumber(row.total_tokens, 0)}</td><td>{formatPercent(row.cache_hit_rate)}</td></tr>)}</tbody></table></div>
    </>
  )
}
