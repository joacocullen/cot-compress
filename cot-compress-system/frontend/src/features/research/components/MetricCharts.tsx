import { useMemo } from 'react'
import { EChart } from '../../../shared/charts/EChart'
import { EmptyState } from '../../../shared/components/PageState'
import { formatNumber, formatPercent } from '../../../shared/lib/formatters'
import type { MetricsResponse } from '../types'

export function ResultsCharts({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.strategy_summaries
  if (rows.length === 0) {
    return <EmptyState title="Todavía no hay métricas" description="Los gráficos aparecen después de la primera celda válida." />
  }

  return (
    <div className="charts-grid">
      <ChartPanel title="Resultado oficial" subtitle="Score por benchmark y estrategia; nunca promedia escalas heterogéneas.">
        <ScoreChart metrics={metrics} />
      </ChartPanel>
      <ChartPanel title="Frontera desempeño–tokens" subtitle="Agrega éxito binario sobre la matriz pareada; no mezcla scores crudos entre benchmarks.">
        <ParetoChart metrics={metrics} />
      </ChartPanel>
      <ChartPanel title="Composición de tokens" subtitle="Prompt, completion y compresión por tarea válida.">
        <TokenChart metrics={metrics} />
      </ChartPanel>
      <ChartPanel title="Latencia" subtitle="Tiempo medio end-to-end por celda.">
        <LatencyChart metrics={metrics} />
      </ChartPanel>
      <ChartPanel title="Reutilización de cache" subtitle="Hit rate ponderado reportado por llama.cpp.">
        <CacheChart metrics={metrics} />
      </ChartPanel>
      <ChartPanel title="Desempeño por benchmark" subtitle="No promedia escalas heterogéneas: cada fila conserva su benchmark.">
        <BenchmarkHeatmap metrics={metrics} />
      </ChartPanel>
    </div>
  )
}

function ChartPanel({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <section className="chart-panel">
      <header><h3>{title}</h3><p>{subtitle}</p></header>
      {children}
    </section>
  )
}

function ScoreChart({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.benchmark_summaries
  const option = useMemo(() => ({
    xAxis: { type: 'value' as const, min: 0 },
    yAxis: { type: 'category' as const, data: rows.map((row) => `${row.benchmark} · ${row.strategy_id}`) },
    series: [{
      type: 'bar' as const,
      data: rows.map((row) => ({
        value: row.mean_score ?? row.success_rate ?? 0,
        name: `${row.benchmark} · ${row.strategy_id}`,
        n: row.n,
        ci: row.ci_low === null || row.ci_low === undefined ? null : [row.ci_low, row.ci_high],
      })),
      label: { show: true, position: 'right' as const, formatter: (item: { value: unknown }) => formatNumber(Number(item.value), 3) },
    }],
  }), [rows])
  return <EChart option={option} ariaLabel="Score medio por estrategia" />
}

function ParetoChart({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.strategy_summaries.filter((row) => row.total_tokens !== null && row.total_tokens !== undefined && row.success_rate !== null && row.success_rate !== undefined)
  const option = useMemo(() => ({
    xAxis: { type: 'value' as const, name: 'tokens' },
    yAxis: { type: 'value' as const, name: 'éxito', min: 0 },
    series: [{
      type: 'scatter' as const,
      symbolSize: 14,
      data: rows.map((row) => ({ value: [row.total_tokens ?? 0, row.success_rate ?? 0], name: row.label || row.strategy_id })),
      label: { show: true, position: 'top' as const, formatter: '{b}' },
    }],
  }), [rows])
  return rows.length ? <EChart option={option} ariaLabel="Pareto de tokens y desempeño" /> : <ChartUnavailable />
}

function TokenChart({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.strategy_summaries
  const hasBreakdown = rows.some((row) => row.prompt_tokens || row.completion_tokens || row.compression_tokens)
  const option = useMemo(() => ({
    xAxis: { type: 'category' as const, data: rows.map((row) => row.label || row.strategy_id), axisLabel: { rotate: 22 } },
    yAxis: { type: 'value' as const, name: 'tokens' },
    series: [
      { name: 'Prompt', type: 'bar' as const, stack: 'tokens', data: rows.map((row) => row.prompt_tokens ?? 0) },
      { name: 'Completion', type: 'bar' as const, stack: 'tokens', data: rows.map((row) => row.completion_tokens ?? 0) },
      { name: 'Compresión', type: 'bar' as const, stack: 'tokens', data: rows.map((row) => row.compression_tokens ?? 0) },
    ],
    legend: { bottom: 0 },
  }), [rows])
  return hasBreakdown ? <EChart option={option} ariaLabel="Tokens desagregados por estrategia" /> : <ChartUnavailable />
}

function LatencyChart({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.strategy_summaries.filter((row) => row.latency_seconds !== null && row.latency_seconds !== undefined)
  const option = useMemo(() => ({
    xAxis: { type: 'category' as const, data: rows.map((row) => row.label || row.strategy_id), axisLabel: { rotate: 22 } },
    yAxis: { type: 'value' as const, name: 'segundos' },
    series: [{ type: 'bar' as const, data: rows.map((row) => row.latency_seconds ?? 0) }],
  }), [rows])
  return rows.length ? <EChart option={option} ariaLabel="Latencia media por estrategia" /> : <ChartUnavailable />
}

function CacheChart({ metrics }: { metrics: MetricsResponse }) {
  const rows = metrics.strategy_summaries.filter((row) => row.cache_hit_rate !== null && row.cache_hit_rate !== undefined)
  const option = useMemo(() => ({
    xAxis: { type: 'value' as const, min: 0, max: 1, axisLabel: { formatter: (value: number) => formatPercent(value, 0) } },
    yAxis: { type: 'category' as const, data: rows.map((row) => row.label || row.strategy_id) },
    series: [{ type: 'bar' as const, data: rows.map((row) => row.cache_hit_rate ?? 0), label: { show: true, position: 'right' as const, formatter: (item: { value: unknown }) => formatPercent(Number(item.value)) } }],
  }), [rows])
  return rows.length ? <EChart option={option} ariaLabel="Cache hit rate por estrategia" /> : <ChartUnavailable />
}

function BenchmarkHeatmap({ metrics }: { metrics: MetricsResponse }) {
  const { data, option } = useMemo(() => {
    const benchmarks = [...new Set(metrics.benchmark_summaries.map((row) => row.benchmark))]
    const strategies = [...new Set(metrics.benchmark_summaries.map((row) => row.strategy_id))]
    const data = metrics.benchmark_summaries.map((row) => [
      strategies.indexOf(row.strategy_id),
      benchmarks.indexOf(row.benchmark),
      row.mean_score ?? row.success_rate ?? 0,
    ])
    return { data, option: {
    xAxis: { type: 'category' as const, data: strategies, splitArea: { show: true }, axisLabel: { rotate: 22 } },
    yAxis: { type: 'category' as const, data: benchmarks, splitArea: { show: true } },
    visualMap: { min: 0, max: Math.max(1, ...data.map((row) => Number(row[2]))), calculable: true, orient: 'horizontal' as const, left: 'center', bottom: 0 },
    series: [{ type: 'heatmap' as const, data, label: { show: true, formatter: (item: { value: unknown }) => formatNumber(Number((item.value as number[])[2]), 2) } }],
  } } }, [metrics.benchmark_summaries])
  return data.length ? <EChart option={option} ariaLabel="Mapa de desempeño por benchmark y estrategia" /> : <ChartUnavailable />
}

function ChartUnavailable() {
  return <div className="chart-unavailable">Esta métrica todavía no fue reportada.</div>
}
