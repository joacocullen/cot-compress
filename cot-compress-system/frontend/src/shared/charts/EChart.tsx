import { BarChart, HeatmapChart, ScatterChart } from 'echarts/charts'
import {
  AriaComponent,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components'
import * as echarts from 'echarts/core'
import { SVGRenderer } from 'echarts/renderers'
import { useEffect, useRef } from 'react'
import type { EChartsOption } from 'echarts'
import { useTheme } from '../../app/theme'

echarts.use([
  BarChart,
  HeatmapChart,
  ScatterChart,
  AriaComponent,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  VisualMapComponent,
  SVGRenderer,
])

interface EChartProps {
  option: EChartsOption
  height?: number
  ariaLabel: string
}

export function EChart({ option, height = 280, ariaLabel }: EChartProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const { resolvedTheme } = useTheme()

  useEffect(() => {
    const element = containerRef.current
    if (!element) return
    const chart = echarts.init(element, undefined, { renderer: 'svg' })
    const styles = getComputedStyle(document.documentElement)
    const text = styles.getPropertyValue('--ink').trim()
    const muted = styles.getPropertyValue('--ink-muted').trim()
    const line = styles.getPropertyValue('--rule').trim()
    const accent = styles.getPropertyValue('--accent').trim()
    chart.setOption({
      animationDuration: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 350,
      color: [accent, '#6686a7', '#a07b5a', '#6d8d77', '#9b7188', '#7c8190'],
      textStyle: { color: text, fontFamily: 'var(--font-ui)' },
      aria: { enabled: true, decal: { show: true } },
      tooltip: {
        trigger: 'item',
        backgroundColor: resolvedTheme === 'dark' ? '#1b1f28' : '#ffffff',
        borderColor: line,
        textStyle: { color: text },
      },
      grid: { left: 52, right: 24, top: 24, bottom: 46, containLabel: true },
      xAxis: { axisLine: { lineStyle: { color: line } }, axisLabel: { color: muted }, splitLine: { lineStyle: { color: line } } },
      yAxis: { axisLine: { lineStyle: { color: line } }, axisLabel: { color: muted }, splitLine: { lineStyle: { color: line } } },
      ...option,
    }, true)

    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(element)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [option, resolvedTheme])

  return <div ref={containerRef} className="echart" style={{ height }} role="img" aria-label={ariaLabel} />
}
