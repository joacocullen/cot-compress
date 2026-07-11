import { DownloadSimpleIcon, FileHtmlIcon, FileTextIcon, SparkleIcon } from '@phosphor-icons/react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { EmptyState, ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { researchApi } from '../api'
import { InlineNotice } from '../components/ResearchPrimitives'
import { researchKeys } from '../queryKeys'
import { useRunContext } from './RunLayout'

export function RunReportPage() {
  const { run } = useRunContext()
  const queryClient = useQueryClient()
  const report = useQuery({
    queryKey: researchKeys.report(run.id),
    queryFn: () => researchApi.report(run.id),
    retry: false,
    refetchInterval: (query) => query.state.data?.status === 'pending' ? 3000 : false,
  })
  const narrative = useMutation({
    mutationFn: () => researchApi.generateNarrative(run.id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: researchKeys.report(run.id) }),
  })

  if (report.isPending) return <LoadingState label="Preparando reporte reproducible…" />
  if (report.isError) return <ErrorState error={report.error} onRetry={() => void report.refetch()} />
  const data = report.data
  const ready = data.status === 'ready'
  const narrativeReady = ready && ['completed', 'completed_with_errors'].includes(run.state)

  return (
    <div className="run-section report-page">
      <section className="report-intro">
        <div><p className="eyebrow">Artifact determinístico</p><h2>Mini reporte científico</h2><p>Las tablas y cifras salen de métricas verificadas. La narrativa de Qwen es opcional y nunca calcula números.</p></div>
        <StatusBadge status={data.status} label={data.status === 'ready' ? 'Reporte listo' : 'Generando artifacts'} />
      </section>

      {narrative.isError && <InlineNotice tone="warning" title="La narrativa no se pudo generar"><p>El reporte determinístico sigue siendo válido. {narrative.error instanceof Error ? narrative.error.message : String(narrative.error)}</p></InlineNotice>}
      {!ready && <InlineNotice title="Exportación disponible al finalizar"><p>Estamos actualizando métricas y figuras. Las descargas se habilitan cuando la corrida alcanza un estado terminal, para no presentar un snapshot parcial como reporte final.</p></InlineNotice>}

      <div className="report-actions">
        {data.html_url && <a className="button button-primary" href={data.html_url} target="_blank" rel="noreferrer"><FileHtmlIcon size={17} /> Abrir HTML</a>}
        {ready && data.html_download_url && <a className="button button-secondary" href={data.html_download_url} download={`cotcompress-${run.id}-report.html`}><DownloadSimpleIcon size={17} /> Descargar reporte</a>}
        {ready && data.markdown_download_url && <a className="button button-ghost" href={data.markdown_download_url} download={`cotcompress-${run.id}-report.md`}><FileTextIcon size={17} /> Descargar Markdown</a>}
        {ready && data.zip_url && <a className="button button-secondary" href={data.zip_url} download={`cotcompress-${run.id}.zip`} title="Incluye manifest, resultados, trazas, métricas, figuras y reporte"><DownloadSimpleIcon size={17} /> Bundle reproducible</a>}
        <button type="button" className="button button-ghost" disabled={narrative.isPending || !narrativeReady} onClick={() => narrative.mutate()}><SparkleIcon size={17} /> {narrative.isPending ? 'Generando borrador…' : 'Generar narrativa con Qwen'}</button>
      </div>
      {ready && data.zip_url && <p className="report-export-note">El bundle incluye manifest, resultados, trazas, métricas, figuras, reporte y un manifiesto SHA-256 para verificar cada archivo.</p>}

      {data.html_url ? (
        <div className="report-preview"><div className="report-preview-bar"><span>Vista aislada</span><code>{data.html_url}</code></div><iframe key={ready ? 'final' : 'provisional'} title="Vista previa del reporte experimental" src={data.html_url} sandbox="allow-same-origin" /></div>
      ) : (
        <EmptyState title="Reporte todavía no materializado" description="El worker lo genera al finalizar agregados y gates. Podés cerrar esta página sin interrumpirlo." />
      )}
    </div>
  )
}
