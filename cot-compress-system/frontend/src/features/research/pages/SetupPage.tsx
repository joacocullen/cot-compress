import { CheckCircleIcon, CheckIcon, CopyIcon, CpuIcon, DownloadSimpleIcon, HardDrivesIcon, PlayIcon, StopIcon } from '@phosphor-icons/react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { formatBytes, formatNumber, formatPercent } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { InlineNotice, MetricItem, MetricStrip, ResearchPageHeader } from '../components/ResearchPrimitives'
import { researchKeys } from '../queryKeys'

const MODEL_PROFILE_STORAGE_KEY = 'cotcompress.research.model-profile'

function persistedModelProfileId() {
  try {
    return window.localStorage.getItem(MODEL_PROFILE_STORAGE_KEY) ?? ''
  } catch {
    return ''
  }
}

function persistModelProfileId(profileId: string) {
  try {
    window.localStorage.setItem(MODEL_PROFILE_STORAGE_KEY, profileId)
  } catch {
    // La selección sigue funcionando en memoria cuando storage está bloqueado.
  }
}

export function SetupPage() {
  const queryClient = useQueryClient()
  const catalog = useQuery({ queryKey: researchKeys.catalog(), queryFn: researchApi.catalog })
  const readiness = useQuery({ queryKey: researchKeys.readiness(), queryFn: researchApi.readiness, refetchInterval: 10_000 })
  const runtime = useQuery({ queryKey: researchKeys.runtime(), queryFn: researchApi.runtime, refetchInterval: 4_000 })
  const runs = useQuery({ queryKey: researchKeys.runs(), queryFn: researchApi.runs, refetchInterval: 4_000, retry: false })
  const jobs = useQuery({ queryKey: [...researchKeys.all, 'setup-jobs'], queryFn: researchApi.setupJobs, refetchInterval: 2_000, retry: false })
  const [modelPath, setModelPath] = useState('')
  const [selectedProfileId, setSelectedProfileId] = useState(persistedModelProfileId)
  const [copied, setCopied] = useState('')

  useEffect(() => {
    if (!catalog.data) return
    const isValid = catalog.data.model_profiles.some((profile) => profile.id === selectedProfileId)
    if (isValid) return
    const fallback = catalog.data.default_model_profile_id
    setSelectedProfileId(fallback)
    persistModelProfileId(fallback)
  }, [catalog.data, selectedProfileId])

  useEffect(() => {
    const activeId = runtime.data?.model_id
    if (runtime.data?.status !== 'ready' || !runtime.data.managed || !activeId || !catalog.data) return
    const isKnown = catalog.data.model_profiles.some((profile) => profile.id === activeId)
    if (!isKnown || activeId === selectedProfileId) return
    setSelectedProfileId(activeId)
    persistModelProfileId(activeId)
  }, [catalog.data, runtime.data, selectedProfileId])

  const refresh = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: researchKeys.readiness() }),
      queryClient.invalidateQueries({ queryKey: researchKeys.runtime() }),
      queryClient.invalidateQueries({ queryKey: researchKeys.runs() }),
      queryClient.invalidateQueries({ queryKey: [...researchKeys.all, 'setup-jobs'] }),
    ])
  }
  const start = useMutation({
    mutationFn: ({ profileId, path }: { profileId: string; path?: string }) => researchApi.startRuntime({ profileId, modelPath: path }),
    onSuccess: refresh,
  })
  const stop = useMutation({ mutationFn: researchApi.stopRuntime, onSuccess: refresh })
  const download = useMutation({
    mutationFn: (profileId: string) => researchApi.setupModel({ profile_id: profileId }),
    onSuccess: refresh,
  })
  const setupBenchmark = useMutation({ mutationFn: researchApi.setupBenchmark, onSuccess: refresh })

  const firstError = start.error ?? stop.error ?? download.error ?? setupBenchmark.error
  if (catalog.isPending || readiness.isPending || runtime.isPending) return <LoadingState label="Auditando la Mac y el runtime…" />
  if (catalog.isError) return <ErrorState error={catalog.error} onRetry={() => void catalog.refetch()} />
  if (readiness.isError) return <ErrorState error={readiness.error} onRetry={() => void readiness.refetch()} />
  if (runtime.isError) return <ErrorState error={runtime.error} onRetry={() => void runtime.refetch()} />

  const ready = readiness.data
  const activeJobs = jobs.data?.filter((job) => !['completed', 'failed', 'cancelled'].includes(job.state)) ?? []
  const activeRun = (runs.data ?? []).find((run) =>
    ['queued', 'preflight', 'running', 'pause_requested', 'finalizing', 'cancelling'].includes(run.state),
  )
  const selectedProfile = catalog.data.model_profiles.find((profile) => profile.id === selectedProfileId)
    ?? catalog.data.model_profiles.find((profile) => profile.id === catalog.data.default_model_profile_id)
    ?? catalog.data.model_profiles[0]
  const selectedReadiness = ready.models.find((model) => model.profile_id === selectedProfile.id)
  const selectedIsActive = runtime.data.status === 'ready' && runtime.data.model_id === selectedProfile.id
  const legacyModelIsReady = ready.models.length === 0
    && ready.checks.some((check) => check.id === 'model' && check.status === 'ready')
  const selectedStatus = selectedIsActive || legacyModelIsReady
    ? 'ready'
    : (selectedReadiness?.status ?? 'missing')
  const runtimeLocksProfile = ['ready', 'starting', 'stopping', 'busy'].includes(runtime.data.status)
  const activeProfile = runtime.data.model_id
    ? catalog.data.model_profiles.find((profile) => profile.id === runtime.data.model_id)
    : undefined
  const activeProfileLabel = activeProfile?.label ?? runtime.data.model_id
  const profileMismatch = runtimeLocksProfile && Boolean(runtime.data.model_id) && runtime.data.model_id !== selectedProfile.id
  const selectedDownloadJob = activeJobs.find((job) => (
    job.kind.includes('model') && job.request_json.profile_id === selectedProfile.id
  ))
  const hasUsableModel = selectedStatus === 'ready' || Boolean(modelPath.trim())
  const downloadLabel = selectedDownloadJob || download.isPending
    ? 'Descarga en curso…'
    : selectedStatus === 'ready'
      ? 'Modelo descargado y verificado'
      : selectedStatus === 'invalid'
        ? `Volver a descargar · ${formatBytes(selectedProfile.expected_size_bytes)}`
        : `Descargar modelo · ${formatBytes(selectedProfile.expected_size_bytes)}`
  const architectureLabel = selectedProfile.architecture === 'dense'
    ? 'Dense'
    : selectedProfile.architecture === 'moe'
      ? 'MoE'
      : 'Arquitectura no publicada'
  const activeParametersLabel = selectedProfile.active_parameters_billions
    ? `${formatNumber(selectedProfile.active_parameters_billions, 1)}B activos`
    : null

  const chooseProfile = (profileId: string) => {
    setSelectedProfileId(profileId)
    persistModelProfileId(profileId)
    setModelPath('')
  }

  async function copy(command: string, id: string) {
    await navigator.clipboard.writeText(command)
    setCopied(id)
    window.setTimeout(() => setCopied(''), 1_500)
  }

  return (
    <div className="research-page setup-page">
      <ResearchPageHeader eyebrow="Runtime local" title="Entorno" description="La consola administra descargas y procesos; las dependencias de sistema siguen siendo explícitas y auditables." actions={<StatusBadge status={ready.ready ? 'ready' : 'blocked'} label={ready.ready ? 'Listo para corridas reales' : 'Configuración incompleta'} />} />

      {firstError && <InlineNotice tone="danger" title="La acción falló"><p>{firstError instanceof Error ? firstError.message : String(firstError)}</p></InlineNotice>}
      {activeJobs.length > 0 && <SetupJobs jobs={activeJobs} />}

      <MetricStrip>
        <MetricItem label="RAM total" value={`${formatNumber(ready.resources.total_memory_gb)} GB`} detail={`${formatNumber(ready.resources.available_memory_gb)} GB disponibles`} />
        <MetricItem label="Disco libre" value={`${formatNumber(ready.resources.disk_free_gb)} GB`} detail="modelo + artifacts + entornos" />
        <MetricItem label="Presión de memoria" value={ready.resources.memory_pressure ?? '—'} detail="guardas activas en cada celda" />
        <MetricItem label="llama-server" value={<StatusBadge status={runtime.data.status} />} detail={runtime.data.pid ? `PID ${runtime.data.pid}` : 'sin proceso administrado'} />
      </MetricStrip>

      <div className="setup-grid">
        <section className="setup-main">
          <div className="section-heading compact"><div><p className="eyebrow">Preflight</p><h2>Chequeos del sistema</h2></div><span className="section-count">{ready.checks.filter((check) => check.status === 'ready').length}/{ready.checks.length}</span></div>
          <div className="readiness-list">{ready.checks.map((check) => <div className="readiness-row" key={check.id}><StatusBadge status={check.status} /><div><strong>{check.label}</strong><p>{check.detail}</p>{check.command && <div className="command-line"><code>{check.command}</code><button type="button" className="icon-button" onClick={() => void copy(check.command!, check.id)} aria-label={`Copiar comando para ${check.label}`}>{copied === check.id ? <CheckIcon size={15} /> : <CopyIcon size={15} />}</button></div>}</div></div>)}</div>
        </section>
        <aside className="runtime-panel">
          <p className="eyebrow">Servidor de modelo</p>
          <label className="field model-profile-field">
            <span>Modelo para la sesión</span>
            <select
              value={selectedProfile.id}
              onChange={(event) => chooseProfile(event.target.value)}
              disabled={runtimeLocksProfile || Boolean(selectedDownloadJob)}
              aria-describedby="selected-model-profile"
            >
              {catalog.data.model_profiles.map((profile) => (
                <option key={profile.id} value={profile.id}>
                  {profile.label}{profile.recommended ? ' — recomendado' : ''}{runtime.data.model_id === profile.id ? ' — activo' : ''}
                </option>
              ))}
            </select>
            <small>{runtimeLocksProfile ? 'Detené el runtime para cambiar de perfil.' : 'La selección queda guardada en este navegador.'}</small>
          </label>

          <div className="model-profile-brief" id="selected-model-profile" data-status={selectedStatus}>
            <div className="model-profile-heading">
              <div>
                <h2>{selectedProfile.label}</h2>
                <span>{architectureLabel}{activeParametersLabel ? ` · ${activeParametersLabel}` : ''}</span>
              </div>
              {selectedProfile.recommended && <span className="model-recommended">Recomendado</span>}
            </div>
            <div className="model-spec-strip">
              <span><b>Quant</b>{selectedProfile.quantization || '—'}</span>
              <span><b>Tamaño</b>{formatBytes(selectedProfile.expected_size_bytes)}</span>
              <span><b>Contexto</b>{formatNumber(selectedProfile.context_size, 0)}</span>
            </div>
            <div className="model-tradeoffs">
              <p><b>Calidad</b>{selectedProfile.quality_note || 'Sin nota comparativa.'}</p>
              <p><b>Velocidad</b>{selectedProfile.speed_note || 'Sin nota comparativa.'}</p>
            </div>
            <div className="model-file-state">
              <StatusBadge status={selectedStatus === 'missing' ? 'blocked' : selectedStatus} label={selectedStatus === 'ready' ? 'GGUF verificado' : selectedStatus === 'invalid' ? 'GGUF inválido' : 'Falta descargar'} />
              <span>{selectedIsActive
                ? runtime.data.gguf_path || 'Perfil verificado en el servidor activo.'
                : selectedReadiness?.detail || selectedReadiness?.path || 'El backend todavía no verificó este perfil.'}</span>
            </div>
          </div>

          {profileMismatch && (
            <div className="model-mismatch" role="status">
              <strong>El perfil seleccionado no es el activo</strong>
              <span>Está corriendo {activeProfileLabel}. Detenelo para iniciar {selectedProfile.label}.</span>
            </div>
          )}

          {activeRun && (
            <div className="model-mismatch" role="status">
              <strong>Modelo reservado por una corrida</strong>
              <span>No se puede iniciar ni detener el runtime hasta que {activeRun.id.slice(0, 8)} termine o quede en pausa.</span>
            </div>
          )}

          {runtime.data.status === 'error' && runtime.data.message && (
            <div className="model-mismatch" role="alert">
              <strong>El runtime no es utilizable</strong>
              <span>{runtime.data.message}</span>
            </div>
          )}
          <dl><div><dt>Runtime</dt><dd><StatusBadge status={runtime.data.status} /></dd></div><div><dt>Control</dt><dd>{runtime.data.status === 'ready' ? runtime.data.managed ? 'Administrado' : 'Externo' : '—'}</dd></div><div><dt>Perfil activo</dt><dd>{activeProfileLabel || 'Ninguno'}</dd></div><div><dt>Archivo</dt><dd>{runtime.data.gguf_path || 'No seleccionado'}</dd></div><div><dt>Puerto</dt><dd>{runtime.data.port || '—'}</dd></div></dl>
          <button type="button" className="button button-primary button-full" onClick={() => download.mutate(selectedProfile.id)} disabled={selectedStatus === 'ready' || download.isPending || activeJobs.length > 0 || runtimeLocksProfile}>
            {selectedStatus === 'ready' ? <CheckCircleIcon size={17} /> : <DownloadSimpleIcon size={17} />} {downloadLabel}
          </button>
          <div className="or-divider"><span>o usar un archivo existente</span></div>
          <label className="field"><span>Ruta absoluta al GGUF</span><input value={modelPath} onChange={(event) => setModelPath(event.target.value)} placeholder="/Users/…/modelo.gguf" disabled={runtimeLocksProfile} /><small>Opción avanzada: se valida contra el perfil elegido; el navegador no sube el archivo.</small></label>
          {runtime.data.status === 'ready' && runtime.data.managed
            ? <button type="button" className="button button-danger-ghost button-full" onClick={() => stop.mutate()} disabled={stop.isPending || Boolean(activeRun)}><StopIcon size={16} /> Detener y liberar RAM</button>
            : runtime.data.status === 'ready'
              ? <div className="model-mismatch" role="status"><strong>Servidor externo compatible</strong><span>La app no inició este proceso. Detenelo desde su terminal para cambiar de modelo o liberar RAM.</span></div>
              : <button type="button" className="button button-secondary button-full" onClick={() => start.mutate({ profileId: selectedProfile.id, path: modelPath.trim() || undefined })} disabled={start.isPending || runtimeLocksProfile || activeJobs.length > 0 || Boolean(activeRun) || !hasUsableModel}><PlayIcon size={16} /> {start.isPending || runtime.data.status === 'starting' ? 'Iniciando…' : runtime.data.status === 'stopping' ? 'Deteniendo…' : 'Iniciar runtime'}</button>}
        </aside>
      </div>

      <section className="section-block benchmark-setup">
        <div className="section-heading compact"><div><p className="eyebrow">Workers aislados</p><h2>Benchmarks</h2></div></div>
        <div className="benchmark-setup-list">{catalog.data.benchmarks.map((benchmark) => <div key={benchmark.id} className="benchmark-setup-row"><div className="benchmark-icon"><HardDrivesIcon size={20} /></div><div><strong>{benchmark.label}</strong><p>{benchmark.description}</p><span>{benchmark.requirements.join(' · ')}</span></div><button className="button button-secondary" type="button" onClick={() => setupBenchmark.mutate(benchmark.id)} disabled={setupBenchmark.isPending || activeJobs.length > 0}>Preparar entorno</button></div>)}</div>
      </section>
    </div>
  )
}

function SetupJobs({ jobs }: { jobs: Awaited<ReturnType<typeof researchApi.setupJobs>> }) {
  return <section className="setup-jobs" aria-live="polite"><div><CpuIcon size={18} /><strong>Preparación en curso</strong></div>{jobs.map((job) => {
    const progress = job.progress_json
    const fraction = typeof progress.fraction === 'number' ? progress.fraction : typeof progress.percent === 'number' ? progress.percent / 100 : 0
    return <div className="setup-job" key={job.id}><span>{typeof progress.message === 'string' ? progress.message : job.kind}</span><strong>{formatPercent(fraction, 0)}</strong><div className="progress-track"><span style={{ transform: `scaleX(${Math.max(0, Math.min(1, fraction))})` }} /></div></div>
  })}</section>
}
