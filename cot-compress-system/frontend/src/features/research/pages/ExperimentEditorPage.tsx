import { CheckIcon, FlaskIcon, PlusIcon, RocketLaunchIcon, TrashIcon } from '@phosphor-icons/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { CodeEditor } from '../../../components/CodeEditor'
import { ErrorState, LoadingState } from '../../../shared/components/PageState'
import { formatBytes, formatDuration, formatNumber } from '../../../shared/lib/formatters'
import { researchApi } from '../api'
import { countExperimentCells, defaultExperiment, experimentReducer } from '../experimentEditor'
import { researchKeys } from '../queryKeys'
import { experimentDraftSchema } from '../schemas'
import type { CatalogResponse, ExperimentDraft, ExperimentValidation } from '../types'
import { InlineNotice, ResearchPageHeader } from '../components/ResearchPrimitives'

const INITIAL_DRAFT: ExperimentDraft = {
  name: '', hypothesis: '', notes: '', baseline: '', seeds: [42], benchmarks: [], strategies: [],
  generation: { temperature: 0, max_tokens: 4096, max_turns: 16, context_size: 65536 },
  execution_mode: 'real', protocol: 'message_history_v3',
}

export function ExperimentEditorPage() {
  const { experimentId } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const catalog = useQuery({ queryKey: researchKeys.catalog(), queryFn: researchApi.catalog })
  const existing = useQuery({
    queryKey: researchKeys.experiment(experimentId ?? 'new'),
    queryFn: () => researchApi.experiment(experimentId!),
    enabled: Boolean(experimentId),
  })
  const [draft, dispatch] = useReducer(experimentReducer, INITIAL_DRAFT)
  const [dirty, setDirty] = useState(false)
  const [validation, setValidation] = useState<ExperimentValidation | null>(null)
  const [workflow, setWorkflow] = useState<'idle' | 'saving' | 'validating' | 'launching'>('idle')
  const [workflowError, setWorkflowError] = useState<unknown>(null)
  const initializedRef = useRef(false)

  useEffect(() => {
    if (initializedRef.current || !catalog.data || (experimentId && !existing.data)) return
    dispatch({ type: 'replace', draft: existing.data ?? defaultExperiment(catalog.data) })
    initializedRef.current = true
  }, [catalog.data, existing.data, experimentId])

  const cells = useMemo(() => catalog.data ? countExperimentCells(draft, catalog.data) : 0, [catalog.data, draft])
  const localValidation = experimentDraftSchema.safeParse(draft)
  const imported = draft.protocol === 'imported'

  function change(action: Parameters<typeof dispatch>[0]) {
    if (draft.protocol === 'imported') return
    dispatch(action)
    setDirty(true)
    setValidation(null)
  }

  async function save(): Promise<ExperimentDraft> {
    if (draft.protocol === 'imported') throw new Error('Los diseños importados son de solo lectura.')
    if (!localValidation.success) throw new Error('Completá los campos obligatorios antes de guardar.')
    setWorkflow('saving')
    const saved = draft.id
      ? await researchApi.updateExperiment(draft.id, draft)
      : await researchApi.createExperiment(draft)
    dispatch({ type: 'replace', draft: saved })
    setDirty(false)
    await queryClient.invalidateQueries({ queryKey: researchKeys.experiments() })
    if (!draft.id && saved.id) navigate(`/experiments/${saved.id}/edit`, { replace: true })
    return saved
  }

  async function handleSave() {
    setWorkflowError(null)
    try {
      await save()
    } catch (error) {
      setWorkflowError(error)
    } finally {
      setWorkflow('idle')
    }
  }

  async function saveAndValidate() {
    setWorkflowError(null)
    try {
      const saved = dirty || !draft.id ? await save() : draft
      if (!saved.id) throw new Error('El backend no devolvió el identificador del experimento.')
      setWorkflow('validating')
      const result = await researchApi.validateExperiment(saved.id)
      setValidation(result)
      return { saved, result }
    } catch (error) {
      setWorkflowError(error)
      return null
    } finally {
      setWorkflow('idle')
    }
  }

  async function handleLaunch() {
    const prepared = await saveAndValidate()
    if (!prepared?.result.valid || !prepared.saved.id) return
    setWorkflow('launching')
    try {
      const run = await researchApi.launchExperiment(prepared.saved.id)
      await queryClient.invalidateQueries({ queryKey: researchKeys.runs() })
      navigate(`/runs/${run.id}/monitor`)
    } catch (error) {
      setWorkflowError(error)
    } finally {
      setWorkflow('idle')
    }
  }

  if (catalog.isPending || (experimentId && existing.isPending)) return <LoadingState label="Preparando el constructor…" />
  if (catalog.isError) return <ErrorState error={catalog.error} onRetry={() => void catalog.refetch()} />
  if (existing.isError) return <ErrorState error={existing.error} onRetry={() => void existing.refetch()} />
  if (!initializedRef.current) return <LoadingState label="Armando la matriz inicial…" />

  return (
    <div className="research-page experiment-editor-page">
      <ResearchPageHeader
        eyebrow={draft.id ? 'Diseño guardado' : 'Nuevo diseño'}
        title={draft.id ? draft.name : 'Diseñar experimento'}
        description="La configuración que lances queda congelada en el manifest de la corrida."
        backTo="/experiments"
        actions={(
          <>
            <button type="button" className="button button-secondary" onClick={() => void handleSave()} disabled={workflow !== 'idle' || !dirty || imported}>
              <CheckIcon size={16} /> {workflow === 'saving' ? 'Guardando…' : dirty ? 'Guardar diseño' : 'Guardado'}
            </button>
            <button type="button" className="button button-primary" onClick={() => void handleLaunch()} disabled={workflow !== 'idle' || !localValidation.success || imported}>
              <RocketLaunchIcon size={17} /> {workflow === 'launching' ? 'Lanzando…' : 'Validar y ejecutar'}
            </button>
          </>
        )}
      />

      {imported && <InlineNotice tone="neutral" title="Bundle importado"><p>Esta configuración preserva su provenance original y es de solo lectura. Podés compararla o inspeccionar su corrida asociada.</p></InlineNotice>}

      {workflowError !== null && (
        <InlineNotice tone="danger" title="No se pudo completar la operación">
          <p>{workflowError instanceof Error ? workflowError.message : String(workflowError)}</p>
        </InlineNotice>
      )}

      <div className="experiment-editor-grid">
        <div className="editor-sections">
          <IdentitySection draft={draft} change={change} />
          <BenchmarkSection draft={draft} catalog={catalog.data} change={change} />
          <StrategySection draft={draft} catalog={catalog.data} change={change} />
          <ProtocolSection draft={draft} change={change} />
        </div>
        <aside className="experiment-summary">
          <p className="eyebrow">Matriz expandida</p>
          <strong className="matrix-cell-count">{formatNumber(cells, 0)}</strong>
          <span>celdas experimentales</span>
          <dl>
            <div><dt>Benchmarks</dt><dd>{draft.benchmarks.length}</dd></div>
            <div><dt>Estrategias</dt><dd>{draft.strategies.length}</dd></div>
            <div><dt>Seeds</dt><dd>{draft.seeds.length}</dd></div>
            <div><dt>Baseline</dt><dd>{draft.baseline || '—'}</dd></div>
          </dl>
          <p className="matrix-formula">tareas × estrategias × seeds</p>
          {workflow === 'validating' && <div className="validation-running" role="status">Validando entorno y protocolo…</div>}
          {validation && (
            <div className="validation-result" data-valid={validation.valid}>
              <strong>{validation.valid ? 'Listo para ejecutar' : 'Hay blockers'}</strong>
              {validation.estimated_seconds && <span>Estimación: {formatDuration(validation.estimated_seconds)}</span>}
              {validation.estimated_disk_bytes && <span>Espacio de artifacts: hasta {formatBytes(validation.estimated_disk_bytes)}</span>}
              {[...validation.blockers, ...validation.warnings].map((issue) => <p key={issue}>{issue}</p>)}
              {validation.expanded_cells && validation.expanded_cells.length > 0 && <details className="frozen-task-list"><summary>Ver {validation.expanded_cells.length} IDs exactos congelados</summary><ul>{validation.expanded_cells.map((cell) => <li key={`${cell.benchmark}:${cell.task_id}`}><span>{cell.benchmark}</span><code>{cell.task_id}</code></li>)}</ul></details>}
            </div>
          )}
          {!localValidation.success && (
            <div className="validation-result" data-valid="false">
              <strong>Configuración incompleta</strong>
              <span>Elegí al menos un benchmark, dos estrategias y un seed.</span>
            </div>
          )}
          <button type="button" className="button button-secondary button-full" onClick={() => void saveAndValidate()} disabled={workflow !== 'idle' || !localValidation.success || imported}>
            <FlaskIcon size={16} /> Ejecutar preflight
          </button>
        </aside>
      </div>
    </div>
  )
}

type Change = (action: Parameters<typeof experimentReducer>[1]) => void

function IdentitySection({ draft, change }: { draft: ExperimentDraft; change: Change }) {
  return (
    <section className="editor-section">
      <div className="editor-section-title"><span>01</span><div><h2>Pregunta de investigación</h2><p>Documentá qué querés poner a prueba antes de mirar resultados.</p></div></div>
      <div className="form-grid two-columns">
        <label className="field"><span>Nombre</span><input value={draft.name} onChange={(event) => change({ type: 'field', field: 'name', value: event.target.value })} placeholder="Piloto de memoria semántica" /></label>
        <label className="field"><span>Seeds</span><input value={draft.seeds.join(', ')} onChange={(event) => change({ type: 'seeds', seeds: event.target.value.split(',').map((value) => Number(value.trim())).filter(Number.isInteger) })} aria-describedby="seed-help" /><small id="seed-help">Enteros separados por coma.</small></label>
      </div>
      <label className="field"><span>Hipótesis</span><textarea rows={3} value={draft.hypothesis} onChange={(event) => change({ type: 'field', field: 'hypothesis', value: event.target.value })} placeholder="Esperamos que conservar memoria útil mejore el éxito sin duplicar el costo…" /></label>
      <label className="field"><span>Notas de protocolo</span><textarea rows={2} value={draft.notes} onChange={(event) => change({ type: 'field', field: 'notes', value: event.target.value })} placeholder="Decisiones previas, caveats o preregistro." /></label>
    </section>
  )
}

function BenchmarkSection({ draft, catalog, change }: { draft: ExperimentDraft; catalog: CatalogResponse; change: Change }) {
  return (
    <section className="editor-section">
      <div className="editor-section-title"><span>02</span><div><h2>Benchmarks y tareas</h2><p>Los IDs seleccionados se congelan antes de la corrida.</p></div></div>
      <div className="selector-list">
        {catalog.benchmarks.map((benchmark) => {
          const selected = draft.benchmarks.find((item) => item.id === benchmark.id)
          const defaultPreset = benchmark.presets.find((item) => item.id === 'smoke') ?? benchmark.presets[0]
          return (
            <div className="selector-row" key={benchmark.id} data-selected={Boolean(selected)}>
              <label className="selector-toggle">
                <input type="checkbox" checked={Boolean(selected)} onChange={() => change({ type: 'toggle-benchmark', benchmark: { id: benchmark.id, preset: defaultPreset?.id ?? 'smoke', task_ids: defaultPreset?.task_ids ?? [], sample_seed: 42 } })} />
                <span><strong>{benchmark.label}</strong><small>{benchmark.description}</small></span>
              </label>
              {selected && (
                <label className="compact-field"><span>Corte</span><select value={selected.preset} onChange={(event) => { const preset = benchmark.presets.find((item) => item.id === event.target.value); change({ type: 'benchmark-preset', benchmarkId: benchmark.id, preset: event.target.value, taskIds: preset?.task_ids ?? [] }) }}>
                  {benchmark.presets.map((preset) => <option key={preset.id} value={preset.id}>{preset.label} · {preset.task_ids.length || preset.count || '?'} tareas</option>)}
                  <option value="manual">Manual</option>
                </select></label>
              )}
              {selected?.preset === 'manual' && (
                <label className="field selector-manual"><span>IDs exactos</span><textarea rows={2} value={selected.task_ids.join(', ')} onChange={(event) => change({ type: 'benchmark-preset', benchmarkId: benchmark.id, preset: 'manual', taskIds: event.target.value.split(',').map((value) => value.trim()).filter(Boolean) })} /></label>
              )}
              {selected?.preset === 'sample' && (
                <div className="selector-sample" aria-label={`Muestreo de ${benchmark.label}`}>
                  <label className="compact-field"><span>Cantidad N</span><input type="number" min={1} max={10_000} value={selected.n_tasks ?? 10} onChange={(event) => change({ type: 'benchmark-option', benchmarkId: benchmark.id, field: 'n_tasks', value: Math.max(1, Number(event.target.value) || 1) })} /></label>
                  <label className="compact-field"><span>Seed de muestra</span><input type="number" value={selected.sample_seed ?? 42} onChange={(event) => change({ type: 'benchmark-option', benchmarkId: benchmark.id, field: 'sample_seed', value: Number(event.target.value) || 0 })} /></label>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </section>
  )
}

function StrategySection({ draft, catalog, change }: { draft: ExperimentDraft; catalog: CatalogResponse; change: Change }) {
  const custom = draft.strategies.filter((item) => item.kind === 'custom')
  return (
    <section className="editor-section">
      <div className="editor-section-title"><span>03</span><div><h2>Estrategias</h2><p>Incluí un baseline y todos los brazos que quieras comparar.</p></div></div>
      <div className="strategy-grid">
        {catalog.strategies.filter((item) => item.kind === 'canonical').map((strategy) => {
          const selected = draft.strategies.some((item) => item.id === strategy.id)
          return <label key={strategy.id} className="strategy-check" data-selected={selected}><input type="checkbox" checked={selected} onChange={() => change({ type: 'toggle-strategy', strategy: { id: strategy.id, label: strategy.label, kind: 'canonical', params: {} } })} /><span><strong>{strategy.label}</strong><small>{strategy.description || strategy.id}</small></span></label>
        })}
      </div>
      <label className="field baseline-field"><span>Baseline para deltas</span><select value={draft.baseline} onChange={(event) => change({ type: 'field', field: 'baseline', value: event.target.value })}>{draft.strategies.map((strategy) => <option key={strategy.id} value={strategy.id}>{strategy.label}</option>)}</select><small>Se puede cambiar en resultados, pero queda preregistrado acá.</small></label>

      <div className="custom-strategies-heading"><div><h3>Custom congeladas</h3><p>Cada función se guarda junto a su SHA-256.</p></div><button type="button" className="button button-ghost" onClick={() => change({ type: 'add-custom', strategy: { id: `custom:${crypto.randomUUID().slice(0, 8)}`, label: `Custom ${custom.length + 1}`, kind: 'custom', code: 'def compress(reasoning: str) -> str:\n    return reasoning\n', timeout_seconds: 180, params: {} } })}><PlusIcon size={15} /> Agregar</button></div>
      {custom.map((strategy) => (
        <div className="custom-strategy-block" key={strategy.id}>
          <div className="custom-strategy-toolbar">
            <label className="compact-field"><span>Nombre</span><input value={strategy.label} onChange={(event) => change({ type: 'update-custom', id: strategy.id, field: 'label', value: event.target.value })} /></label>
            <label className="compact-field"><span>Timeout LLM</span><input type="number" min={60} max={600} step={30} value={strategy.timeout_seconds ?? 180} onChange={(event) => change({ type: 'update-custom', id: strategy.id, field: 'timeout_seconds', value: Number(event.target.value) })} /></label>
            <button type="button" className="icon-button danger" title="Eliminar custom" aria-label={`Eliminar ${strategy.label}`} onClick={() => change({ type: 'remove-custom', id: strategy.id })}><TrashIcon size={17} /></button>
          </div>
          <CodeEditor value={strategy.code ?? ''} onChange={(code) => change({ type: 'update-custom', id: strategy.id, field: 'code', value: code })} />
        </div>
      ))}
    </section>
  )
}

function ProtocolSection({ draft, change }: { draft: ExperimentDraft; change: Change }) {
  const fields: Array<{ id: keyof ExperimentDraft['generation']; label: string; min: number; max: number; step: number }> = [
    { id: 'temperature', label: 'Temperature', min: 0, max: 2, step: 0.1 },
    { id: 'max_tokens', label: 'Máx. tokens', min: 128, max: 32768, step: 128 },
    { id: 'max_turns', label: 'Máx. turnos', min: 1, max: 128, step: 1 },
    { id: 'context_size', label: 'Contexto', min: 4096, max: 65536, step: 4096 },
  ]
  return (
    <section className="editor-section">
      <div className="editor-section-title"><span>04</span><div><h2>Protocolo de generación</h2><p>El perfil seguro usa contexto 65.536, un slot y temperatura cero.</p></div></div>
      <div className="form-grid four-columns">{fields.map((field) => <label key={field.id} className="field"><span>{field.label}</span><input type="number" min={field.min} max={field.max} step={field.step} value={draft.generation[field.id]} onChange={(event) => change({ type: 'generation', field: field.id, value: Number(event.target.value) })} /></label>)}</div>
      <div className="optional-pricing"><div><strong>Costo monetario opcional</strong><p>Solo se calcula si cargás tarifas propias; una corrida local nunca inventa dólares.</p></div><label className="compact-field"><span>USD / 1M input</span><input type="number" min={0} step={0.01} value={draft.pricing?.input_per_million || ''} placeholder="sin configurar" onChange={(event) => change({ type: 'pricing', field: 'input_per_million', value: event.target.value ? Number(event.target.value) : null })} /></label><label className="compact-field"><span>USD / 1M output</span><input type="number" min={0} step={0.01} value={draft.pricing?.output_per_million || ''} placeholder="sin configurar" onChange={(event) => change({ type: 'pricing', field: 'output_per_million', value: event.target.value ? Number(event.target.value) : null })} /></label></div>
      <label className="field baseline-field"><span>Modo de ejecución</span><select value={draft.execution_mode} onChange={(event) => change({ type: 'execution-mode', value: event.target.value as 'fake' | 'real' })}><option value="real">Real · llama.cpp y benchmarks oficiales</option><option value="fake">Fake · validar plumbing y producto</option></select><small>Las corridas fake quedan marcadas como diagnóstico y nunca alimentan conclusiones.</small></label>
    </section>
  )
}
