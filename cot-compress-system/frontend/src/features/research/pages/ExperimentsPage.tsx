import { ArrowRightIcon, PlusIcon } from '@phosphor-icons/react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { researchApi } from '../api'
import { researchKeys } from '../queryKeys'
import { EmptyState, ErrorState, LoadingState } from '../../../shared/components/PageState'
import { StatusBadge } from '../../../shared/components/StatusBadge'
import { compactId, formatDateTime, formatPercent } from '../../../shared/lib/formatters'
import { ResearchPageHeader } from '../components/ResearchPrimitives'

export function ExperimentsPage() {
  const experiments = useQuery({ queryKey: researchKeys.experiments(), queryFn: researchApi.experiments })
  const runs = useQuery({ queryKey: researchKeys.runs(), queryFn: researchApi.runs, refetchInterval: 10_000 })

  if (experiments.isPending || runs.isPending) return <LoadingState label="Cargando diseños y corridas…" />
  if (experiments.isError) return <ErrorState error={experiments.error} onRetry={() => void experiments.refetch()} />
  if (runs.isError) return <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />

  return (
    <div className="research-page">
      <ResearchPageHeader
        eyebrow="Banco experimental"
        title="Experimentos"
        description="Diseñá una matriz reproducible, validala y seguí sus corridas sin depender de una terminal abierta."
        actions={(
          <Link className="button button-primary" to="/experiments/new">
            <PlusIcon size={17} aria-hidden="true" /> Nuevo experimento
          </Link>
        )}
      />

      <section className="section-block">
        <div className="section-heading">
          <div><p className="eyebrow">Diseños</p><h2>Configuraciones guardadas</h2></div>
          <span className="section-count">{experiments.data.length}</span>
        </div>
        {experiments.data.length === 0 ? (
          <EmptyState
            title="Todavía no hay diseños"
            description="Empezá con el corte Smoke: cuatro benchmarks, dos brazos y un seed."
            action={<Link className="button button-primary" to="/experiments/new">Crear el primero</Link>}
          />
        ) : (
          <div className="experiment-list">
            {experiments.data.map((experiment) => (
              <Link key={experiment.id} className="experiment-row" to={`/experiments/${experiment.id}/edit`}>
                <div className="experiment-row-main">
                  <strong>{experiment.name}</strong>
                  <p>{experiment.hypothesis || 'Sin hipótesis documentada.'}</p>
                </div>
                <dl className="row-metadata">
                  <div><dt>Benchmarks</dt><dd>{experiment.benchmarks.length}</dd></div>
                  <div><dt>Estrategias</dt><dd>{experiment.strategies.length}</dd></div>
                  <div><dt>Seeds</dt><dd>{experiment.seeds.length}</dd></div>
                  <div><dt>Editado</dt><dd>{formatDateTime(experiment.updated_at)}</dd></div>
                </dl>
                <ArrowRightIcon size={18} aria-hidden="true" />
              </Link>
            ))}
          </div>
        )}
      </section>

      <section className="section-block">
        <div className="section-heading">
          <div><p className="eyebrow">Historial</p><h2>Corridas recientes</h2></div>
          <span className="section-count">{runs.data.length}</span>
        </div>
        {runs.data.length === 0 ? (
          <div className="quiet-empty">Las corridas aparecerán acá cuando lances un diseño validado.</div>
        ) : (
          <div className="runs-table-wrap">
            <table className="data-table runs-table">
              <thead><tr><th>Corrida</th><th>Estado</th><th>Progreso</th><th>Celdas</th><th>Creada</th><th /></tr></thead>
              <tbody>
                {runs.data.map((run) => (
                  <tr key={run.id}>
                    <td><span className="mono">{compactId(run.id)}</span></td>
                    <td><StatusBadge status={run.state} /></td>
                    <td>{formatPercent(run.progress.percent / 100, 0)}</td>
                    <td>{run.progress.completed_cells}/{run.progress.total_cells}</td>
                    <td>{formatDateTime(run.created_at)}</td>
                    <td><Link className="table-link" to={`/runs/${run.id}/monitor`}>Abrir</Link></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}
