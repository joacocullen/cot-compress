import { Link } from 'react-router-dom'
import { EmptyState } from '../../../shared/components/PageState'

export function NotFoundPage() {
  return <div className="research-page centered-page"><EmptyState title="Esta vista no existe" description="La URL no corresponde a una sección de CoT-Compress Pro." action={<Link className="button button-primary" to="/experiments">Volver a experimentos</Link>} /></div>
}
