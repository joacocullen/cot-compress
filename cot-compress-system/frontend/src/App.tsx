import { RouterProvider } from 'react-router-dom'
import { appRouter } from './app/AppRouter'
import { AppProviders } from './app/AppProviders'

function App() {
  return (
    <AppProviders>
      <RouterProvider router={appRouter} />
    </AppProviders>
  )
}

export default App
