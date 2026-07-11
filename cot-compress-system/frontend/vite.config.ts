import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const apiProxy = process.env.VITE_API_PROXY ?? 'http://localhost:8010'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    // ECharts vive en un chunk lazy de resultados/compare; el shell inicial
    // queda por debajo de 450 kB. Este presupuesto evita tratar ese split
    // intencional como una regresión sin relajar el límite global en exceso.
    chunkSizeWarningLimit: 600,
  },
  server: {
    proxy: {
      '/api': apiProxy,
    },
  },
})
