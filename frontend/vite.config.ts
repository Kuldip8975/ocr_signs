import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { loadEnv } from 'vite'
import { defineConfig } from 'vitest/config'

export default defineConfig(({ mode }) => {
  // Where the development server forwards /api requests.
  const backend = loadEnv(mode, '.', 'ROADSIGN_').ROADSIGN_BACKEND_URL || 'http://127.0.0.1:8000'
  return {
    plugins: [react(), tailwindcss()],
    server: { port: 5173, strictPort: true, proxy: { '/api': backend } },
    build: { chunkSizeWarningLimit: 900 },
    test: { environment: 'jsdom', setupFiles: './src/test-setup.ts', testTimeout: 20000 },
  }
})
