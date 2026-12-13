import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// dev server proxies the API to the FastAPI backend (python -m webui.backend.app)
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8765' } },
})
