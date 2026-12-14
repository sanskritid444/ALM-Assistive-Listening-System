import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
// The dev server forwards backend calls to FastAPI on port 8000, so the browser only talks to one address.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/health': 'http://localhost:8000', '/api': 'http://localhost:8000', '/ws': { target: 'ws://localhost:8000', ws: true } } },
})
