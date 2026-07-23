import path from 'node:path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    // Dev runs two processes (Vite here, `lensguard studio` there) but the browser still
    // sees one origin, so the fetch paths in lib/api.ts are identical in dev and in the
    // shipped bundle. Without this the code would need a base URL that exists only in dev.
    proxy: { "/api": "http://127.0.0.1:8420" },
  },
  build: {
    // The bundle is package data: the Python server serves it from lensguard/static/,
    // and `pip install lensguard` must never invoke npm. Built here at release time,
    // shipped inside the wheel.
    outDir: path.resolve(__dirname, '../lensguard/static'),
    emptyOutDir: true,
  },
})
