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
  build: {
    // The bundle is package data: the Python server serves it from lensguard/static/,
    // and `pip install lensguard` must never invoke npm. Built here at release time,
    // shipped inside the wheel.
    outDir: path.resolve(__dirname, '../lensguard/static'),
    emptyOutDir: true,
  },
})
