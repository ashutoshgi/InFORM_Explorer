import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig(({ mode }) => {
  const publicDemo = mode === 'public-demo'
  return {
    plugins: [react()],
    // Relative asset URLs for Cloudflare Pages (and local file:// / nested paths).
    base: publicDemo ? './' : '/',
    optimizeDeps: {
      include: ['maplibre-gl'],
    },
    build: {
      outDir: publicDemo
        ? path.resolve(__dirname, '../public_demo_site')
        : 'dist',
      // Keep precomputed data/ when rebuilding into public_demo_site.
      emptyOutDir: !publicDemo,
      sourcemap: false,
    },
    server: publicDemo
      ? {
          port: 5174,
        }
      : {
          port: 5173,
          proxy: {
            '/api': {
              target: 'http://127.0.0.1:8000',
              changeOrigin: true,
            },
          },
        },
  }
})
