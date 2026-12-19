import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

/** 让开发服与预览服直接访问/刷新 /advisor（无尾斜杠）时命中 advisor/index.html。 */
function advisorRouteFallback(): Plugin {
  const rewrite = (req: { url?: string }, _res: unknown, next: () => void) => {
    if (req.url === '/advisor' || req.url?.startsWith('/advisor?')) {
      req.url = `/advisor/index.html${req.url.slice('/advisor'.length)}`;
    }
    next();
  };
  return {
    name: 'advisor-route-fallback',
    configureServer(server) {
      server.middlewares.use(rewrite);
    },
    configurePreviewServer(server) {
      server.middlewares.use(rewrite);
    },
  };
}

export default defineConfig({
  plugins: [react(), advisorRouteFallback()],
  appType: 'mpa',
  base: '/',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 800,
    rollupOptions: {
      input: {
        main: resolve(process.cwd(), 'index.html'),
        advisor: resolve(process.cwd(), 'advisor/index.html'),
      },
      output: {
        manualChunks: {
          'react-vendor': ['react', 'react-dom'],
        },
      },
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
});
