import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: '/',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false
  },
  server: {
    proxy: {
      '/games': 'http://127.0.0.1:8092',
      '/health': 'http://127.0.0.1:8092',
      '/agent-runtime': 'http://127.0.0.1:8092'
    }
  }
});
