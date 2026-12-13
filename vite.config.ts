import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig} from 'vite';

export default defineConfig(() => {
  return {
    define: {
      __ONNX_CDN_BASE__: JSON.stringify(
        'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
      ),
    },
    plugins: [
      react(),
      tailwindcss(),
      {
        name: 'exclude-wasm-from-dist',
        apply: 'build',
        generateBundle(_options, bundle) {
          for (const fileName of Object.keys(bundle)) {
            if (fileName.toLowerCase().endsWith('.wasm')) {
              delete bundle[fileName];
            }
          }
        },
        closeBundle(error?: Error): void {
          if (error) return;
          const distDir = path.resolve(__dirname, 'dist');
          if (!fs.existsSync(distDir)) return;

          // Copy unbundled src/assets if present
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }

          // Ensure zero .wasm files remain anywhere in dist/ (loaded from CDN instead)
          const removeWasmRecursive = (dir: string) => {
            for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
              const full = path.join(dir, entry.name);
              if (entry.isDirectory()) {
                removeWasmRecursive(full);
              } else if (entry.name.toLowerCase().endsWith('.wasm')) {
                fs.unlinkSync(full);
              }
            }
          };
          removeWasmRecursive(distDir);
        },
      },
    ],
    build: {
      assetsInlineLimit: 0,
      rollupOptions: {
        external: [/^onnxruntime-web/],
      },
    },
    optimizeDeps: {
      exclude: ['onnxruntime-web'],
    },
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      hmr: process.env.DISABLE_HMR !== 'true',
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
