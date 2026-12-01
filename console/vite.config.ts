import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

// `npm run build` makes the console the API serves (console/dist).
// `npm run build:demo` makes one self-contained HTML file that runs on a
// recorded snapshot instead of the API (see scripts/snapshot.mjs), for
// showing the console without the stack.
export default defineConfig(({ mode }) => ({
  plugins: mode === "demo" ? [react(), viteSingleFile()] : [react()],
  // cytoscape alone is about 400 kB; one chunk is fine for a console
  build: { outDir: mode === "demo" ? "dist-demo" : "dist", chunkSizeWarningLimit: 900 },
  server: {
    // `npm run dev` talks to an API on its default port
    proxy: { "/api": "http://127.0.0.1:8090" },
  },
  test: { environment: "node" },
}));
