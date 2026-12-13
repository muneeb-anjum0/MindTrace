import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/mindtrace/dashboard/web", emptyOutDir: true },
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": {
        target: process.env.MINDTRACE_API_URL || "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
});
