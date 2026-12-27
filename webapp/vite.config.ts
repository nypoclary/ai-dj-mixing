import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Only for `npm run dev`. The normal start command serves everything from Python.
  server: { proxy: { "/api": "http://127.0.0.1:8010" } },
});
