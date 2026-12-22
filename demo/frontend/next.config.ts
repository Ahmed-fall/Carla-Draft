import path from "node:path";
import type { NextConfig } from "next";

const config: NextConfig = {
  // The Docker image runs the standalone server; everywhere else `next start` does.
  output: process.env.BUILD_STANDALONE ? "standalone" : undefined,
  // The repository root has its own files; keep tracing and Turbopack inside the app.
  outputFileTracingRoot: path.resolve(__dirname),
  turbopack: { root: path.resolve(__dirname) },
  poweredByHeader: false,
};
export default config;
