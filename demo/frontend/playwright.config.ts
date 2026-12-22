import { defineConfig } from "@playwright/test";

/**
 * Runs against a production build.
 *   npm run e2e                                   bundled data, no backend
 *   E2E_API_URL=http://localhost:8000 npm run e2e  the live API (start it first; its CORS allows port 3000)
 */
const api = process.env.E2E_API_URL ?? "";
const port = 3000;

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  workers: 4,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: `http://localhost:${port}`, viewport: { width: 1280, height: 720 }, trace: "retain-on-failure" },
  webServer: {
    command: `npm run build && npm run start -- -p ${port}`,
    url: `http://localhost:${port}`,
    timeout: 240_000,
    reuseExistingServer: false,
    env: { NEXT_PUBLIC_API: api ? "live" : "mock", NEXT_PUBLIC_API_URL: api },
  },
});
