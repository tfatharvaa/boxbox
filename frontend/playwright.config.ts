import { defineConfig } from "@playwright/test";
const baseURL = "http://127.0.0.1:3127";
export default defineConfig({
  testDir: "e2e",
  use: { baseURL },
  webServer: { command: "npm run start -- -H 127.0.0.1 -p 3127", url: baseURL },
});
