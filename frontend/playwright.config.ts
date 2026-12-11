import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  timeout: 140_000,
  use: {
    ...devices['Desktop Chrome'],
    channel: process.env.OPENMODEL_BROWSER_CHANNEL || undefined,
    baseURL: 'http://127.0.0.1:5173',
    screenshot: 'only-on-failure',
  },
})
