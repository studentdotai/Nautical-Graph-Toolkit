# End-to-End Playwright Patterns for Full-Stack Applications

## Table of Contents
1. [E2E Architecture & Scope Discipline](#1-e2e-architecture--scope-discipline)
2. [Accessible Locator Hierarchy (Resilient Selectors)](#2-accessible-locator-hierarchy-resilient-selectors)
3. [Deterministic Synchronization (Banning `waitForTimeout`)](#3-deterministic-synchronization-banning-waitfortimeout)
4. [Fast Authentication Reuse with `storageState`](#4-fast-authentication-reuse-with-storagestate)
5. [Composable Page Objects & Custom Fixtures](#5-composable-page-objects--custom-fixtures)
6. [Data Isolation & Backend Seeding for Parallel Workers](#6-data-isolation--backend-seeding-for-parallel-workers)
7. [Production `playwright.config.ts` Blueprint](#7-production-playwrightconfigts-blueprint)

---

## 1. E2E Architecture & Scope Discipline

End-to-End (E2E) browser tests verify that the Angular frontend, Django API, authentication middleware, and PostgreSQL database integrate seamlessly across critical user journeys. Because E2E tests are 50–100x slower than unit tests:
- **Do test**: Login/MFA flows, checkout/billing settlement, tenant permission isolation, critical multi-step wizards, and SSR hydration integrity.
- **Do NOT test in E2E**: 25 permutations of form field regex validation (cover those in Angular component or `pytest` serializer unit tests).

---

## 2. Accessible Locator Hierarchy (Resilient Selectors)

Never couple Playwright tests to internal CSS utility classes (`.btn-primary`, `.mt-4 > div:nth-child(2)`) or Angular implementation tags (`app-invoice-row`). Select elements the way a user and screen reader perceive the page:

| Priority | Locator Method | Example | Rationale |
| :--- | :--- | :--- | :--- |
| **1 (Best)** | `page.getByRole()` | `page.getByRole('button', { name: 'Settle Invoice' })` | Verifies both functional presence and ARIA accessibility compliance simultaneously |
| **2** | `page.getByLabel()` | `page.getByLabel('Payment Reference')` | Ensures form controls are properly associated with `<label>` elements |
| **3** | `page.getByPlaceholder()` / `getByText()` | `page.getByText('INV-2026-0042')` | Verifies user-visible copy |
| **4 (Fallback)** | `page.getByTestId()` | `page.getByTestId('invoice-ledger-chart')` | Reserve for dynamic canvases, charts, or non-semantic containers |
| **Forbidden** | XPath / CSS chains | `page.locator('div.card > ul > li:first-child button')` | Breaks on any layout or styling adjustment |

---

## 3. Deterministic Synchronization (Banning `waitForTimeout`)

Hardcoded sleeps (`await page.waitForTimeout(2000)`) are the #1 cause of slow, flaky E2E suites: they are too short when CI CPU is contended and wastefully slow when the server responds in 30ms.

| Flaky Pattern (Forbidden) | Deterministic Replacement (Required) |
| :--- | :--- |
| `await page.click('#save'); await page.waitForTimeout(1000);` | `await page.getByRole('button', { name: 'Save' }).click(); await expect(page.getByRole('status')).toHaveText('Saved');` |
| `const text = await locator.textContent(); expect(text).toBe('Paid');` | `await expect(locator).toHaveText('Paid');` (Auto-retries until timeout!) |
| Waiting blindly for an API call after navigation | `const responsePromise = page.waitForResponse('/api/v1/invoices*'); await button.click(); await responsePromise;` |

---

## 4. Fast Authentication Reuse with `storageState`

Never log in through the UI login form before every single test. Authenticate **once** in a setup project via API or UI, persist cookies/localStorage to `.auth/member.json`, and reuse it across all worker processes:

```typescript
// e2e/auth.setup.ts
import { test as setup, expect } from '@playwright/test';

const authFile = 'playwright/.auth/org-admin.json';

setup('authenticate as organization admin', async ({ request, page }) => {
  // Fast API login against Django auth endpoint
  const response = await request.post('/api/v1/auth/session', {
    data: {
      email: process.env.E2E_ADMIN_EMAIL!,
      password: process.env.E2E_ADMIN_PASSWORD!,
    },
  });
  expect(response.ok()).toBeTruthy();

  // Verify session works in browser context and persist state
  await page.goto('/dashboard');
  await expect(page.getByRole('heading', { name: 'Organization Overview' })).toBeVisible();
  await page.context().storageState({ path: authFile });
});
```

---

## 5. Composable Page Objects & Custom Fixtures

Encapsulate page structure and multi-step interactions inside typed Page Objects injected via Playwright `test.extend` fixtures. Keep `expect()` assertions inside the test spec (or explicit `expect*` methods) so test intent stays clear:

```typescript
// e2e/pages/invoice-detail.page.ts
import { type Locator, type Page, expect } from '@playwright/test';

export class InvoiceDetailPage {
  readonly settleButton: Locator;
  readonly amountInput: Locator;
  readonly referenceInput: Locator;
  readonly confirmDialogButton: Locator;
  readonly statusBadge: Locator;
  readonly problemAlert: Locator;

  constructor(private readonly page: Page) {
    this.settleButton = page.getByRole('button', { name: 'Record Settlement' });
    this.amountInput = page.getByLabel('Settlement Amount (USD)');
    this.referenceInput = page.getByLabel('Payment Reference');
    this.confirmDialogButton = page.getByRole('dialog').getByRole('button', { name: 'Confirm Settlement' });
    this.statusBadge = page.getByTestId('invoice-status-badge');
    this.problemAlert = page.getByRole('alert');
  }

  async goto(invoiceId: string): Promise<void> {
    await this.page.goto(`/billing/invoices/${invoiceId}`);
  }

  async submitSettlement(amount: string, reference: string): Promise<void> {
    await this.settleButton.click();
    await this.amountInput.fill(amount);
    await this.referenceInput.fill(reference);
    await this.confirmDialogButton.click();
  }
}

// e2e/fixtures.ts
import { test as base } from '@playwright/test';
import { InvoiceDetailPage } from './pages/invoice-detail.page';

type BillingFixtures = {
  invoiceDetailPage: InvoiceDetailPage;
};

export const test = base.extend<BillingFixtures>({
  invoiceDetailPage: async ({ page }, use) => {
    await use(new InvoiceDetailPage(page));
  },
});
export { expect } from '@playwright/test';
```

### Clean E2E Spec Consuming the Fixture
```typescript
// e2e/specs/invoice-settlement.spec.ts
import { test, expect } from '../fixtures';

test('settling full balance transitions invoice status to PAID', async ({
  invoiceDetailPage,
  request,
}) => {
  // Seed isolated invoice for this worker via test-only API factory endpoint
  const seedRes = await request.post('/api/internal/e2e/seed-invoice', {
    data: { total_cents: 25000, currency: 'USD' },
  });
  const { invoice_id } = await seedRes.json();

  await invoiceDetailPage.goto(invoice_id);
  await expect(invoiceDetailPage.statusBadge).toHaveText('ISSUED');

  await invoiceDetailPage.submitSettlement('250.00', 'ch_wire_99812');

  await expect(invoiceDetailPage.statusBadge).toHaveText('PAID');
});
```

---

## 6. Data Isolation & Backend Seeding for Parallel Workers

When Playwright runs with `workers: 4`, four browsers hit the Django backend simultaneously. If Test A deletes all invoices while Test B counts invoices in the same organization, the suite will flake constantly.

- **Rule 1 (Tenant-Per-Worker or Entity-Per-Test Isolation)**: Every test (or parallel `testInfo.parallelIndex` worker) creates its own isolated `Organization` or uniquely identified resource via a fast API seeding fixture.
- **Rule 2 (Never Assert Fixed Global Counts)**: Instead of `await expect(page.getByRole('row')).toHaveCount(5)` against a shared table, filter by the unique reference created in the current test (`page.getByRole('row', { name: uniqueInvoiceNumber })`).

---

## 7. Production `playwright.config.ts` Blueprint

```typescript
import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './e2e/specs',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 4 : undefined,
  reporter: [['html', { open: 'never' }], ['list']],
  use: {
    baseURL: process.env.E2E_BASE_URL ?? 'http://localhost:4200',
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
  },
  projects: [
    { name: 'setup', testMatch: /.*\.setup\.ts/ },
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        storageState: 'playwright/.auth/org-admin.json',
      },
      dependencies: ['setup'],
    },
  ],
});
```
