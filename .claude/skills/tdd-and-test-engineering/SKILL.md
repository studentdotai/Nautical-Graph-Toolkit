---
name: tdd-and-test-engineering
description: >-
  Drives features and bug fixes with strict Red-Green-Refactor TDD, behavior-focused unit,
  integration, contract and E2E tests, and anti-flakiness practices, using the project's own
  test runner. Use when writing tests, implementing a feature test-first, or eliminating
  flaky tests and brittle mocks. Do not use for architecture ADRs (use
  software-architecture-and-design) or root-cause tracing before a reproduction exists (use
  systematic-debugging-and-rca).
---

# TDD and Test Engineering

> [!IMPORTANT]
> **Critical Testing Overrides (The Iron Laws of TDD)**
> 1. **No Production Code Without a Failing Test First**: Never write implementation code and "backfill" tests afterward. Write the failing test (`RED`), watch it fail for the expected behavioral reason, write the minimal code to pass (`GREEN`), and clean up (`REFACTOR`).
> 2. **Test Public Module Behavior, Never Private Implementation**: Assert observable outputs, state transitions, and boundary side effects. Never mock private methods, inspect internal `_private` signals/fields, or assert exact internal call sequences when outcome state suffices.
> 3. **Never Mock What You Do Not Own**: Do not mock raw `requests`, `HttpClient`, `Dio`, or third-party SDK classes directly in domain tests. Wrap external dependencies in your own thin adapter or fake at the transport boundary (`httpx.MockTransport`, `HttpTestingController`, fake repository).
> 4. **Zero Tolerance for Sleep-Based Synchronization**: `time.sleep()`, `setTimeout`, and `page.waitForTimeout()` are strictly forbidden in test suites. Always synchronize on deterministic clocks, explicit promises/futures, or web-first condition assertions.

---

## When to Use & Scope Boundaries

Use this skill whenever implementing new behavior, locking in regression coverage for a bug, auditing test suite quality/CRAP scores, or authoring E2E Playwright journeys.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Driving features via Red-Green-Refactor, unit/integration tests, or Playwright E2E | **Stay in `tdd-and-test-engineering`** |
| Pressure-testing Agent Skills (`SKILL.md`) with subagents via Red-Green-Refactor | Delegate to `skill-architect` |
| Designing deep module boundaries, ADRs, or OpenAPI contracts prior to coding | Delegate to `software-architecture-and-design` |
| Isolating an unknown production bug before you know what test to write | Delegate to `systematic-debugging-and-rca` |
| Auditing PR diffs across security, N+1, and maintainability axes | Delegate to `code-review-and-delivery` |

---

## Core Workflow

### Phase 1: Select the Right Test Tier & Boundary
Before creating a test file, select the narrowest test tier that provides high-confidence behavioral verification. Use the project's own test runner, test layout and commands from `dev/rules/WORKFLOW.md` (or the root `CLAUDE.md` / `AGENTS.md` Quick Commands); the tools below are examples per stack, not requirements:

| Test Tier | Target Ratio | Example Tooling | What to Use Real vs. Fake |
| :--- | :--- | :--- | :--- |
| **1. Domain / Unit** | ~65% | `pytest`, `Vitest`, `flutter test` | Real domain objects/services; fake external I/O adapters and clocks |
| **2. Integration / Slice** | ~25% | `pytest-django` (real Postgres), Angular `TestBed` + `HttpTestingController`, Flutter Widget test | Real database constraints / component templates; fake third-party HTTP gateways |
| **3. E2E / Critical Journey** | ~10% | Playwright (`@playwright/test`), Flutter `integration_test` | Real full stack (Django + Angular + DB); sandboxed payment/email sinks |

### Phase 2: Execute the Strict Red-Green-Refactor Cycle
Follow this loop for every single behavioral increment:

1. **RED — Write One Failing Behavioral Test**:
   - Name the test after the business rule: `test_settle_invoice_rejects_partial_payment_when_policy_requires_full_balance`.
   - Structure with **Arrange – Act – Assert** (given/when/then) separated by single blank lines.
   - **Execute the project's test command immediately**. Verify it fails with an assertion error or missing symbol—not a syntax or import typo.
2. **GREEN — Write the Minimal Code to Pass**:
   - Implement only enough production logic to satisfy the current failing test.
   - Resist adding speculative branches for future requirements not yet covered by a test.
   - Re-run the test command and confirm it turns green.
3. **REFACTOR — Deepen the Design Under Green Protection**:
   - Eliminate duplication, extract domain value objects, improve naming, and pull complexity downward while keeping all tests green.

### Phase 3: Apply Stack-Specific Idiomatic Testing Patterns
The examples below cover Python/Django, TypeScript/Angular and Dart/Flutter. For any other stack, apply the same shape (behavior-named test, real domain objects, fakes only at I/O boundaries) in the project's language and framework.

#### 1. Python / Django (`pytest` + `pytest-django` + `factory_boy`)
Test services and selectors against a real test database transaction to catch `IntegrityError`, `CheckConstraint`, and `select_for_update` bugs that mocks hide:

```python
import pytest
from decimal import Decimal
from apps.billing.services import settle_invoice
from apps.billing.exceptions import OverpaymentNotAllowedError
from apps.billing.tests.factories import InvoiceFactory

@pytest.mark.django_db
def test_settle_invoice_raises_when_amount_exceeds_open_balance():
    invoice = InvoiceFactory(status="ISSUED", total_cents=10_000, paid_cents=0)

    with pytest.raises(OverpaymentNotAllowedError, match="exceeds open balance"):
        settle_invoice(
            invoice_id=invoice.id,
            payment_reference="pay_ref_001",
            amount=Decimal("150.00"),
        )

    invoice.refresh_from_db()
    assert invoice.status == "ISSUED"
```

#### 2. TypeScript / Angular (`Vitest` / `TestBed` + Accessible Harnesses)
Query components by accessible roles (`getByRole`) rather than fragile CSS classes, and verify HTTP contracts with `provideHttpClientTesting()`:

```typescript
it('disables submit button and renders problem details when settlement fails', async () => {
  TestBed.configureTestingModule({
    imports: [InvoiceSettlementComponent],
    providers: [provideHttpClient(), provideHttpClientTesting()],
  });
  const fixture = TestBed.createComponent(InvoiceSettlementComponent);
  const httpMock = TestBed.inject(HttpTestingController);
  fixture.detectChanges();

  const submitBtn = fixture.nativeElement.querySelector('button[type="submit"]');
  submitBtn.click();

  const req = httpMock.expectOne('/api/v1/invoices/inv_123/settlement');
  req.flush(
    { title: 'Validation Failed', status: 422, detail: 'Amount exceeds balance' },
    { status: 422, statusText: 'Unprocessable Content' },
  );
  fixture.detectChanges();

  expect(fixture.nativeElement.querySelector('[role="alert"]').textContent)
    .toContain('Amount exceeds balance');
  httpMock.verify();
});
```

#### 3. Dart / Flutter (`flutter_test` + Fake Repositories)
Prefer lightweight **in-memory Fake implementations** of your `abstract interface class` repositories over 40 lines of `when(() => mock.method()).thenAnswer(...)` boilerplate:

```dart
testWidgets('renders error banner when invoice settlement returns ConflictFailure', (tester) async {
  final fakeRepo = FakeInvoiceRepository(
    nextSettlementResult: const Result.err(ConflictResolutionFailure('v2')),
  );

  await tester.pumpWidget(
    ProviderScope(
      overrides: [invoiceRepositoryProvider.overrideWithValue(fakeRepo)],
      child: const MaterialApp(home: InvoiceSettlementScreen(invoiceId: 'inv_1')),
    ),
  );

  await tester.tap(find.byRole(SemanticsRole.button, name: 'Settle Invoice'));
  await tester.pumpAndSettle();

  expect(find.textContaining('updated by another user'), findsOneWidget);
});
```

### Phase 4: Audit for Anti-Patterns & CRAP Score
Before finalizing the test suite, verify that high-complexity functions have proportional branch coverage (keeping the **Change Risk Anti-Patterns / CRAP score** < 30) and zero flaky timing dependencies.

For code that parses untrusted input or enforces security and money rules, go beyond examples: add Hypothesis properties (never escapes root, nothing lost, only documented errors), schedule Atheris fuzz campaigns for parsers, and run mutmut on the guard modules to find assertions nobody wrote. See [fuzzing-and-mutation-testing.md](references/fuzzing-and-mutation-testing.md).

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide below based on the testing sub-task at hand:

| Reference File | Read When... |
| :--- | :--- |
| [references/tdd-red-green-refactor.md](references/tdd-red-green-refactor.md) | Executing Red-Green-Refactor cycles, designing test fixtures/factories, or configuring `pytest`, Angular `Vitest`/`TestBed`, and `flutter test` suites. |
| [references/test-anti-patterns-and-smells.md](references/test-anti-patterns-and-smells.md) | Refactoring brittle mocks, fixing intermittent/flaky CI failures, eliminating assertion roulette, or lowering high CRAP scores. |
| [references/e2e-playwright-patterns.md](references/e2e-playwright-patterns.md) | Writing or debugging Playwright end-to-end tests, Page Objects, storageState auth caching, or deterministic network synchronization. |
| [references/fuzzing-and-mutation-testing.md](references/fuzzing-and-mutation-testing.md) | Writing property-based tests for parsers and validators, setting up Atheris fuzzing, running mutmut to find untested logic, or triaging a shrunk counterexample or fuzz crash. |

---

## Common Gotchas & Anti-Patterns

1. **The Mock Mirror (Testing the Mock, Not the Code)**: Setting up a mock to return `X`, calling a pass-through function, and asserting it returned `X`. If SQL constraints, serializers, or state reducers are mocked out, the test proves nothing about production behavior.
2. **Overspecified Interaction Assertions (`assert_called_once_with`)**: Asserting exact internal helper calls causes every internal refactoring to break tests even when external behavior is unchanged. Use state verification whenever possible; reserve interaction verification strictly for external side-effect gateways (e.g., payment charge or email dispatch).
3. **Shared Mutable Fixture State**: Defining module-level dictionaries, lists, or singleton database records mutated across tests, causing test pass/fail order dependency (`pytest --randomly` catches this immediately).
4. **Wall-Clock & Timezone Flakiness**: Calling `datetime.now()`, `Date.now()`, or `DateTime.now()` directly in assertions, causing failures at UTC midnight or month boundaries. Always freeze time (`time-machine` / `freezegun` in Python, `vi.useFakeTimers()` in TS, `clock` package in Dart).
5. **Logic Inside Tests**: Writing `for` loops, `if/else` conditionals, or string concatenation recipes inside a test body to compute expected values—often duplicating the exact bug present in the production code. Use concrete literal expected values.

---

## Verification & Completion Checklist

- [ ] **Red-to-Green Proven**: Every new test was observed failing for the expected behavioral reason before the production fix/feature was applied.
- [ ] **Zero Sleep Calls**: No `sleep()`, `waitForTimeout()`, or arbitrary millisecond delays exist in the diff.
- [ ] **Order Independence**: Running the test file in random order (`pytest --randomly` or `vitest --sequence.shuffle`) passes 100% of the time.
- [ ] **Negative & Boundary Coverage**: Tests cover not only the happy path but also boundary edges (`0`, `-1`, empty collections, unauthorized tenant access, concurrent `409 Conflict`).
- [ ] **Full Suite Green**: All targeted unit, integration, and E2E commands execute cleanly with no new warnings and no leaked async handles.
