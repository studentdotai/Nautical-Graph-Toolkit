# Strict Red-Green-Refactor & Behavioral Boundary Testing

## Table of Contents
1. [The Red-Green-Refactor State Machine](#1-the-red-green-refactor-state-machine)
2. [Testing Public Module Boundaries vs. Private Internals](#2-testing-public-module-boundaries-vs-private-internals)
3. [Test Doubles Decision Matrix: Fakes vs. Stubs vs. Mocks](#3-test-doubles-decision-matrix-fakes-vs-stubs-vs-mocks)
4. [Python & Django (`pytest-django` + `factory_boy`) Patterns](#4-python--django-pytest-django--factory_boy-patterns)
5. [TypeScript & Angular (`Vitest` + `TestBed`) Patterns](#5-typescript--angular-vitest--testbed-patterns)
6. [Dart & Flutter (`flutter_test` + Widget/Bloc) Patterns](#6-dart--flutter-flutter_test--widgetbloc-patterns)
7. [Parameterized & Property-Based Boundary Testing](#7-parameterized--property-based-boundary-testing)

---

## 1. The Red-Green-Refactor State Machine

Test-Driven Development is a design and feedback discipline, not a post-hoc coverage chore. Follow this exact 3-step loop:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. RED: Write a small test for the next observable behavior.            │
│    Run test runner -> Confirm it FAILS for the expected reason.         │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. GREEN: Write the minimum production code required to pass the test.  │
│    Run test runner -> Confirm 100% of tests PASS.                       │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. REFACTOR: Deepen module boundaries, remove duplication, clarify      │
│    names. Run test runner after each micro-step -> Stay GREEN.          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why Watching the Test Fail (`RED`) Is Mandatory
A test you have never seen fail is a test you cannot trust. Watching the `RED` phase proves:
1. The test is actually discovered and executed by the runner.
2. The assertion is wired to the real code path (not short-circuited by an early return or tautological mock).
3. The failure message is diagnostic enough that a future developer can tell why the test broke without opening a debugger.

---

## 2. Testing Public Module Boundaries vs. Private Internals

Align your test surface with John Ousterhout's **Deep Module** principle: attach tests to the stable public interface of a module so internal data structures and private helper functions can be refactored freely without touching a single test line.

| Practice | Brittle Implementation-Coupled Test (Reject) | Resilient Behavioral Test (Adopt) |
| :--- | :--- | :--- |
| **Target Subject** | Calls `service._calculate_prorated_tax_buckets()` directly | Calls `subscribe_organization(plan=..., billing_anchor=...)` and inspects resulting `Invoice` |
| **State Inspection** | Asserts `component['internalCacheMap'].size === 3` | Asserts rendered DOM text and that a second call does not trigger a duplicate HTTP request |
| **Collaboration Check** | `mock_repo.save.assert_called_once_with(expected_orm_obj)` | Queries the test database (`Invoice.objects.get(...)`) and asserts persisted field values |

---

## 3. Test Doubles Decision Matrix: Fakes vs. Stubs vs. Mocks

Prefer **Real Implementations** first, **In-Memory Fakes** second, **Stubs** third, and **Interaction Mocks (`Mock` / `MagicMock`)** only as a last resort:

| Test Double Type | Definition | When to Use | When to Avoid |
| :--- | :--- | :--- | :--- |
| **Fake** | Working in-memory implementation (`FakePaymentGateway`, SQLite/Postgres test transaction) | Repositories, payment gateways, object storage (`S3`), clock providers | Never avoid—fakes provide highest behavioral fidelity with sub-millisecond speed |
| **Stub** | Returns canned responses for specific inputs (`httpx.MockTransport`) | Simulating third-party HTTP responses (`503`, rate-limit `429`, malformed JSON) | Avoid stubbing internal domain services inside your own bounded context |
| **Spy / Mock** | Records calls made to it for `assert_called_with` verification | Verifying an irreversible external side effect occurred (e.g., audit webhook emitted once) | Never use on read queries, ORM managers, or internal collaborators |

---

## 4. Python & Django (`pytest-django` + `factory_boy`) Patterns

### 1. Explicit Factory Traits Over Megafixtures
Avoid opaque `conftest.py` fixtures that silently create 15 interconnected models. Use `factory_boy` with explicit **traits** so every test states only the attributes relevant to its assertion:

```python
# apps/billing/tests/factories.py
import factory
from decimal import Decimal
from django.utils import timezone
from apps.billing.models import Invoice

class InvoiceFactory(factory.django.DjangoModelFactory):
    class Meta:
        model = Invoice

    organization = factory.SubFactory("apps.iam.tests.factories.OrganizationFactory")
    currency = "USD"
    total_amount = Decimal("100.00")
    status = Invoice.Status.DRAFT

    class Params:
        overdue = factory.Trait(
            status=Invoice.Status.ISSUED,
            due_date=factory.LazyFunction(lambda: timezone.now().date() - timezone.timedelta(days=15)),
        )
```

### 2. Query Count & Locking Verification (`django_assert_max_num_queries`)
Lock in N+1 prevention inside selector tests:

```python
@pytest.mark.django_db
def test_list_organization_invoices_executes_constant_queries(django_assert_max_num_queries):
    org = OrganizationFactory()
    InvoiceFactory.create_batch(10, organization=org, with_line_items=True)

    # Regardless of whether 2 or 10 invoices exist, query count must stay <= 2 (main query + prefetch)
    with django_assert_max_num_queries(2):
        results = list(list_invoices_for_organization(organization_id=org.id))

    assert len(results) == 10
```

---

## 5. TypeScript & Angular (`Vitest` + `TestBed`) Patterns

### Testing Signal-Based Facades & Components Deterministically
```typescript
import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { CartPricingFacade } from './cart-pricing.facade';

describe('CartPricingFacade', () => {
  let facade: CartPricingFacade;
  let httpMock: HttpTestingController;

  beforeEach(() => {
    TestBed.configureTestingModule({
      providers: [CartPricingFacade, provideHttpClient(), provideHttpClientTesting()],
    });
    facade = TestBed.inject(CartPricingFacade);
    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify(); // Fails test immediately if any unexpected HTTP request was fired
  });

  it('computes discounted total signal after promo code validation succeeds', async () => {
    const promise = facade.applyPromoCode('SPRING25');

    const req = httpMock.expectOne('/api/v1/cart/promo-codes');
    expect(req.request.method).toBe('POST');
    req.flush({ code: 'SPRING25', discountCents: 2500, totalCents: 7500 });

    await promise;
    expect(facade.discountCents()).toBe(2500);
    expect(facade.formattedTotal()).toBe('$75.00');
  });
});
```

---

## 6. Dart & Flutter (`flutter_test` + Widget/Bloc) Patterns

### Testing Asynchronous State Transitions & Golden/Semantic Trees
```dart
import 'package:bloc_test/bloc_test.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('SubscriptionCheckoutCubit', () {
    late FakeBillingRepository fakeRepository;

    setUp(() {
      fakeRepository = FakeBillingRepository();
    });

    blocTest<SubscriptionCheckoutCubit, CheckoutState>(
      'emits [submitting, succeeded] when idempotent charge completes',
      build: () => SubscriptionCheckoutCubit(repository: fakeRepository),
      act: (cubit) => cubit.confirmPurchase(planId: 'pro_annual'),
      expect: () => [
        const CheckoutState.submitting(),
        isA<CheckoutSucceeded>().having((s) => s.planId, 'planId', 'pro_annual'),
      ],
    );
  });
}
```

---

## 7. Parameterized & Property-Based Boundary Testing

Whenever testing pure validation, parsers, tax/currency math, or date-range calculations, combine **parameterized table tests** with **property-based testing** (`hypothesis` in Python, `fast-check` in TypeScript, `glados` in Dart):

```python
import pytest
from decimal import Decimal
from hypothesis import given, strategies as st
from apps.billing.domain import allocate_amount_across_installments

@pytest.mark.parametrize(
    ("total", "parts", "expected"),
    [
        (Decimal("10.00"), 3, [Decimal("3.34"), Decimal("3.33"), Decimal("3.33")]),
        (Decimal("0.01"), 3, [Decimal("0.01"), Decimal("0.00"), Decimal("0.00")]),
    ],
)
def test_allocate_installments_handles_penny_remainders(total, parts, expected):
    assert allocate_amount_across_installments(total, parts) == expected

@given(
    cents=st.integers(min_value=0, max_value=10_000_000),
    parts=st.integers(min_value=1, max_value=60),
)
def test_allocate_installments_preserves_exact_sum_invariant(cents: int, parts: int):
    total = Decimal(cents) / Decimal(100)
    buckets = allocate_amount_across_installments(total, parts)
    assert len(buckets) == parts
    assert sum(buckets) == total  # Zero penny creation or destruction invariant
```
