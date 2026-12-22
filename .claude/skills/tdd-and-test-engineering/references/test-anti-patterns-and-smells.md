# Test Anti-Patterns, Smells, Flakiness Elimination, and CRAP Scores

## Table of Contents
1. [Catalog of High-Severity Test Anti-Patterns](#1-catalog-of-high-severity-test-anti-patterns)
2. [Anti-Pattern 1: Mocking What You Do Not Own](#2-anti-pattern-1-mocking-what-you-do-not-own)
3. [Anti-Pattern 2: Time, Randomness & Concurrency Flakiness](#3-anti-pattern-2-time-randomness--concurrency-flakiness)
4. [Anti-Pattern 3: Mystery Guest & Assertion Roulette](#4-anti-pattern-3-mystery-guest--assertion-roulette)
5. [Anti-Pattern 4: Test-Only Hooks in Production Code](#5-anti-pattern-4-test-only-hooks-in-production-code)
6. [Using the CRAP Score to Prioritize Missing Tests](#6-using-the-crap-score-to-prioritize-missing-tests)
7. [Flaky Test Triage & Quarantine Protocol](#7-flaky-test-triage--quarantine-protocol)

---

## 1. Catalog of High-Severity Test Anti-Patterns

Use this diagnostic table when reviewing test suites or investigating false-positive/false-negative test failures:

| Test Smell | Symptom | Why It Hurts | Structural Fix |
| :--- | :--- | :--- | :--- |
| **The Liar (Evergreen Test)** | Async assertion missing `await`, or `try/catch` swallowing exceptions inside test | Passes even when production code throws or fails | Enable ESLint `vitest/valid-expect`, `@typescript-eslint/no-floating-promises`, and fail on unhandled rejections |
| **The Mockery** | Test contains 7+ `@patch` decorators or mocks out the database/serializer under test | Tests the wiring of mocks rather than real runtime behavior | Replace internal mocks with real domain objects and a single boundary fake |
| **Overspecified Software** | `mock.assert_called_once_with(exact_sql_string)` | Breaks on every harmless code cleanup | Assert post-condition state instead of call arguments |
| **Mystery Guest** | Test relies on pre-seeded rows in `initial_data.json` or environment variables defined 500 lines away | Impossible to see why expected values match inputs | Make every cause-and-effect attribute explicit in the test's `Arrange` block |
| **Assertion Roulette** | Single 150-line test asserting 18 unrelated behaviors | When line 4 fails, assertions 5–18 never run and root cause is obscured | Split into focused behavioral tests or use parameterized cases |

---

## 2. Anti-Pattern 1: Mocking What You Do Not Own

When you mock a third-party library (`stripe.PaymentIntent.create`, `boto3.client`, `requests.post`, `Dio.get`) directly across 40 test files:
1. If the library upgrades and changes parameter semantics or exception hierarchy, your 40 mocked tests stay **100% green** while production crashes immediately.
2. Every test file duplicates low-level library structures.

### Refactoring to an Owned Adapter + Contract Fake
```python
# BAD: Patching third-party SDK internals directly inside domain service tests
@patch("stripe.PaymentIntent.create")
def test_charge_customer(mock_stripe_create):
    mock_stripe_create.return_value = MagicMock(id="pi_123", status="succeeded")
    ...

# GOOD: Define an owned Protocol/Interface and provide a deterministic Fake
class PaymentGateway(Protocol):
    def authorize_and_capture(self, *, amount_cents: int, currency: str, idempotency_key: str) -> ChargeReceipt: ...

class FakePaymentGateway:
    def __init__(self, *, should_decline: bool = False) -> None:
        self.should_decline = should_decline
        self.recorded_charges: list[dict[str, object]] = []

    def authorize_and_capture(self, *, amount_cents: int, currency: str, idempotency_key: str) -> ChargeReceipt:
        if self.should_decline:
            raise CardDeclinedError(code="insufficient_funds")
        self.recorded_charges.append({"amount_cents": amount_cents, "key": idempotency_key})
        return ChargeReceipt(provider_id=f"ch_fake_{len(self.recorded_charges)}", settled=True)
```
Then write **one dedicated contract test** for `StripePaymentGatewayAdapter` using recorded HTTP fixtures (`vcrpy` / `httpx.MockTransport` / Stripe Mock Server).

---

## 3. Anti-Pattern 2: Time, Randomness & Concurrency Flakiness

Flaky tests destroy engineering trust. Eliminate the 4 primary sources of non-determinism:

### 1. Wall-Clock Time Drift
```python
# BAD: Fails when test crosses a second boundary or runs on UTC midnight
token = issue_short_lived_token(ttl_seconds=60)
assert token.expires_at == timezone.now() + timedelta(seconds=60)

# GOOD: Freeze clock deterministically with time_machine (pytest)
import time_machine

@time_machine.travel("2026-11-02T12:00:00Z", tick=False)
def test_issue_short_lived_token_sets_exact_expiration():
    token = issue_short_lived_token(ttl_seconds=60)
    assert token.expires_at.isoformat() == "2026-11-02T12:01:00+00:00"
```

### 2. Unordered Database Queries
PostgreSQL does not guarantee row order when `ORDER BY` is omitted—even if small local tables usually return rows in insertion order.
- **Fix**: Either add an explicit deterministic `.order_by("created_at", "id")` in the production selector or compare sets/unordered collections when order is not part of the contract.

### 3. Leaked Timers & Unawaited Microtasks (Angular / Flutter)
- **Angular (`Vitest` / `TestBed`)**: Always flush pending reactive effects with `TestBed.flushEffects()` and clear fake timers with `vi.useRealTimers()` in `afterEach`.
- **Flutter (`flutter_test`)**: Never leave periodic `Timer.periodic` running after widget disposal; `testWidgets` will fail with `A Timer is still pending even after the widget tree was disposed`.

---

## 4. Anti-Pattern 3: Mystery Guest & Assertion Roulette

### Eliminating the Mystery Guest
```python
# BAD (Mystery Guest): Where did "USD", 5000, or the "VIP" tier discount come from?
def test_calculate_shipping(seeded_vip_customer):
    fee = calculate_shipping_fee(seeded_vip_customer)
    assert fee == Decimal("0.00")

# GOOD (Self-Contained Arrange): Cause and effect are 100% visible in 5 lines
def test_calculate_shipping_waives_fee_for_orders_above_free_shipping_threshold():
    customer = CustomerFactory(tier="STANDARD")
    order = OrderFactory(customer=customer, subtotal_amount=Decimal("150.00"))

    fee = calculate_shipping_fee(order=order, free_threshold=Decimal("100.00"))

    assert fee == Decimal("0.00")
```

---

## 5. Anti-Pattern 4: Test-Only Hooks in Production Code

Never pollute production classes with `if settings.TESTING:`, `isTestMode: boolean`, or `resetForTesting()` methods that create divergent execution paths between test and production.
- If a module is hard to test without adding a test hook, **the module boundary is poorly designed** (typically mixing I/O construction with domain logic).
- **Fix**: Inject the collaborator (clock, transport, storage) through the constructor or function keyword argument with a production default.

---

## 6. Using the CRAP Score to Prioritize Missing Tests

100% line coverage across trivial getters is useless while a 45-branch billing state machine sits at 50% coverage. Measure test adequacy using the **Change Risk Anti-Patterns (CRAP)** formula:

$$\text{CRAP}(m) = \text{comp}(m)^2 \times \left(1 - \frac{\text{cov}(m)}{100}\right)^3 + \text{comp}(m)$$

Where $\text{comp}(m)$ is the cyclomatic complexity of method $m$ and $\text{cov}(m)$ is its branch coverage percentage.

| Cyclomatic Complexity | Required Branch Coverage to Keep $\text{CRAP} < 30$ | Action if Exceeded |
| :--- | :--- | :--- |
| $1 - 5$ | $0\%$ | Simple enough that basic happy-path tests suffice |
| $10$ | $\ge 42\%$ | Add parameterized edge-case tests |
| $20$ | $\ge 71\%$ | Add branch tests **and** decompose method into smaller pure functions |
| $> 30$ | **Impossible** ($\text{CRAP} > 30$ even at $100\%$ coverage!) | **Mandatory Refactoring**: Cyclomatic complexity $> 30$ cannot be made safe by tests alone |

---

## 7. Flaky Test Triage & Quarantine Protocol

When a test fails intermittently in CI:
1. **Reproduce Locally Under Stress**:
   - Python: `pytest path/to/test.py --count=50 --randomly-seed=last`
   - Playwright: `npx playwright test path/to/spec.ts --repeat-each=30 --workers=4`
   - Flutter: `flutter test path/to/test.dart --concurrency=8`
2. **Never Blindly Add `retries: 3` to Mask a Bug**: Retries hide real race conditions in production code (such as unawaited async writes or missing database locks).
3. **Fix or Quarantine Within 24 Hours**: Fix the root synchronization bug immediately, or move the test to a tracked quarantine suite with an assigned owner issue.
