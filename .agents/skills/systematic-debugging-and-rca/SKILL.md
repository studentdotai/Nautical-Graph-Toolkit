---
name: systematic-debugging-and-rca
description: >-
  Finds root causes with a 4-phase scientific method: reproduce and trace, compare patterns,
  test one hypothesis at a time, then fix with a failing test. Use when investigating bugs,
  exceptions, silent data corruption, regressions, race conditions or CI and production
  failures. Do not use for greenfield feature design (use software-architecture-and-design)
  or routine formatting changes.
---

# Systematic Debugging and Root-Cause Analysis (RCA)

> [!IMPORTANT]
> **Critical Debugging Overrides (The Iron Laws of Root-Cause Investigation)**
> 1. **No Fixes Without Root Cause First**: Never apply speculative "shotgun" edits, null-coalescing band-aids (`?.`), or blind `try/except: pass` blocks hoping a failure disappears. You must prove **why** the invariant broke before writing a fix.
> 2. **Change One Variable at a Time**: When testing a hypothesis, modify only a single variable or instrumentation point. If a change does not produce the predicted diagnostic output, **revert it immediately** before testing the next hypothesis.
> 3. **Fix Where the Invariant Originated, Not Where It Exploded**: A `KeyError`, `TypeError: Cannot read properties of undefined`, or `Null check operator used on a null value` is the symptom site. Trace backward up the call chain to the boundary that admitted corrupt state.
> 4. **The Three-Strike Escalation Rule**: If 3 consecutive hypotheses fail to explain or resolve the bug, **STOP coding**. Step back, question your mental model of which code path is executing, verify environment/build assumptions, or escalate with a structured diagnostic summary.

---

## When to Use & Scope Boundaries

Activate this skill whenever any test fails unexpectedly, an exception stack trace is reported, UI state desynchronizes, or a regression appears across any layer of the stack.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Reproducing bugs, tracing cross-stack failures, running `git bisect`, or writing RCAs | **Stay in `systematic-debugging-and-rca`** |
| Expanding test suites or driving new features via Red-Green-Refactor | Delegate to `tdd-and-test-engineering` |
| Redesigning module boundaries or authoring an ADR after an architectural flaw is found | Delegate to `software-architecture-and-design` |
| Auditing a completed fix PR for security, N+1, and branch hygiene | Delegate to `code-review-and-delivery` |
| Eliminating ORM N+1 query loops, tuning PostgreSQL indexes, or optimizing migrations | Delegate to `django-backend-architect` |

---

## Core Workflow: The 4-Phase Scientific Debugging Protocol

### Phase 1: Reproduce & Trace Across Stack Boundaries
1. **Read the Complete Error Output Verbatim**: Inspect the exact exception type, message, file path, line number, SQL query, or HTTP status payload. Never skim only the bottom line of a chained traceback (`raise ... from exc`).
2. **Establish a Deterministic Reproduction**:
   - Capture the exact input payload, tenant/user state, URL, or CLI command that triggers the bug reliably.
   - If the bug is intermittent, identify the concurrency, ordering, or clock condition required to make it fail on demand.
3. **Trace Across Multi-Component Boundaries**:
   - In full-stack bugs (Flutter/Angular -> Nginx -> Django -> PostgreSQL/Celery), place diagnostic logging at each boundary entry and exit (correlating via `X-Correlation-ID`) to determine **which boundary crossed from valid state to invalid state**.

| Symptom Layer | Common True Origin Layer | First Diagnostic Check |
| :--- | :--- | :--- |
| **Angular Template `TypeError` / Blank View** | Django serializer omitted field or returned `200 OK` with empty/error body | Inspect raw network response JSON and Angular `HttpInterceptor` transformation |
| **Flutter `FormatException` / `Type 'Null' is not a subtype`** | Backend schema drift or unhandled nullable column in legacy DB rows | Log raw `response.data` inside `Dio` interceptor before `fromJson` deserialization |
| **Django `IntegrityError` / `DeadlockDetected`** | Missing `select_for_update()` or inconsistent lock acquisition order across two services | Inspect PostgreSQL `pg_stat_activity` / query log order inside the transaction |
| **Silent Stale Data in UI** | Angular `OnPush` mutation in-place without signal update, or HTTP cache header reuse | Verify signal reference identity (`!==`) and response `Cache-Control` / `ETag` headers |

### Phase 2: Isolate Patterns & Run Differential Analysis (`git bisect`)
Compare what works against what fails:
1. **Differential Input Comparison**: What is the minimal difference between a working user/tenant/payload and the failing one? (e.g., timezone offset `!= UTC`, empty array `[]` vs. populated array, Unicode characters, soft-deleted foreign key).
2. **Automated `git bisect` for Regressions**:
   ```bash
   git bisect start
   git bisect bad HEAD
   git bisect good <last-known-good-sha>
   git bisect run <project test command for the failing case>   # e.g. pytest tests/test_settlement.py -k test_regression_case
   ```

### Phase 3: Formulate & Test a Single-Variable Hypothesis
Write down an explicit, falsifiable hypothesis before touching any code:
> *"Hypothesis: `settle_invoice` raises `InvalidOperation` when `discount_rate` is `None` because legacy `Organization` rows created before migration `0042` have `NULL` in `default_discount_rate` instead of `0.00`."*

- **Test the Hypothesis**: Run a targeted read query, debugger breakpoint, or minimal log statement to confirm or falsify the exact prediction.
- **If Falsified**: Record what was ruled out, revert any diagnostic edits, and formulate the next hypothesis using the new evidence.

### Phase 4: Lock In via Failing Test, Fix at Origin, & Audit Siblings
1. **Write the Reproduction Test (`RED`)**: Encode the exact reproduction from Phase 1 into a permanent automated test using the project's test runner from `dev/rules/WORKFLOW.md` (e.g. `pytest`, `Vitest`, `flutter test`, Playwright) and verify it fails for the exact root-cause reason.
2. **Fix at the Origin Boundary (`GREEN`)**: Enforce the invariant where the data enters or transitions (e.g., non-null DB constraint + data migration + domain validation), not via defensive `if x is not None:` checks scattered across 10 downstream callers.
3. **Hunt Sibling Bugs**: Search the codebase (`ripgrep` / AST search) for every other call site or endpoint that shares the same flawed pattern and fix them together.

### Stack-Specific Origin-vs-Symptom Fix Examples
These examples use Python/Django and TypeScript/Angular; the origin-vs-symptom principle applies unchanged to any stack.

#### 1. Python / Django (Fixing Premature Celery Dispatch Before Transaction Commit)
```python
# SYMPTOM BAND-AID (WRONG): Adding time.sleep(2) or blind retries inside Celery task
@shared_task(autoretry_for=(Invoice.DoesNotExist,), retry_backoff=2)
def generate_invoice_pdf_task(invoice_id: str) -> None:
    invoice = Invoice.objects.get(id=invoice_id)  # Fails because caller's DB transaction hasn't committed yet!

# ORIGIN FIX (CORRECT): Schedule task via transaction.on_commit (or Outbox pattern) in the service
@transaction.atomic
def issue_invoice(*, invoice_id: UUID) -> Invoice:
    invoice = Invoice.objects.select_for_update().get(id=invoice_id)
    invoice.mark_issued()
    invoice.save(update_fields=["status", "issued_at", "updated_at"])
    transaction.on_commit(lambda: generate_invoice_pdf_task.delay(str(invoice.id)))
    return invoice
```

#### 2. TypeScript / Angular (Fixing In-Place Signal Mutation Bug)
```typescript
// SYMPTOM BAND-AID (WRONG): Forcing changeDetectorRef.detectChanges() on a timer
// ORIGIN FIX (CORRECT): Replace in-place array push with immutable reference update
removeLineItem(itemId: string): void {
  this._lineItems.update(items => items.filter(item => item.id !== itemId));
}
```

#### 3. Dart / Flutter (Fixing Unhandled Null Deserialization at DTO Boundary)
```dart
// ORIGIN FIX (CORRECT): Normalize legacy nullable wire fields inside DTO mapper, never in UI widgets
InvoiceSummary toDomain() => InvoiceSummary(
      id: InvoiceId(id),
      currency: currency ?? 'USD',
      discountBasisPoints: discountBasisPoints ?? 0,
    );
```

---

## Reference Library (Progressive Disclosure)

Load the detailed protocol or checklist below when executing deep stack diagnostics or post-fix verification:

| Reference File | Read When... |
| :--- | :--- |
| [references/root-cause-investigation-protocol.md](references/root-cause-investigation-protocol.md) | Diagnosing complex stack-specific bugs across Django (ORM/transactions/Celery), Angular (Signals/SSR hydration/Zone), or Flutter (RenderFlex layout/async lifecycle/Dio). |
| [references/regression-proof-checklist.md](references/regression-proof-checklist.md) | Verifying a root-cause fix, scanning for sibling bug variants across the codebase, adding observability guardrails, or authoring a blameless RCA post-mortem. |

---

## Common Gotchas & Anti-Patterns

1. **Symptom Masking ("Defensive Null Littering")**: Adding `user?.organization?.billing?.currency ?? 'USD'` in an Angular template when `organization` is contractually required. This hides a critical backend serialization bug and causes silent financial miscalculations downstream.
2. **Swallowing Original Exception Context in Python**: Writing `except Exception as e: raise ServiceError(str(e))` without `from e`, which destroys `__traceback__` and hides the exact line where the underlying failure occurred. Always use `raise ServiceError("...") from e`.
3. **Debugging Without Checking Version / Build Skew**: Spending hours debugging code that isn't actually running because a stale Docker container, un-migrated test database, cached service worker, or old Celery worker process is serving requests.
4. **Conflating Correlation with Causation in Logs**: Seeing a benign warning log near a crash timestamp and rewriting the warning's module without verifying whether it sits on the crashing request's execution path.
5. **Skipping Sibling Search**: Fixing an off-by-one timezone bug in `monthly_invoice_report()` while leaving the exact same copy-pasted date filter broken in `quarterly_invoice_report()` and `export_invoices_csv()`.

---

## Verification & Completion Checklist

- [ ] **Root Cause Articulated**: You can state in one sentence the exact mechanism (input + state + code path) that caused the failure.
- [ ] **Failing Reproduction Test Verified**: The new regression test failed deterministically before the fix and passes after the fix.
- [ ] **Diagnostic Litter Removed**: All temporary `print()`, `console.log()`, `debugPrint()`, and ad-hoc log statements introduced during investigation have been removed.
- [ ] **Sibling Variants Audited**: Codebase-wide search (`rg`) confirmed no identical anti-patterns remain in adjacent modules.
- [ ] **Full Test Suite Green**: All unit, integration, and E2E tests in affected modules pass with zero new warnings.
