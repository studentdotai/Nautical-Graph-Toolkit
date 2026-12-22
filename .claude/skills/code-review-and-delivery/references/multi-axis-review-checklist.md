# Multi-Axis Code Review Checklist (Django, Angular & Flutter)

## Table of Contents
1. [The 5-Axis Code Review Framework](#1-the-5-axis-code-review-framework)
2. [Axis 1: Correctness, Edge Cases & Concurrency](#2-axis-1-correctness-edge-cases--concurrency)
3. [Axis 2: Security, Tenant Isolation & AuthZ](#3-axis-2-security-tenant-isolation--authz)
4. [Axis 3: Performance, N+1 Queries & Resource Bounds](#4-axis-3-performance-n1-queries--resource-bounds)
5. [Axis 4: Test Adequacy & Behavioral Fidelity](#5-axis-4-test-adequacy--behavioral-fidelity)
6. [Axis 5: Maintainability, Deep Modules & API Compatibility](#6-axis-5-maintainability-deep-modules--api-compatibility)
7. [Structured Review Output Template (`P0`–`P3`)](#7-structured-review-output-template-p0p3)

---

## 1. The 5-Axis Code Review Framework

Never read a diff linearly from top to bottom looking for random typos. Execute 5 focused passes over the changeset:

```text
Pass 1: Correctness & Concurrency ──> Does it work under edge cases & parallel load?
Pass 2: Security & AuthZ          ──> Can Tenant A read/mutate Tenant B's data?
Pass 3: Performance & N+1         ──> How does this behave with 100,000 rows?
Pass 4: Test Adequacy             ──> If I delete a line of prod code, does a test fail?
Pass 5: Maintainability & Design  ──> Does this deepen or shallow our module boundaries?
```

---

## 2. Axis 1: Correctness, Edge Cases & Concurrency

| Stack | High-Risk Defect Pattern | What to Verify in the Diff |
| :--- | :--- | :--- |
| **Django** | Race condition on state transition or balance update | Any read-modify-write on status, inventory, or money MUST run inside `@transaction.atomic` with `.select_for_update()` |
| **Django** | External side effect inside DB transaction | Sending emails, charging Stripe, or publishing Celery tasks directly inside `@transaction.atomic` before commit (must use `transaction.on_commit` or Outbox) |
| **Django** | Floating-point arithmetic on currency | Any use of `float` for money/rates must be rejected in favor of `Decimal` or integer minor units (`cents`) |
| **Angular** | Race condition in overlapping HTTP requests | Rapid filter/tab clicks firing async calls without cancellation (`switchMap` or `AbortSignal`) causing stale responses to overwrite newer ones |
| **Flutter** | Unmounted context access after `await` | Widget methods calling `Navigator.of(context)` or `ScaffoldMessenger.of(context)` after an `await` without `if (!context.mounted) return;` |

---

## 3. Axis 2: Security, Tenant Isolation & AuthZ

1. **Broken Object-Level Authorization (BOLA / IDOR)**:
   - **Red Flag**: `Invoice.objects.get(id=invoice_id)` where `invoice_id` comes from URL path/body without `.filter(organization_id=request.user.organization_id)`.
   - **Rule**: Every single selector and service entry point in a multi-tenant system must enforce tenant scoping unconditionally.
2. **Mass Assignment / Over-Posting**:
   - **Red Flag**: `Serializer` with `fields = "__all__"` or updating model attributes directly from `request.data.items()` (`setattr(obj, k, v)`).
   - **Rule**: Explicitly whitelist writable fields in input schemas.
3. **Injection & Unsafe Rendering**:
   - **Django**: Reject string interpolation (`f"SELECT ... {user_input}"`) inside `RawSQL`, `.extra()`, or `cursor.execute()`. Always pass parameters as a tuple `cursor.execute("... %s", [val])`.
   - **Angular**: Flag any use of `DomSanitizer.bypassSecurityTrustHtml` or `[innerHTML]` bound to user-supplied content without strict DOMPurify sanitization.
4. **Secret & PII Leakage**:
   - Ensure exception handlers and structured logs never serialize `Authorization` headers, API keys, passwords, raw JWTs, or full credit card / tax ID numbers.

---

## 4. Axis 3: Performance, N+1 Queries & Resource Bounds

### Spotting N+1 Queries in Code Review
```python
# [P1 - Critical] N+1 Query inside serializer/loop: executes 1 + 2N SQL queries!
invoices = Invoice.objects.filter(organization_id=org_id)
return [
    {
        "id": inv.id,
        "customer_name": inv.customer.display_name,        # +1 query per row (FK)
        "item_count": inv.line_items.count(),              # +1 query per row (Reverse FK)
    }
    for inv in invoices
]

# REMEDIATION: Use select_related + annotate in a single SQL query
from django.db.models import Count

invoices = (
    Invoice.objects.filter(organization_id=org_id)
    .select_related("customer")
    .annotate(item_count=Count("line_items"))
)
```

### Resource Bound Checklist
- **Unbounded Queries**: Does any `.all()` or `.filter()` lack pagination or an upper `.iterator(chunk_size=1000)` bound?
- **Missing Database Indexes**: If the diff adds `.filter(status=..., scheduled_at__lte=...)` or `.order_by("-created_at")`, does `models.py` define a matching composite `models.Index(fields=["status", "scheduled_at"])`?
- **Zero-Downtime Migrations**: Does a migration add a column with a volatile default, or build an index on a large table without `AddIndexConcurrently`?
- **Frontend/Mobile List Virtualization**: Does Angular (`@for`) or Flutter (`Column(children: items.map(...))`) render 1,000+ DOM nodes/widgets eagerly instead of using `CdkVirtualScrollViewport` or `ListView.builder`?

---

## 5. Axis 4: Test Adequacy & Behavioral Fidelity

When reviewing test files in a PR, ask:
1. **The Mutation Thought Experiment**: *"If I comment out the core `if` branch or state update in the production file, will at least one test in this PR fail?"*
2. **Real Constraints Exercised**: Did the author mock out the exact service or queryset where the bug could live?
3. **Negative Path Coverage**: Are `401`, `403` (wrong tenant), `404`, `409` (concurrent duplicate), and `422` (invalid domain state) tested?
4. **No Flaky Primitives**: Confirm zero `sleep()`, `waitForTimeout()`, or un-frozen wall-clock timestamps.

---

## 6. Axis 5: Maintainability, Deep Modules & API Compatibility

- **Module Depth**: Did the PR introduce shallow pass-through classes or split cohesive logic across 5 tiny files (`Temporal Decomposition`)?
- **Ubiquitous Language**: Do variable, model, and endpoint names match `GLOSSARY.md`?
- **Backwards Compatibility**: Did an existing `/api/v1/` response field get renamed, deleted, or narrowed in a way that will crash deployed Flutter mobile apps?

---

## 7. Structured Review Output Template (`P0`–`P3`)

Always present code review results using this structured format:

```markdown
## Code Review Summary

- **Verdict**: `Request Changes` (1 P0, 1 P1, 2 P2) | `Approve with Minor Nits` | `Approve`
- **Scope Reviewed**: 6 files changed (+214 / -48 lines)
- **Verification**: `pytest` (42 passed), `ruff check` (clean)

---

### Findings

#### 1. `[P0 - Blocker]` Missing tenant isolation in `get_invoice_detail` allows cross-organization IDOR
- **Location**: [selectors.py](file:///path/to/apps/billing/selectors.py#L44-L48)
- **Issue**: `Invoice.objects.get(id=invoice_id)` fetches any invoice by UUID without verifying that the invoice belongs to the caller's `organization_id`. Any authenticated user who guesses or obtains an invoice UUID can read another tenant's billing data.
- **Remediation**:
  ```python
  def get_invoice_detail(*, invoice_id: UUID, organization_id: UUID) -> Invoice:
      return (
          Invoice.objects.select_related("customer")
          .filter(organization_id=organization_id)
          .get(id=invoice_id)
      )
  ```

#### 2. `[P1 - Critical]` N+1 query on `line_items` during CSV export
- **Location**: [exporters.py](file:///path/to/apps/billing/exporters.py#L82-L90)
- **Issue**: Iterating over ` invoice.line_items.all()` inside the row generator triggers 1 query per invoice (500 queries for a 500-row export).
- **Remediation**: Add `.prefetch_related("line_items")` to the base queryset in `export_invoices_csv`.
```
