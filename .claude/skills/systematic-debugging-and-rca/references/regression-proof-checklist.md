# Regression-Proof Verification, Sibling Bug Hunt & Blameless Post-Mortem

## Table of Contents
1. [Post-Fix Verification Protocol](#1-post-fix-verification-protocol)
2. [Systematic Sibling Bug Variant Search](#2-systematic-sibling-bug-variant-search)
3. [Defense-in-Depth & Observability Hardening](#3-defense-in-depth--observability-hardening)
4. [Blameless Root-Cause Analysis (RCA) Template](#4-blameless-root-cause-analysis-rca-template)
5. [Pre-Commit RCA Sign-Off Checklist](#5-pre-commit-rca-sign-off-checklist)
6. [Idempotent Data Remediation Pattern (Django Backfill)](#6-idempotent-data-remediation-pattern-django-backfill)

---

## 1. Post-Fix Verification Protocol

Fixing a bug is incomplete until you prove both **positive resolution** (the bug cannot recur) and **negative non-regression** (no adjacent workflows were harmed).

### The Reversible Proof Check
1. **Run the new regression test with the fix applied** -> Must **PASS** (`GREEN`).
2. **Stash or revert only the production fix line(s)** while keeping the new regression test -> Run the test -> Must **FAIL** (`RED`) with the exact symptom reported in the issue.
3. **Re-apply the production fix** -> Run the full module test suite -> Must **PASS** (`GREEN`).

> [!IMPORTANT]
> If step 2 does not fail when you temporarily revert your production fix, your regression test is a **false positive** (testing the wrong code path or a tautological mock). Fix the test before proceeding.

---

## 2. Systematic Sibling Bug Variant Search

Bugs rarely exist as isolated singletons. When a developer makes a flawed assumption in one file (e.g., using floating-point division for currency, forgetting `.select_for_update()`, or omitting tenant `organization_id` filtering), the same pattern is almost always repeated in 2–6 sibling modules.

### Sibling Search Playbook

| Root Cause Category | How to Search for Siblings (`ripgrep` / AST) | What to Inspect |
| :--- | :--- | :--- |
| **Missing Tenant Scoping (IDOR)** | `rg "\.objects\.(get|filter|exclude)\(" apps/` | Every query in multi-tenant apps that does not filter by `organization_id` or call `.for_organization(org)` |
| **Unsafe Concurrent Balance/State Update** | `rg "\.save\(update_fields=" apps/` | Mutations of status, counters, or balances outside `@transaction.atomic` + `select_for_update()` |
| **Timezone-Naive Datetime Comparison** | `rg "datetime\.(now|utcnow)\(" apps/` | Replace all naive datetime calls with `django.utils.timezone.now()` |
| **Unawaited Async Promise / Future** | Run ESLint `@typescript-eslint/no-floating-promises` or Dart `unawaited_futures` | Every async call in Angular facades or Flutter cubits/notifiers |
| **Unsafe Nullable Force-Unwrap** | `rg "!\." src/ lib/` | TypeScript/Dart non-null assertions (`user!.profile!.id`) on external API payloads |

---

## 3. Defense-in-Depth & Observability Hardening

For any bug that reached staging or production, ask: *"Why didn't our type system, database constraints, or structured logs catch this immediately?"* Harden at least one structural layer beyond the immediate code fix:

1. **Database Constraint Layer (Django / PostgreSQL)**:
   - Could a `models.CheckConstraint`, `models.UniqueConstraint(condition=...)`, or `NOT NULL` column guarantee this corrupt state can never be persisted again, even from a raw script?
2. **Type & Schema Layer (Pydantic / TypeScript / Dart)**:
   - Can a primitive `str` or `int` be replaced with a branded type, `NewType`, `Enum`, or value object (`PositiveCents`, `OrganizationId`) so invalid states become unrepresentable at compile time?
3. **Structured Observability Layer**:
   - Did the failure take > 15 minutes to diagnose because critical context was missing from logs?
   - Enrich structured logger context (`structlog` / OpenTelemetry span attributes) with `organization_id`, `correlation_id`, `entity_id`, and `transition_from -> transition_to` (never logging raw PII, tokens, or passwords).

---

## 4. Blameless Root-Cause Analysis (RCA) Template

Use this concise template for documenting P0/P1 production incidents, complex debugging investigations, or PR descriptions for non-trivial bug fixes:

```markdown
## Root-Cause Analysis (RCA): [Short Incident / Bug Title]

### 1. Executive Summary
- **Impact**: [Who/what was affected, error rate, and duration]
- **Root Cause**: [1–2 sentences stating the exact technical mechanism and violated invariant]
- **Resolution**: [Commit/PR reference that resolved the defect at its origin boundary]

### 2. Technical Mechanism & Fault Chain
1. **Trigger Condition**: [Exact input payload, concurrency timing, or data state]
2. **Boundary Where Invariant Broke**: [`path/to/file.py:L120` — explain why validation/locking was bypassed]
3. **Downstream Symptom Observed**: [Exact traceback, HTTP status, or UI failure]

### 3. Five Whys Analysis
1. **Why did the endpoint return 500?** -> `Decimal` division raised `DivisionByZero` in `calculate_discount_percentage()`.
2. **Why was the denominator (`subtotal_cents`) zero?** -> A 100% credit-note adjustment reduced the draft invoice subtotal to `0` before tax calculation.
3. **Why wasn't a zero-subtotal invoice handled?** -> `calculate_discount_percentage()` assumed all `ISSUED` invoices have `subtotal_cents > 0`.
4. **Why did tests miss this?** -> Existing unit tests only parameterized positive subtotals (`>= 100` cents).
5. **Why did the domain model allow this ambiguity?** -> Discount rate was recomputed dynamically on read instead of being stored as an explicit basis-point integer on the line item.

### 4. Corrective & Preventative Actions
| Action Item | Type | Status | Verification |
| :--- | :--- | :--- | :--- |
| Guard `subtotal_cents == 0` in domain calculation and add property-based `hypothesis` test | **Immediate Fix** | Done | `tests/test_pricing.py` |
| Audit all 4 sibling division helpers in `apps/billing/domain.py` | **Sibling Fix** | Done | Fixed 1 sibling in `prorate.py` |
| Add PostgreSQL `CheckConstraint(check=Q(subtotal_cents__gte=0))` | **Defense-in-Depth** | Done | Migration `0045` |
```

---

## 5. Pre-Commit RCA Sign-Off Checklist

Before closing the debugging task or opening a PR, verify every item below:

- [ ] **Origin vs. Symptom**: The fix enforces the invariant at the source boundary rather than suppressing the error downstream.
- [ ] **Reversible Test Proof**: Temporarily reverting the production code change causes the new regression test to fail immediately.
- [ ] **Sibling Variants Checked**: `ripgrep` search across the repository confirmed no copy-pasted instances of the bug remain.
- [ ] **Data Remediation Assessed**: If corrupt rows could already exist in staging/production databases due to this bug, a safe idempotent data migration or backfill script is included.
- [ ] **Zero Diagnostic Debris**: `git diff` is completely clean of temporary print statements, commented-out blocks, or loosened linter rules.

---

## 6. Idempotent Data Remediation Pattern (Django Backfill)

When a bug allowed invalid rows to be persisted in production before the code fix landed, always pair the code fix with an idempotent, batched data remediation migration or management command:

```python
# apps/billing/migrations/0046_backfill_null_discount_rates.py
from decimal import Decimal
from django.db import migrations

def backfill_null_discount_rates(apps, schema_editor):
    Organization = apps.get_model("iam", "Organization")
    # Process in bounded chunks to avoid long-held table locks in production
    qs = Organization.objects.filter(default_discount_rate__isnull=True).values_list("id", flat=True)
    batch_size = 1000
    while True:
        batch_ids = list(qs[:batch_size])
        if not batch_ids:
            break
        Organization.objects.filter(id__in=batch_ids, default_discount_rate__isnull=True).update(
            default_discount_rate=Decimal("0.00")
        )

class Migration(migrations.Migration):
    atomic = False  # Allow each batch update to commit independently without locking entire table

    dependencies = [
        ("billing", "0045_previous_migration"),
    ]

    operations = [
        migrations.RunPython(
            backfill_null_discount_rates,
            reverse_code=migrations.RunPython.noop,
        ),
    ]
```
