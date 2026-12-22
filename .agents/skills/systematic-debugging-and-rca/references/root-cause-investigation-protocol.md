# Root-Cause Investigation Protocol Across Full-Stack Boundaries

## Table of Contents
1. [The 4-Phase Scientific Debugging Decision Tree](#1-the-4-phase-scientific-debugging-decision-tree)
2. [Tracing Across Distributed & Multi-Tier Boundaries](#2-tracing-across-distributed--multi-tier-boundaries)
3. [Python & Django Diagnostics (ORM, Transactions, Async & Celery)](#3-python--django-diagnostics-orm-transactions-async--celery)
4. [TypeScript & Angular Diagnostics (Signals, SSR Hydration & RxJS)](#4-typescript--angular-diagnostics-signals-ssr-hydration--rxjs)
5. [Dart & Flutter Diagnostics (RenderBox Layout, Lifecycle & Isolates)](#5-dart--flutter-diagnostics-renderbox-layout-lifecycle--isolates)
6. [Using `git bisect` and Binary Search Isolation](#6-using-git-bisect-and-binary-search-isolation)
7. [Three-Strike Escalation & Mental Model Reset](#7-three-strike-escalation--mental-model-reset)

---

## 1. The 4-Phase Scientific Debugging Decision Tree

```text
[Bug / Failure Reported]
       │
       ▼
Phase 1: Capture Exact Traceback / Payload & Reproduce Deterministically
       │  (Can you trigger it on demand?)
       ├── No ──> Add boundary correlation logs / stress concurrency / freeze clock
       ▼ Yes
Phase 2: Narrow the Fault Boundary (Binary Search / git bisect / Layer Isolation)
       │  (Which exact module boundary transforms valid input into corrupt state?)
       ▼
Phase 3: Formulate Falsifiable Single-Variable Hypothesis
       │  ("Failure occurs at X because invariant Y is violated when input Z...")
       ├── Falsified ──> Revert probe immediately; record ruled-out path (Max 3 strikes)
       ▼ Confirmed
Phase 4: Write Failing Regression Test (RED) -> Fix Origin Invariant (GREEN) -> Audit Siblings
```

---

## 2. Tracing Across Distributed & Multi-Tier Boundaries

When a user action in Angular or Flutter fails against a Django backend, never guess whether the bug is frontend or backend. Inspect the **3 boundary checkpoints**:

1. **Outbound Client Request Checkpoint**:
   - What exact URL, HTTP method, headers (`Authorization`, `Idempotency-Key`, `Content-Type`), and serialized JSON body left the Angular/Flutter client?
2. **Inbound Backend Controller / Service Checkpoint**:
   - What parsed validated data entered the Django view/service? What SQL queries and transaction locks executed?
3. **Outbound Backend Response / Client Deserialization Checkpoint**:
   - What exact HTTP status code and JSON payload returned, and how did the client mapper/signal reducer transform it?

---

## 3. Python & Django Diagnostics (ORM, Transactions, Async & Celery)

### Common Django Failure Modes & Diagnostic Probes

| Failure Symptom | Root Cause Pattern | Exact Diagnostic Command / Probe |
| :--- | :--- | :--- |
| **Silent Query Set Filtering Bug (`0 rows` or duplicate rows)** | Joining across multi-valued reverse `ManyToMany` / `ForeignKey` relations in multiple `.filter()` calls or missing `.distinct()` | Print `str(queryset.query)` or run under `pytest --pdb` and inspect `connection.queries[-1]['sql']` |
| **`TransactionManagementError` / Partial Writes Persisted** | Catching `IntegrityError` inside `@transaction.atomic` without a nested `with transaction.atomic():` savepoint | Search for `try: ... except IntegrityError:` blocks inside atomic functions |
| **Celery Task Raises `DoesNotExist` for Newly Created Row** | `task.delay(obj.id)` called inside `@transaction.atomic` before the Postgres transaction commits! | Replace direct `.delay()` with `transaction.on_commit(lambda: task.delay(obj.id))` or transactional outbox |
| **Mutable Default Argument Contamination** | `def process(items: list[str] = []):` retains state across requests in the same Gunicorn/Uvicorn worker | Search codebase via `rg "def .*\([^)]*=\s*(\[\]|\{\}|set\(\))"` and replace with `None` default |

### Inspecting Exact SQL & Execution Plan in `pytest` or Django Shell
```python
from django.db import connection, reset_queries
from django.conf import settings

# Inside a diagnostic test or shell_plus session:
with connection.execute_wrapper(
    lambda execute, sql, params, many, context: print(f"[SQL] {sql} | params={params}") or execute(sql, params, many, context)
):
    result = list_organization_invoices(organization_id=org.id)
```

---

## 4. TypeScript & Angular Diagnostics (Signals, SSR Hydration & RxJS)

### High-Frequency Angular Root Causes

| Symptom | Root Cause | Diagnostic & Fix |
| :--- | :--- | :--- |
| **View Does Not Update After State Change** | Mutating an array/object in-place (`items().push(x)`) inside an `OnPush` component or Signal without creating a new reference | Replace in-place mutation with immutable update: `this._items.update(list => [...list, x])` |
| **`NG0500: Hydration Node Mismatch`** | Component renders different DOM on server vs. browser (e.g., reading `window.innerWidth`, `localStorage`, or locale-dependent `new Date()` during initial render) | Move browser-only DOM/storage reads inside `afterNextRender()` or standard SSR-safe tokens |
| **`NG0600: Writing to signals is not allowed in a computed or an effect by default`** | Mutating state inside a `computed()` derivation or triggering circular signal updates inside `effect()` | Keep `computed()` 100% pure; use `linkedSignal()` (Angular 19+) or explicit event handlers for state transitions |
| **Duplicate HTTP Requests Fired Per Click** | Subscribing to a cold `Observable` in multiple `async` pipes without `shareReplay({ bufferSize: 1, refCount: true })` or uncleaned subscriptions | Convert shared streams with `shareReplay` or migrate state to a Signal Facade (`toSignal`) |

---

## 5. Dart & Flutter Diagnostics (RenderBox Layout, Lifecycle & Isolates)

### High-Frequency Flutter Root Causes

| Symptom | Root Cause | Diagnostic & Fix |
| :--- | :--- | :--- |
| **`RenderFlex overflowed` or `Vertical viewport was given unbounded height`** | Placing a `ListView` / `Expanded` inside a `Column` or `SingleChildScrollView` without bounded main-axis constraints | Wrap child in `Expanded`/`Flexible` (if parent is bounded) or use `CustomScrollView` + `SliverList` |
| **`setState() or markNeedsBuild() called after dispose()`** | An `async` network call completes after the user navigated back, and the callback accesses `context` or notifier state | Check `if (!context.mounted) return;` immediately after every `await` in widget methods, or cancel tokens in `dispose()` |
| **State Changes Ignored by `BlocBuilder` / `Riverpod`** | State class overrides `==` poorly or mutates an internal `List` in-place so `previousState == currentState` evaluates to `true` | Use `@freezed` / `Equatable` with immutable collection copies (`[...state.items, newItem]`) |

---

## 6. Using `git bisect` and Binary Search Isolation

Whenever a bug is a **regression** (it worked in an earlier release or commit), never read 50 commits manually. Let `git bisect` find the exact offending commit in $O(\log_2 N)$ steps:

```bash
# 1. Create a standalone reproduction script or pytest test outside tracked changes
# 2. Start automated bisect:
git bisect start HEAD v2.4.0
git bisect run pytest tests/regression/test_invoice_rounding_bug.py

# 3. Inspect the exact commit identified by bisect:
git show <first-bad-commit-sha>

# 4. Clean up bisect state:
git bisect reset
```

> [!TIP]
> **Exit Code 125 in `git bisect run`**: If a historical commit fails to build or migrate for an unrelated reason, return exit code `125` in your runner script so `git bisect` automatically skips that untestable commit.

---

## 7. Three-Strike Escalation & Mental Model Reset

If you have tested **3 distinct hypotheses** and none of them pinpointed the root cause:
1. **Halt All Edits**: Run `git status` and `git diff` to ensure zero speculative changes remain in the working tree.
2. **Verify Execution Identity**: Place a deliberate failure (`assert False, "REACHED LINE 42"`) on the line you believe is executing. Over 30% of "impossible" bugs happen because a different endpoint, cached bundle, overridden fixture, or base class method is actually running.
3. **Document Findings Before Escalating**: Summarize (a) exact reproduction steps, (b) the 3 hypotheses tested and the concrete evidence that falsified each, and (c) the narrowed boundary where state diverges.
