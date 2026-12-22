# Deep Modules and Boundaries Across the Stack

## Table of Contents
1. [Core Philosophy: Deep vs. Shallow Modules](#1-core-philosophy-deep-vs-shallow-modules)
2. [Information Hiding & Pulling Complexity Downward](#2-information-hiding--pulling-complexity-downward)
3. [Diagnosing Structural Red Flags](#3-diagnosing-structural-red-flags)
4. [Stack Pattern 1: Python & Django Service/Selector Boundaries](#4-stack-pattern-1-python--django-serviceselector-boundaries)
5. [Stack Pattern 2: TypeScript & Angular Feature Boundaries](#5-stack-pattern-2-typescript--angular-feature-boundaries)
6. [Stack Pattern 3: Dart & Flutter Repository Boundaries](#6-stack-pattern-3-dart--flutter-repository-boundaries)
7. [Enforcing Module Boundaries Automatically](#7-enforcing-module-boundaries-automatically)

---

## 1. Core Philosophy: Deep vs. Shallow Modules

In *A Philosophy of Software Design*, John Ousterhout defines a **module** as any unit of code that has an interface and an implementation (a function, class, service, package, or microservice).

- **The Interface** represents the cost of using the module: every parameter, precondition, side effect, exception type, and temporal ordering requirement that a caller must keep in their working memory.
- **The Implementation** represents the benefit provided by the module: the business invariants enforced, edge cases handled, concurrency hazards prevented, and I/O complexity absorbed.

| Module Type | Interface Complexity | Internal Functionality | Architectural Verdict |
| :--- | :--- | :--- | :--- |
| **Deep Module** | Narrow, declarative, intention-revealing | Substantial domain logic, invariant protection, error recovery | **Target Architecture** — maximizes abstraction value |
| **Shallow Module** | Wide, chatty, leaks internal representation | Trivial forwarding, 3-line getters/setters, pass-through wrappers | **Anti-Pattern ("Classitis")** — adds cognitive overhead without hiding complexity |

---

## 2. Information Hiding & Pulling Complexity Downward

### Information Hiding Checklist
Every module should encapsulate specific design decisions so they never appear in its public signature:
- **Storage Mechanism**: Callers should not know whether data comes from PostgreSQL, Redis, or an external webhook cache.
- **Wire Serialization**: Domain logic should never manipulate raw HTTP headers, multipart form streams, or JSON string keys.
- **Retry & Backoff Policies**: Callers should invoke an operation once; transient network jitter and exponential backoff belong inside the infrastructure adapter.
- **Multi-Step Invariant Enforcement**: If updating an `Order` always requires recalculating tax line items and appending an audit log, the module must make it impossible to perform one without the others.

### Pulling Complexity Downward
When encountering an unavoidable edge case, ask: *"Can I handle this once inside the module rather than forcing every caller to deal with it?"*
- **Bad (Pushing Complexity Upward)**: Raising `LockContentionError` or requiring callers to pass `retry_count=3, backoff_ms=250, isolation_level="serializable"`.
- **Good (Pulling Complexity Downward)**: Implementing sensible internal defaults and deterministic conflict resolution so callers only handle genuine domain failures (e.g., `InsufficientFundsError`).

---

## 3. Diagnosing Structural Red Flags

Use this matrix during design and refactoring reviews to spot boundary erosion:

| Red Flag | Symptom in Code | Refactoring Remedy |
| :--- | :--- | :--- |
| **Pass-Through Method** | `OrderService.create_order(data)` calls `OrderRepository.create_order(data)` with identical arguments | Remove the intermediate layer or expand the service to encapsulate full domain workflow (validation, pricing, outbox events) |
| **Pass-Through Variable** | A `tenant_id` or `correlation_id` is threaded through 8 function signatures that never inspect it | Store contextual metadata in a scoped request context (`contextvars.ContextVar` in Python, DI environment in Angular/Flutter) |
| **Temporal Decomposition** | Code is split into `ReadConfigStep`, `ParseConfigStep`, `ValidateConfigStep` classes that share private state | Recombine into a single `ConfigLoader` module that hides the internal steps behind one `load()` entry point |
| **Joined-at-the-Hip Modules** | Modifying a field in `checkout/serializers.py` always requires simultaneous edits in 5 other apps | Co-locate cohesive domain logic into a single bounded module and communicate across apps via stable domain DTOs or events |

---

## 4. Stack Pattern 1: Python & Django Service/Selector Boundaries

Avoid turning Django models into 3,000-line God objects, and equally avoid creating 1-to-1 boilerplate `Repository` classes that duplicate Django's already rich ORM (`QuerySet`).

### Recommended Django Module Anatomy
```text
apps/subscriptions/
├── models.py          # Relational schema, constraints (CheckConstraint, UniqueConstraint), local field properties
├── services.py        # Write operations: @transaction.atomic workflows, locking, invariant checks, outbox dispatch
├── selectors.py       # Read operations: optimized select_related/prefetch_related queries, permission scoping
├── exceptions.py      # Domain-specific exceptions mapped to RFC 9457 Problem Details at the API boundary
└── api/
    ├── schemas.py     # Pydantic / DRF serializers (strictly HTTP contract translation)
    └── views.py       # Thin HTTP controllers (parse request -> call service/selector -> format status code)
```

### Anti-Pattern vs. Deep Module in Django
```python
# SHALLOW ANTI-PATTERN: View orchestrates locking, state transitions, and side effects
class CancelSubscriptionView(APIView):
    def post(self, request, sub_id):
        sub = Subscription.objects.get(id=sub_id, organization=request.user.org)
        if sub.status == "CANCELED":
            return Response({"error": "Already canceled"}, status=400)
        sub.status = "CANCELED"
        sub.canceled_at = timezone.now()
        sub.save()
        stripe.Subscription.delete(sub.stripe_id)  # Unsafe external I/O inside request without outbox!
        return Response(status=204)

# DEEP MODULE PATTERN: Service owns the invariant, locking, and transactional outbox
@transaction.atomic
def cancel_subscription(
    *,
    subscription_id: UUID,
    actor: User,
    reason: CancellationReason,
) -> Subscription:
    subscription = (
        Subscription.objects.select_for_update()
        .filter(organization_id=actor.organization_id)
        .get(id=subscription_id)
    )
    subscription.transition_to_canceled(actor=actor, reason=reason)
    subscription.save(update_fields=["status", "canceled_at", "cancellation_reason", "updated_at"])

    OutboxEvent.objects.enqueue(
        topic="subscriptions.canceled.v1",
        idempotency_key=f"sub-cancel-{subscription.id}",
        payload={"subscription_id": str(subscription.id), "stripe_id": subscription.stripe_id},
    )
    return subscription
```

---

## 5. Stack Pattern 2: TypeScript & Angular Feature Boundaries

In Angular (v17–19+), organize code by **domain feature** (`features/billing/`, `features/inventory/`), never by technical file type (`components/`, `services/`, `pipes/`).

### Feature Public API (`index.ts` Barrel Rule)
Each feature directory exposes a single `index.ts` barrel exporting **only** its route configuration and public facade/models. Internal sub-components, raw API DTOs, and helper pipes remain strictly private:

```typescript
// src/app/features/billing/index.ts
export { BILLING_ROUTES } from './billing.routes';
export { BillingSummaryFacade } from './state/billing-summary.facade';
export type { SubscriptionPlan, BillingStatus } from './models/billing.model';
// DO NOT export internal HttpClients, raw API DTOs, or presentational child components!
```

### Deep Angular State Facade
```typescript
// Deep module: encapsulates optimistic updates, rollback on failure, and derived signals
@Injectable({ providedIn: 'root' })
export class NotificationPreferencesFacade {
  private readonly http = inject(HttpClient);
  private readonly _prefs = signal<ReadonlyMap<ChannelType, boolean>>(new Map());
  private readonly _saving = signal<boolean>(false);

  readonly preferences = this._prefs.asReadonly();
  readonly isSaving = this._saving.asReadonly();

  async toggleChannel(channel: ChannelType, enabled: boolean): Promise<void> {
    const snapshot = new Map(this._prefs());
    const updated = new Map(snapshot).set(channel, enabled);
    this._prefs.set(updated); // Optimistic update hidden from component
    this._saving.set(true);

    try {
      await firstValueFrom(this.http.patch('/api/v1/preferences/notifications', { [channel]: enabled }));
    } catch (err) {
      this._prefs.set(snapshot); // Automatic rollback on transport failure
      throw err;
    } finally {
      this._saving.set(false);
    }
  }
}
```

---

## 6. Stack Pattern 3: Dart & Flutter Repository Boundaries

In Flutter apps, the **Repository** is the quintessential deep module. It sits between presentation state (`Bloc` / `Riverpod` Notifier) and raw data sources (`Dio` HTTP client, `Drift` SQLite database, `FlutterSecureStorage`).

```dart
// Sealed Failure hierarchy prevents leaking DioException or DatabaseException to UI
sealed class SyncFailure {
  const SyncFailure();
}
final class OfflineQueueFullFailure extends SyncFailure {
  const OfflineQueueFullFailure();
}
final class ConflictResolutionFailure extends SyncFailure {
  final String serverVersion;
  const ConflictResolutionFailure(this.serverVersion);
}

// Deep Repository implementation hiding offline-first write-behind and conflict detection
final class OfflineFirstTaskRepository implements TaskRepository {
  OfflineFirstTaskRepository({required ApiDataSource api, required LocalDriftDb db})
      : _api = api,
        _db = db;

  final ApiDataSource _api;
  final LocalDriftDb _db;

  @override
  Future<Result<TaskItem, SyncFailure>> completeTask(TaskId id) async {
    final localTask = await _db.markCompletedOptimistically(id);
    try {
      final remoteDto = await _api.patchTaskCompletion(id: id.value, version: localTask.version);
      final synced = await _db.confirmSynced(remoteDto);
      return Result.ok(synced.toDomain());
    } on HttpConflictException catch (e) {
      await _db.revertOptimisticUpdate(id);
      return Result.err(ConflictResolutionFailure(e.serverEtag));
    } on NetworkUnavailableException {
      // Pull complexity downward: queue for background Workmanager sync transparently
      await _db.enqueuePendingMutation(id);
      return Result.ok(localTask.toDomain());
    }
  }
}
```

---

## 7. Enforcing Module Boundaries Automatically

Architecture rules that live only in wiki diagrams decay within weeks. Encode boundary rules into CI:

1. **Python (`import-linter` or `tach`)**:
   - Forbid `apps.catalog` from importing `apps.billing.models` directly; require communication through `apps.billing.services` or domain events.
   - Forbid `models.py` from importing `views.py` or `serializers.py`.
2. **TypeScript / Angular (`eslint-plugin-boundaries` or `@nx/enforce-module-boundaries`)**:
   - `ui` libraries can never import from `feature` or `data-access` libraries.
   - Feature A (`features/orders`) cannot deep-import private files inside Feature B (`features/inventory/internal/*`).
3. **Dart / Flutter (`custom_lint` / package layering)**:
   - Domain models (`lib/src/domain/`) must have zero imports from `package:flutter/material.dart`, `package:dio/dio.dart`, or `lib/src/presentation/`.
