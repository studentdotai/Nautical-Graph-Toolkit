---
name: software-architecture-and-design
description: >-
  Designs modular systems: deep module boundaries, Architecture Decision Records, domain
  glossaries and contract-first API interfaces. Use when designing system or module
  boundaries, decomposing a monolith, writing an ADR, standardizing domain terms or defining
  an API contract before implementation. Do not use for writing tests (use
  tdd-and-test-engineering), debugging (use systematic-debugging-and-rca) or UI styling.
---

# Software Architecture and Design

> [!IMPORTANT]
> **Critical Architectural Overrides**
> 1. **Design Deep Modules, Not Shallow Pass-Through Layers**: Follow John Ousterhout's *A Philosophy of Software Design*. A module's value is its functionality divided by its interface complexity. Reject "classitis" and pass-through service layers that merely forward arguments to an ORM or HTTP client without hiding domain complexity.
> 2. **Pull Complexity Downward**: Module authors must absorb configuration, retry semantics, invariants, and edge-case normalization internally rather than exporting knobs, flags, or multi-step orchestration burdens to callers.
> 3. **Contract-First Before Implementation**: Never write full-stack endpoints and client consumers simultaneously without first locking an explicit schema contract (OpenAPI 3.1, typed DTOs, and RFC 9457 Problem Details error payloads).
> 4. **Enforce Ubiquitous Language**: Every domain concept must have exactly one canonical name across Django models, OpenAPI schemas, Angular signals/models, and Flutter repositories. Never alias the same entity as `Account`, `Client`, and `CustomerOrganization` across layers.

---

## When to Use & Scope Boundaries

Activate this skill when making structural decisions that affect multiple modules, teams, or stack boundaries, or when refactoring tightly coupled code into clean, testable interfaces.

| Task or Need | Action / Delegate To |
| :--- | :--- |
| Designing module boundaries, service layers, ADRs, or OpenAPI contracts | **Stay in `software-architecture-and-design`** |
| Designing, scaffolding, auditing, or pressure-testing Agent Skills (`SKILL.md`) | Delegate to `skill-architect` |
| Writing failing tests or driving implementation via Red-Green-Refactor | Delegate to `tdd-and-test-engineering` |
| Isolating root causes of production bugs or regressions | Delegate to `systematic-debugging-and-rca` |
| Reviewing diffs, organizing git worktrees, or preparing stacked PRs | Delegate to `code-review-and-delivery` |
| Deep Django ORM query optimization, migrations, or custom User setup | Delegate to `django-backend-architect` |
| Angular standalone components, signals state, or SSR hydration tuning | Delegate to `angular-modern-architect` |
| Flutter platform channels, widget trees, or mobile offline caching | Delegate to `flutter-architecture-and-state` |

---

## Core Workflow

### Phase 1: Establish Ubiquitous Language & Domain Boundaries
1. **Audit Existing Terminology**: Inspect `GLOSSARY.md` (or create one if missing) alongside core domain models (`models.py`, OpenAPI specs, frontend/mobile domain types).
2. **Define Bounded Contexts**: Group state and behavior that change together into cohesive domain modules.
3. **Eliminate Temporal Decomposition**: Do not split modules merely by execution order (e.g., `OrderValidator` -> `OrderPricer` -> `OrderPersister`) when all three share knowledge of the same order structure. Combine them into a single deep domain module (`OrderFulfillmentService`) that owns the invariant end-to-end.

| Smell Detected | Root Architectural Cause | Corrective Refactoring |
| :--- | :--- | :--- |
| **Pass-Through Methods** | Service method has the exact same signature as the underlying DAO/ORM call | Expose the lower-level abstraction directly or deepen the service to own business invariants, transactions, and domain events |
| **Information Leakage** | Two modules both hardcode the same JSON payload shape, status enum, or SQL join invariant | Centralize the knowledge inside a single module and expose a narrow, typed interface |
| **Conjoined Methods** | Cannot understand method A without reading the implementation of method B line-by-line | Merge into a cohesive unit or introduce a clear data contract separating them |
| **Special-General Mixture** | General-purpose utility contains `if tenant == 'acme'` or view-specific formatting hacks | Push special-case policy up to the caller and keep the core mechanism general-purpose |

### Phase 2: Design Deep Modules Across the Stack
Apply the **Deep Module Rule**—a narrow, intention-revealing public interface hiding substantial internal implementation—idiomatically across each technology tier:

#### 1. Python / Django (Service & Selector Boundaries)
Keep views/controllers thin (HTTP parsing and status codes only) and models focused on data relations and field-level invariants. Encapsulate multi-model workflows, locking (`select_for_update`), and side effects (outbox events, emails) inside a single deep domain function or service module:

```python
# GOOD: Deep domain function — narrow signature, hides locking, ledger invariants, and outbox dispatch
from decimal import Decimal
from uuid import UUID
from django.db import transaction
from apps.billing.models import Invoice, LedgerEntry, OutboxEvent

@transaction.atomic
def settle_invoice(*, invoice_id: UUID, payment_reference: str, amount: Decimal) -> Invoice:
    invoice = Invoice.objects.select_for_update().get(id=invoice_id)
    invoice.assert_payable(amount=amount)
    invoice.mark_paid(reference=payment_reference)
    invoice.save(update_fields=["status", "paid_at", "payment_reference", "updated_at"])

    LedgerEntry.objects.record_settlement(invoice=invoice, amount=amount)
    OutboxEvent.objects.enqueue(topic="billing.invoice.settled", payload={"invoice_id": str(invoice.id)})
    return invoice
```

#### 2. TypeScript / Angular (Feature Facade & Signal Store Boundaries)
Hide HTTP retry orchestration, optimistic UI rollback, pagination cursors, and DTO-to-domain mapping inside a feature-scoped store or facade. Components bind strictly to read-only signals (`Signal<T>`) and intent methods:

```typescript
// GOOD: Deep Angular feature facade — components never touch HttpClient or DTO mappers directly
@Injectable({ providedIn: 'root' })
export class InvoiceCatalogFacade {
  private readonly api = inject(InvoiceApiClient);
  private readonly _items = signal< readonly InvoiceSummary[] >([]);
  private readonly _status = signal<'idle' | 'loading' | 'error'>('idle');

  readonly items = this._items.asReadonly();
  readonly isLoading = computed(() => this._status() === 'loading');

  async refreshFilter(criteria: InvoiceFilterCriteria): Promise<void> {
    this._status.set('loading');
    try {
      const response = await firstValueFrom(this.api.queryInvoices(criteria));
      this._items.set(response.data.map(mapDtoToInvoiceSummary));
      this._status.set('idle');
    } catch {
      this._status.set('error');
    }
  }
}
```

#### 3. Dart / Flutter (Repository & Typed Failure Boundaries)
Never leak `DioException`, `SocketException`, or raw SQLite rows into `Bloc`, `Riverpod` notifiers, or widgets. Repositories must return sealed domain results (`Result<T, DomainFailure>`) and encapsulate local-cache fallback internally:

```dart
// GOOD: Deep Flutter repository boundary — hides network vs. Drift SQLite cache and exception translation
abstract interface class InvoiceRepository {
  Future<Result<InvoiceDetails, BillingFailure>> fetchInvoice(InvoiceId id, {bool forceRefresh = false});
}
```

### Phase 3: Lock Cross-Boundary API Contracts
Before writing endpoint handlers or frontend/mobile clients:
1. **Specify the OpenAPI 3.1 Contract**: Define explicit request/response schemas, nullable constraints, and enum sets.
2. **Standardize Error Payloads (RFC 9457 Problem Details)**: Every `4xx` and `5xx` response must return `application/problem+json` with `type`, `title`, `status`, `detail`, `instance`, and a machine-readable `code` + field `errors` array.
3. **Mandate Pagination & Idempotency**:
   - All collection endpoints must be paginated from day one (prefer cursor pagination `cursor` + `limit` for high-write tables).
   - All state-mutating `POST`/`PATCH` endpoints that trigger financial, provisioning, or external side effects must require an `Idempotency-Key` header.

### Phase 4: Record High-Impact Decisions via ADRs
Whenever a choice involves significant trade-offs (e.g., choosing cursor vs. offset pagination, Celery vs. transactional outbox, SSE vs. WebSockets, monorepo package boundaries), author an **Architecture Decision Record** in `docs/adr/NNNN-slug.md` using the template in [assets/adr-template.md](assets/adr-template.md).

| Decision Characteristic | Write an ADR? | Recommended Action |
| :--- | :--- | :--- |
| Cross-cutting pattern affecting >= 2 modules or teams | **Yes** | Create `docs/adr/NNNN-title.md` and compare >= 2 viable alternatives |
| Irreversible or expensive-to-reverse schema/protocol choice | **Yes** | Document context, rejected options, and migration/rollback plan |
| Local implementation detail inside a single private module | **No** | Document via concise code comments explaining *why* |
| Trivial formatting or naming covered by linters | **No** | Encode directly in `ruff.toml`, `eslint.config.js`, or `analysis_options.yaml` |

---

## Reference Library (Progressive Disclosure)

Load the specific reference manual or asset below only when working on the corresponding architectural sub-task:

| Reference / Asset File | Read When... |
| :--- | :--- |
| [references/deep-modules-and-boundaries.md](references/deep-modules-and-boundaries.md) | Refactoring coupled modules, eliminating pass-through layers, or designing service/facade/repository boundaries across Django, Angular, and Flutter. |
| [references/adr-and-domain-glossary.md](references/adr-and-domain-glossary.md) | Establishing or auditing `GLOSSARY.md`, resolving naming drift across layers, or evaluating trade-offs for an Architecture Decision Record (ADR). |
| [references/api-contract-design.md](references/api-contract-design.md) | Designing REST/HTTP endpoints, OpenAPI 3.1 schemas, RFC 9457 error contracts, idempotency keys, cursor pagination, or versioning policies. |
| [assets/adr-template.md](assets/adr-template.md) | Creating a new ADR file in `docs/adr/` and needing the standardized Markdown structure and trade-off evaluation table. |

---

## Common Gotchas & Anti-Patterns

1. **Anemic Pass-Through Service Layers**: Creating a `UserService.get_user_by_id(id)` that solely calls `User.objects.get(id=id)`. If a layer adds zero domain validation, authorization, caching, or orchestration, delete the wrapper or fold it into a meaningful domain operation.
2. **Leaking Persistence or Transport Types Across Boundaries**: Returning Django `QuerySet` instances where a domain dataclass/DTO is expected, passing `HttpResponse` objects into Angular UI components, or catching `DioException` inside Flutter widgets.
3. **Configuration Explosion ("Throwing Complexity Over the Wall")**: Exposing 12 optional timeout, retry, and buffer parameters on a function instead of computing sensible adaptive defaults inside the module.
4. **Unbounded Collection Endpoints**: Shipping `GET /api/v1/orders` returning a raw JSON array `[...]`. Removing an unpaginated array later breaks every deployed mobile and web client; always wrap collections in `{ "data": [...], " pagination": { ... } }` from the first commit.
5. **Ad-Hoc Error Envelopes**: Mixing `{"error": "bad request"}`, `{"detail": "..."}`, and `{"message": "...", "fields": {...}}` across different endpoints. Standardize strictly on RFC 9457 Problem Details.

---

## Verification & Completion Checklist

Before declaring an architectural design or refactoring complete, verify all of the following:

- [ ] **Interface vs. Implementation Ratio**: Every new module or service exposes a narrower public API surface than the complexity it encapsulates internally.
- [ ] **No Circular Dependencies**: Module dependency graph is strictly acyclic (`import-linter` / `tach` in Python, `@nx/enforce-module-boundaries` or ESLint boundaries in TypeScript, layer imports in Dart).
- [ ] **Ubiquitous Language Alignment**: Newly introduced domain nouns and lifecycle states match `GLOSSARY.md` across backend, API schema, web, and mobile layers.
- [ ] **Contract Completeness**: Any new or modified API endpoint specifies OpenAPI 3.1 request/response schemas, pagination wrapper, idempotency behavior, and RFC 9457 error codes.
- [ ] **ADR Recorded**: Significant architectural trade-offs have a numbered ADR committed under `docs/adr/` with explicit rejected alternatives and operational consequences.
