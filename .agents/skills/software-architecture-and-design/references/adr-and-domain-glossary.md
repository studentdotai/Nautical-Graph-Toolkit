# Ubiquitous Language, Domain Glossaries, and Architecture Decision Records

## Table of Contents
1. [Why Ubiquitous Language Prevents Architectural Drift](#1-why-ubiquitous-language-prevents-architectural-drift)
2. [Maintaining `GLOSSARY.md` Across Full-Stack Repositories](#2-maintaining-glossarymd-across-full-stack-repositories)
3. [Naming Disambiguation Matrix](#3-naming-disambiguation-matrix)
4. [Architecture Decision Records (ADR) Lifecycle](#4-architecture-decision-records-adr-lifecycle)
5. [Weighted Trade-Off Evaluation Matrix](#5-weighted-trade-off-evaluation-matrix)
6. [ADR Anti-Patterns & Quality Gate](#6-adr-anti-patterns--quality-gate)
7. [Automated Ubiquitous Language & Architecture Linting](#7-automated-ubiquitous-language--architecture-linting)

---

## 1. Why Ubiquitous Language Prevents Architectural Drift

In multi-tier systems (Django backend + OpenAPI contract + Angular web app + Flutter mobile app), up to 40% of integration bugs and accidental complexity stem from **semantic drift**—where the same real-world domain concept is named differently in each layer, or a single overloaded word (`Account`, `Order`, `Status`, `User`) means three distinct things depending on the directory.

### Core Rules of Ubiquitous Language
1. **One Canonical Term per Domain Concept**: If the business domain defines a workspace container as an `Organization`, it must be `Organization` in `models.py`, `OrganizationDto` in OpenAPI, `Organization` in Angular models, and `Organization` in Dart. Never mix `Tenant`, `Company`, `Workspace`, and `Account` for the same entity.
2. **Ban Translation Glue Inside the Same Bounded Context**: Do not write mapper functions whose sole job is renaming `customer_org_id` to `workspaceId` to `accountUuid` across internal services.
3. **Qualify Overloaded Nouns**: Replace vague nouns (`Status`, `Data`, `Item`, `Record`, `Manager`, `Processor`) with precise domain terms (`FulfillmentLifecycleState`, `InvoiceLineItem`, `SettlementLedgerEntry`).

---

## 2. Maintaining `GLOSSARY.md` Across Full-Stack Repositories

Every repository (or monorepo root) should maintain a living `GLOSSARY.md`. Before introducing a new database table, API resource, or feature module, verify its terms against `GLOSSARY.md`.

### Canonical `GLOSSARY.md` Entry Format
```markdown
## Core Domain Entities

| Canonical Term | Definition & Invariants | Explicitly Forbidden Synonyms | Stack Identifiers |
| :--- | :--- | :--- | :--- |
| **Organization** | Top-level billing and data-isolation boundary owning Members and Subscriptions. Must have >= 1 active Owner. | `Tenant`, `Company`, `Client`, `Account`, `Workspace` | Django: `apps.iam.models.Organization`<br>OpenAPI: `Organization`<br>TS/Dart: `Organization` |
| **Member** | The join entity linking an authenticated `Identity` (`User`) to a specific `Organization` with assigned RBAC roles. | `OrgUser`, `Staff`, `Employee`, `Participant` | Django: `apps.iam.models.OrganizationMember`<br>OpenAPI: `OrganizationMember`<br>TS/Dart: `OrganizationMember` |
| **Invoice** | Immutable financial demand issued at the close of a Billing Cycle. Once `ISSUED`, line items cannot be mutated (use a `CreditNote`). | `Bill`, `Receipt`, `Statement`, `ChargeSheet` | Django: `apps.billing.models.Invoice`<br>OpenAPI: `Invoice`<br>TS/Dart: `Invoice` |
```

---

## 3. Naming Disambiguation Matrix

When refactoring legacy codebases that suffer from terminology collisions, apply this disambiguation protocol:

| Ambiguous Legacy Term | Distinct Underlying Concepts | Disambiguated Canonical Terms |
| :--- | :--- | :--- |
| `User` | 1. Authentication credentials & global login identity<br>2. Membership & role within a specific tenant<br>3. Public-facing customer profile | 1. `Identity` / `UserAccount`<br>2. `OrganizationMember`<br>3. `CustomerProfile` |
| `Order` | 1. Mutable shopping cart prior to checkout<br>2. Confirmed commercial purchase<br>3. Warehouse physical shipment package | 1. `CheckoutDraft`<br>2. `PurchaseOrder`<br>3. `FulfillmentShipment` |
| `Transaction` | 1. External payment gateway charge attempt<br>2. Double-entry accounting book record | 1. `PaymentAttempt`<br>2. `LedgerEntry` |
| `Delete` | 1. User-initiated archival (reversible)<br>2. GDPR right-to-erasure anonymization<br>3. Hard SQL row removal | 1. `archive_<entity>()`<br>2. `redact_<entity>_pii()`<br>3. `purge_<entity>_permanently()` |

---

## 4. Architecture Decision Records (ADR) Lifecycle

An **Architecture Decision Record (ADR)** is a short, version-controlled Markdown document (`docs/adr/NNNN-decision-slug.md`) that captures a single significant architectural decision, its context, the alternatives considered, and its operational consequences.

### Directory & Naming Convention
```text
docs/adr/
├── 0001-use-transactional-outbox-for-domain-events.md
├── 0002-standardize-on-rfc9457-problem-details.md
├── 0003-adopt-cursor-pagination-for-ledger-endpoints.md
└── README.md   # Index table of all ADRs and their current status
```

### ADR Status Transitions
```text
[Proposed] ──(Team Review / Spike Verification)──> [Accepted]
                                                       │
     ┌─────────────────────────────────────────────────┴────────────────────────┐
     ▼                                                                          ▼
[Deprecated] (Context no longer applies)                        [Superseded by ADR-XXXX]
```

> [!IMPORTANT]
> **Immutable History Rule**: Never overwrite or delete an older `Accepted` ADR when changing course months later. Instead, create a new ADR (e.g., `0014-migrate-from-sse-to-websockets.md`), set its status to `Accepted`, and update the old ADR's status header to `Superseded by [ADR-0014](0014-migrate-from-sse-to-websockets.md)`.

---

## 5. Weighted Trade-Off Evaluation Matrix

Every ADR must evaluate **at least two genuine alternatives** (including "Do Nothing / Status Quo" where applicable) against explicit system constraints. Do not invent strawman alternatives just to justify a pre-selected tool.

### Example: Selecting a Real-Time Notification Transport (Django -> Angular/Flutter)

| Evaluation Criterion (Weight) | Option A: Short Polling (15s) | Option B: Server-Sent Events (SSE) | Option C: Bidirectional WebSockets (Django Channels) |
| :--- | :--- | :--- | :--- |
| **Operational Simplicity (30%)** | **5/5** — Standard WSGI/ASGI views, zero sticky state | **4/5** — Standard HTTP/2 streaming via ASGI | **2/5** — Requires Redis channel layer, connection state management |
| **Battery & Mobile Data Impact (25%)** | **1/5** — High radio wake-ups and empty 200 OK overhead | **4/5** — Single multiplexed HTTP/2 stream while foregrounded | **4/5** — Low framing overhead, requires custom ping/pong |
| **Latency (< 1s Target) (25%)** | **1/5** — Mean latency 7.5s | **5/5** — Sub-100ms push delivery | **5/5** — Sub-50ms bidirectional delivery |
| **Proxy / Corporate Firewall Compatibility (20%)** | **5/5** — Universal HTTP GET | **5/5** — Standard HTTPS over port 443 | **3/5** — Upgrade handshakes occasionally blocked by legacy proxies |
| **Weighted Score** | **2.80 / 5.00** | **4.45 / 5.00 (Selected)** | **3.45 / 5.00** |

---

## 6. ADR Anti-Patterns & Quality Gate

Before marking an ADR `Accepted`, run through this checklist using the template in [assets/adr-template.md](../assets/adr-template.md):

1. **Missing Concrete Constraints**:
   - *Bad Context*: "We need a fast database for analytics."
   - *Good Context*: "The billing dashboard queries 90-day aggregations across 45M `LedgerEntry` rows with a P95 latency budget of 300ms at 120 RPS, without adding a separate OLAP cluster in Q2."
2. **Hiding Negative Consequences**:
   - Every architectural choice has a downside (increased memory footprint, eventual consistency lag, operational runbook burden, steeper onboarding). An ADR with zero negative consequences in its `Consequences` section is sales copy, not engineering documentation.
3. **Unverifiable Compliance**:
   - Always state **how** the decision will be enforced (e.g., "Enforced via OpenAPI spectral lint rule `require-rfc9457-error-response` in CI" or "Enforced via `import-linter` contract `domain_isolation`").

---

## 7. Automated Ubiquitous Language & Architecture Linting

Keep `GLOSSARY.md` and ADR boundaries alive by integrating automated checks into pre-commit and CI:

### Example: Enforcing ADR Module Boundaries with `import-linter` (`.importlinter`)
```ini
[importlinter]
root_package = apps
include_external_packages = True

[importlinter:contract:adr_0005_domain_layer_isolation]
name = Domain services and selectors must never import from API presentation views
type = forbidden
source_modules =
    apps.billing.services
    apps.billing.selectors
    apps.billing.models
forbidden_modules =
    apps.billing.api
    apps.iam.api

[importlinter:contract:adr_0006_cross_context_boundaries]
name = Bounded contexts must communicate via services/events, never direct model imports
type = layers
layers =
    apps.billing.api : apps.iam.api
    apps.billing.services : apps.iam.services
    apps.billing.models : apps.iam.models
```

### Example: Auditing Forbidden Glossary Synonyms in CI
```bash
# Reject forbidden synonym 'Tenant' or 'ClientAccount' in newly added domain models/schemas
rg --type py --type ts --type dart -i "\b(TenantModel|ClientAccount|CustomerWorkspace)\b" apps/ src/ lib/
```
