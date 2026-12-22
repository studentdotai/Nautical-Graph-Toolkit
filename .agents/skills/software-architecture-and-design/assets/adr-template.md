# ADR-NNNN: [Short Imperative Title of Decision]

- **Status**: Proposed | Accepted | Deprecated | Superseded by [ADR-XXXX](XXXX-slug.md)
- **Date**: YYYY-MM-DD
- **Deciders**: [Names or Roles]
- **Bounded Context / Modules Affected**: [e.g., `apps/billing`, `features/checkout`, `packages/api-contract`]

---

## 1. Context and Problem Statement

Describe the architectural problem, business forces, and concrete technical constraints driving this decision.
- **Scale / Load Profile**: [e.g., RPS, dataset size, payload size]
- **Latency / SLO Budget**: [e.g., P95 < 200ms]
- **Team / Operational Constraints**: [e.g., existing PostgreSQL + Redis stack, offline mobile support]

---

## 2. Decision Drivers

- **Driver 1**: [e.g., Zero lost domain events during broker restarts]
- **Driver 2**: [e.g., Minimize cognitive load and local dev setup complexity]
- **Driver 3**: [e.g., Strict tenant data isolation]

---

## 3. Considered Options

1. **Option 1**: [Selected Option Name]
2. **Option 2**: [Alternative A]
3. **Option 3**: [Alternative B / Status Quo]

### Trade-Off Evaluation Matrix

| Criterion (Weight) | Option 1 | Option 2 | Option 3 |
| :--- | :--- | :--- | :--- |
| **Correctness & Reliability (35%)** | [Score & Rationale] | [Score & Rationale] | [Score & Rationale] |
| **Operational Simplicity (30%)** | [Score & Rationale] | [Score & Rationale] | [Score & Rationale] |
| **Performance / Latency (20%)** | [Score & Rationale] | [Score & Rationale] | [Score & Rationale] |
| **Developer Experience (15%)** | [Score & Rationale] | [Score & Rationale] | [Score & Rationale] |

---

## 4. Decision Outcome

Chosen option: **[Option 1]**, because [1-2 sentence synthesis of why it best satisfies the decision drivers and constraints].

### Positive Consequences
- [e.g., Eliminates dual-write race conditions between PostgreSQL and Celery/RabbitMQ]
- [e.g., Simplifies integration tests by asserting against the database outbox table]

### Negative Consequences & Mitigations
- **Trade-off**: [e.g., Adds polling/CDC lag of ~100–500ms before external dispatch]
  - **Mitigation**: [e.g., Use `LISTEN/NOTIFY` wakeup with fallback 1s polling interval]

---

## 5. Verification & Automated Enforcement

- **Linter / Architecture Test**: [e.g., `import-linter` rule or `pytest` schema check]
- **Observability / Alerting**: [e.g., Prometheus gauge `outbox_unpublished_age_seconds > 30`]
