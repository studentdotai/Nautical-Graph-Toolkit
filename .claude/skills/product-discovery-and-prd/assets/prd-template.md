# Lean Product Requirements Document (PRD): [Initiative / Feature Name]

| Field | Value |
| :--- | :--- |
| **Document ID & Status** | `PRD-YYYY-NNN` — `Draft` \| `In Review` \| `Approved` \| `Superseded` |
| **Product / Tech Owners** | **PM**: `@owner` \| **Tech Lead**: `@lead` \| **Design**: `@designer` |
| **Target Release & Stack** | `YYYY-MM / Sprint NN` — [Active project stack from `scrumban-docs/specs/project-context.md`] |
| **Domain Glossary & ADRs** | **Glossary**: `GLOSSARY.md` (`[CanonicalTerm1]`, `[CanonicalTerm2]`) \| **ADRs**: `docs/adr/NNNN-slug.md` (or `None`) |
| **Last Updated** | `YYYY-MM-DD` |

---

## 1. Executive Summary & Problem Statement

- **Who is impacted (Target Persona & Segment)**:
  - [e.g., Multi-entity Finance Admins (`role=FINANCE_ADMIN`) at tenants processing >300 orders/week]
- **Canonical Domain Vocabulary (`GLOSSARY.md` Alignment)**:
  - **[CanonicalTerm]**: [1-sentence domain definition; _Avoid_: rejected synonyms]
- **Current Baseline Pain & Evidence**:
  - [Quantified time lost, error rate, support ticket volume, session replay findings, and current workaround]
- **Core Job-to-be-Done (JTBD)**:
  - **When** `[specific trigger / struggling moment]`, **I want to** `[core capability / progress]`, **so I can** `[measurable outcome without existing friction]`.
- **Cost of Inaction**:
  - [What happens to churn, SLA, revenue, or engineering toil if we do not solve this in the next quarter?]

---

## 2. Outcome Metrics, Guardrails & Telemetry Contract

### 2.1 Success Metrics & Guardrails

| Metric Tier | Metric Definition | Current Baseline | Target (30d Post-GA) | Counter-Metric / Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Outcome (Leading)** | [e.g., Median time from workflow start to validated completion] | [e.g., 270 min] | [e.g., < 12 min] | Error / rollback rate < 0.5% |
| **Adoption & Engagement** | [e.g., % of eligible active users completing workflow >= 1x/week] | [0%] | [>= 65%] | Support tickets <= baseline |
| **System Health Guardrail** | [e.g., p95 API latency / async worker queue lag] | [N/A] | [p95 < 400ms] | DB CPU < 70%, 5xx rate < 0.1% |

### 2.2 Required Analytics & Audit Events

| Event Name | Source Layer | Trigger Condition | Mandatory Payload Attributes |
| :--- | :--- | :--- | :--- |
| `[domain_action_started]` | Client / UI / CLI | [User or caller initiates workflow] | `tenant_id` (if applicable), `actor_role`, `client_version` |
| `[domain_action_succeeded]` | Backend / Core Service | [Transaction or async job commits] | `tenant_id`, `duration_ms`, `record_count` |
| `[domain_action_failed]` | Backend / Core Service | [Validation or system failure] | `tenant_id`, `error_code`, `is_retryable` |

---

## 3. Scope Boundaries (In Scope vs. Explicit Non-Goals)

### 3.1 In Scope Requirements

| ID | Priority | Requirement Summary | Target Persona | Validation / Acceptance Signal |
| :--- | :---: | :--- | :--- | :--- |
| `REQ-01` | **P0** | [Core capability required for v1 launch] | [Persona] | [Measurable behavior] |
| `REQ-02` | **P0** | [Security / RBAC / multi-tenant isolation requirement] | [Persona] | [Zero cross-tenant leakage] |
| `REQ-03` | **P1** | [Fast-follow enhancement after P0 validation] | [Persona] | [Measurable behavior] |

### 3.2 Explicit Out of Scope (Non-Goals)

| Excluded Capability | Why It Is Out of Scope for v1 | Re-Evaluation Trigger |
| :--- | :--- | :--- |
| [Excluded feature 1] | [Evidence/cost rationale] | [Metric or customer threshold to revisit] |
| [Excluded feature 2] | [Evidence/cost rationale] | [Metric or customer threshold to revisit] |

---

## 4. User Journey & UI State Matrix

| State | Trigger / Condition | Expected User Experience & Copy | Recovery / Next Action |
| :--- | :--- | :--- | :--- |
| **Empty State** | Zero eligible records match filter | Clear explanation + primary CTA to reset filters or import data | Reset filter / Create record |
| **Loading / Async Progress** | Request takes > 300ms or runs in Celery | Skeleton loader or progress banner with job status | Poll every 2s + allow background navigation |
| **Happy Path Success** | Workflow completes within SLA | Confirmation toast + audit timestamp + primary download/view action | View/Download result |
| **Validation / User Error (4xx)** | Invalid input or business rule violation | Field-level inline error message explaining exact fix | Highlight field & preserve user input |
| **Forbidden / RBAC (403)** | User lacks required permission | Disabled control with tooltip explaining required role | Request access from Org Admin |
| **System / Network Failure (5xx / Offline)** | Timeout, worker failure, or offline client | Non-destructive error banner with correlation ID & retry button | Safe idempotent retry |

---

## 5. System Touchpoints & Security Readiness

> Load only the stack-specific touchpoint questions from the project's active stack overlays (declared in `scrumban-docs/specs/project-context.md` and installed skills' `references/scrumban-overlay.md`). Mark unused layers `N/A`.

| Architectural Layer | Impact Summary & Architectural Decisions |
| :--- | :--- |
| **Backend / Domain & Data Layer** | - **Models / Storage / Migrations**: [New entities, indexes, zero-downtime migration steps]<br>- **Services / Core Logic**: [Domain logic boundaries, query/performance constraints]<br>- **APIs / CLI / Async Jobs**: [Contracts, background workers, idempotency, pagination] |
| **Client UI / Presentation Layer** | - **Views, Routes & Guards**: [Screens/routes, permission guards, or `N/A` for headless/CLI]<br>- **State & Forms**: [Client state updates, validation, empty/loading/error states]<br>- **Accessibility & Responsiveness**: [WCAG 2.1 AA keyboard/ARIA, viewport/platform parity] |
| **Secondary Clients / Integrations** | - **Parity Decision**: [`Full Parity` \| `Read-Only` \| `Out of Scope for v1 (API additive)` \| `N/A`]<br>- **Backward Compatibility**: [Older client binaries, external webhooks, third-party APIs] |
| **Security, Privacy & Trust Boundaries** | - **Authorization**: [RBAC/ABAC rules, tenant/owner isolation, or `N/A - no trust boundary`]<br>- **Input & Data Protection**: [Validation, PII masking, secrets, encryption/TTL]<br>- **Abuse Prevention & Audit**: [Rate limits, resource caps, immutable audit logs] |

---

## 6. Pre-Mortem Risk Analysis (Tigers, Paper Tigers & Elephants)

| Classification | Risk Description | Severity | Mitigation Strategy & Pre-Launch Gate | Owner |
| :--- | :--- | :---: | :--- | :--- |
| **Tiger** | [Real technical, security, or adoption threat] | High | [Concrete engineering/product mitigation required before GA] | `@owner` |
| **Elephant** | [Unspoken data quality, legacy debt, or dependency truth] | High | [Immediate timeboxed spike before Sprint Planning] | `@owner` |
| **Paper Tiger** | [Vocal edge-case concern with low empirical probability] | Low | [Document as Non-Goal; monitor via telemetry event] | `@owner` |

---

## 7. Rollout Plan & Open Questions

### 7.1 Phased Rollout & Feature Flag Strategy
- **Feature Flag Name**: `ff_<feature_slug>_enabled`
- **Stage 1 (Internal / Dogfood)**: 100% internal staging & QA tenants.
- **Stage 2 (Design Partners / Beta)**: 5–10 opt-in tenants for 7 days; verify Primary Outcome & Guardrails.
- **Stage 3 (General Availability)**: 10% $\rightarrow$ 50% $\rightarrow$ 100% cohort ramp with automated rollback if 5xx $> 0.5\%$.

### 7.2 Settled Frontier Decisions, ADRs & Remaining Open Questions

| # | Decision / Question | Options Considered | Settled Decision / Proposed Default | Artifact / Owner & Due Date |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [Settled architectural trade-off] | [Option A vs. Option B] | [Chosen option & rationale] | `docs/adr/NNNN-slug.md` (or PRD Sec 5) |
| 2 | [External stakeholder question] | [Option A vs. Option B] | [Proposed default if undecided] | `@owner` (`YYYY-MM-DD` / `to-questionnaire-<slug>.md`) |
