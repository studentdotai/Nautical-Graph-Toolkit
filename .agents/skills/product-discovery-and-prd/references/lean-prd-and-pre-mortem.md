# Lean PRD Architecture & Pre-Mortem Risk Analysis

## Table of Contents
1. [Why Lean PRDs Beat 40-Page Waterfall Specs](#1-why-lean-prds-beat-40-page-waterfall-specs)
2. [Anatomy of a High-Signal Lean PRD](#2-anatomy-of-a-high-signal-lean-prd)
3. [Outcome Metrics vs. Output Metrics & Telemetry Contract](#3-outcome-metrics-vs-output-metrics--telemetry-contract)
4. [Scope Boundaries: P0 / P1 / P2 vs. Explicit Non-Goals](#4-scope-boundaries-p0--p1--p2-vs-explicit-non-goals)
5. [Full-Stack System Touchpoints (Django, Angular, Flutter)](#5-full-stack-system-touchpoints-django-angular-flutter)
6. [Shreyas Doshi Pre-Mortem Framework: Tigers, Paper Tigers, and Elephants](#6-shreyas-doshi-pre-mortem-framework-tigers-paper-tigers-and-elephants)
7. [Worked End-to-End Example: Multi-Currency Invoice Reconciliation](#7-worked-end-to-end-example-multi-currency-invoice-reconciliation)

---

## 1. Why Lean PRDs Beat 40-Page Waterfall Specs

A **Lean PRD** is a living alignment contract between Product, Design, Backend (Django), Frontend (Angular), Mobile (Flutter), and QA/Security. It is **1 to 3 pages long**, quick to scan, and ruthless about separating **immutable problem context & guardrails** from **iterable implementation details**.

```mermaid
flowchart LR
    A["Raw Stakeholder Request\n('Add bulk CSV export')"] --> G0["Phase 0: Frontier Grilling & Domain Model\n(❓ Qn Rounds + GLOSSARY.md / docs/adr/)"]
    G0 --> B["Problem & JTBD Framing\n(Why + Who + Baseline Pain)"]
    B --> C["Outcome & Guardrail Metrics\n(Leading Indicator + Counter-Metric)"]
    C --> D["Scope Matrix\n(P0 Must-Haves vs. Explicit Non-Goals)"]
    D --> E["Full-Stack Touchpoints\n(Django / Angular / Flutter / OWASP)"]
    E --> F["Pre-Mortem Gate\n(Tigers, Paper Tigers, Elephants)"]
    F --> G["Handoff to backlog-and-user-stories\n(Story Map + INVEST Slices)"]
```

### Two Synthesis Modes for `/agile:prd` (`to-spec` vs. Cold-Start Grilling)

1. **Post-Discovery Synthesis Mode (`to-spec` Behavior — No Re-Interviewing)**:
   - When `/agile:prd` is called in the same unbroken context window after `/agile:discover` (where the decision-tree frontier was already grilled and settled), **do NOT re-interview the user**.
   - Directly synthesize the settled decisions, canonical vocabulary from `GLOSSARY.md`, linked ADRs in `docs/adr/`, and codebase exploration facts into the 7 mandatory Lean PRD sections below, then pause at **Human Gate 1 (PRD Sign-Off)**.
2. **Cold-Start Synthesis Mode (Unsettled Idea)**:
   - When `/agile:prd [idea]` is called directly on a raw idea without prior `/agile:discover` rounds, first inspect the repo and run a focused **Phase 0 Frontier Grilling round** (`❓ Q1 ... ➡️ Recommended`) to lock high-leverage product/architecture branches and update `GLOSSARY.md` before emitting the Lean PRD (unless `--fast` is explicitly requested).

---

## 2. Anatomy of a High-Signal Lean PRD

Every production-ready Lean PRD contains seven mandatory sections and strictly enforces the canonical domain terms defined in `GLOSSARY.md`:

| Section | Core Question Answered | Max Length | Failure Mode if Omitted |
| :--- | :--- | :--- | :--- |
| **1. Document Metadata, Glossary & ADRs** | Is this Draft/Approved, and which `GLOSSARY.md` terms & `docs/adr/` decisions govern it? | 8 lines | Engineers build from a stale draft or invent conflicting domain nouns. |
| **2. Problem Statement & JTBD** | Who is struggling, when, why, and what is the quantified baseline cost? | 1–2 paragraphs | Team builds a technically working feature nobody uses. |
| **3. Outcome Metrics & Guardrails** | How do we prove value within 14–30 days without breaking system health? | 1 table | Launch declared "done" on deploy day; regressions go unnoticed. |
| **4. Scope Matrix (In vs. Out)** | What is P0 for launch, P1 fast-follow, and strictly Out of Scope? | 2 tables | Mid-sprint scope creep adds 3 weeks of gold-plating. |
| **5. User Journey & Edge States** | How does the user flow across happy path, empty, loading, error, and RBAC states? | 1 flow + state table | Frontend and mobile invent inconsistent error states. |
| **6. Full-Stack System Touchpoints** | How does this affect Django models/APIs, Angular web, Flutter mobile, and security? | 1 matrix | Breaking API changes crash older Flutter mobile versions. |
| **7. Pre-Mortem & Rollout Plan** | What are the Tigers, Paper Tigers, and Elephants, and how do we stage rollout? | 2 tables | Predictable production outages and unmitigated data bugs. |

---

## 3. Outcome Metrics vs. Output Metrics & Telemetry Contract

Never accept an output ("Ship endpoint X") as a success metric. Use the **Three-Part Telemetry Formula**:

$$\text{Metric Specification} = \text{Event / Query Definition} + \text{Baseline Value} + \text{Target Value by } T + \Delta t$$

### Telemetry Instrumentation Contract (Django + Angular + Flutter)

Define exact domain events in the PRD so backend and client engineers instrument them during sprint execution:

| Event Name | Emitted By | Trigger Condition | Required Properties |
| :--- | :--- | :--- | :--- |
| `reconciliation_batch_started` | Angular / Flutter | User clicks "Run Reconciliation" | `tenant_id`, `role`, `order_count`, `currency_count`, `client_platform` |
| `reconciliation_export_completed` | Django Celery Worker | Async export job finishes & signs S3 URL | `tenant_id`, `job_id`, `row_count`, `duration_ms`, `format` |
| `reconciliation_export_failed` | Django Celery Worker | Job fails validation or exceeds timeout | `tenant_id`, `job_id`, `error_code`, `retry_attempt` |

---

## 4. Scope Boundaries: P0 / P1 / P2 vs. Explicit Non-Goals

Use strict definitions for priority tiers inside the PRD:

- **P0 (Launch Blocker)**: The core JTBD cannot be completed safely without this requirement. If a P0 slips, the release does not ship.
- **P1 (Fast-Follow)**: High-value enhancements scheduled immediately after P0 validation; does not block initial cohort rollout.
- **Out of Scope (Non-Goal)**: Explicitly excluded from this initiative. Every Non-Goal MUST include a **Rationale** and **Re-evaluation Trigger** so stakeholders feel heard without bloating v1.

| Non-Goal Item | Why It Is Excluded Now (Rationale) | Re-Evaluation Trigger |
| :--- | :--- | :--- |
| Direct two-way NetSuite ERP OAuth sync | Adds 5+ weeks of partner certification and only 11% of target tenants use NetSuite. | When $>25\%$ of active users export CSVs $\ge 3\times/\text{week}$ and request direct ERP push. |
| Custom PDF invoice template designer | Solves branding aesthetics, not the Friday reconciliation time bottleneck. | Q3 Enterprise Self-Serve Billing initiative. |

---

## 5. Full-Stack System Touchpoints (Django, Angular, Flutter)

Because `Agent-Skills-VN` targets unified full-stack engineering across **Django**, **Angular**, and **Flutter**, every PRD must document cross-layer architectural impacts before story slicing:

| Layer | Architectural Checklist for PRD Sign-Off |
| :--- | :--- |
| **Django Backend (`django-backend`)** | 1. New models or nullable columns? (Zero-downtime expand/contract migration needed?)<br>2. Sync API ($<300\text{ ms}$) vs. Celery async background job ($>1,000$ rows)?<br>3. Idempotency key required on `POST` mutations?<br>4. Multi-tenant queryset isolation (`filter(organization_id=...)`) verified? |
| **Angular Web (`angular-frontend`)** | 1. Route guard & RBAC permission check (`canMatch`)?<br>2. Polling/SSE/WebSocket needed for async job progress?<br>3. Table virtualization or server-side cursor pagination required?<br>4. WCAG 2.1 AA keyboard navigation & screen-reader announcements specified? |
| **Flutter Mobile (`flutter-mobile`)** | 1. Full feature parity, read-only summary view, or excluded in v1?<br>2. Backward compatibility: Will new Django enum values break existing App Store / Play Store builds? (Always require `unknown` enum fallback).<br>3. Offline queue / local SQLite (Drift) impact? |
| **Security & Compliance (`owasp`)** | 1. Object-level authorization (BOLA / IDOR protection)?<br>2. Rate limiting tier (e.g., max 5 bulk exports/minute/tenant)?<br>3. Audit log entry required for PII/financial data access?<br>4. Presigned URL expiration window ($\le 15\text{ minutes}$)? |

---

## 6. Shreyas Doshi Pre-Mortem Framework: Tigers, Paper Tigers, and Elephants

Run this 20-minute exercise before finalizing any PRD. Prompt the team:
> *"Fast-forward 60 days. Our feature launch was a disaster—adoption is under 5%, on-call paged 4 times, or leadership pulled the plug. Write down every reason why."*

```mermaid
quadrantChart
    title Pre-Mortem Risk Triage Matrix
    x-axis Low Perceived Fear --> High Perceived Fear
    y-axis Low Actual Threat --> High Actual Threat
    quadrant-1 Tigers (Mitigate in P0 Scope)
    quadrant-2 Elephants (Surface & Spike Immediately)
    quadrant-3 Noise (Ignore)
    quadrant-4 Paper Tigers (Log as Non-Goal + Monitor)
    "50k-row sync timeout": [0.80, 0.88]
    "Cross-tenant S3 URL leak": [0.75, 0.95]
    "Dirty legacy tax ledger rows": [0.22, 0.90]
    "Mobile app enum crash": [0.30, 0.78]
    "Users want XML Lotus export": [0.82, 0.15]
    "Custom column color picker": [0.70, 0.10]
```

### Decision Protocol by Risk Type

1. **Tigers (High Perceived Fear + High Actual Threat)**:
   - Convert directly into a **P0 Architecture or Security Requirement** in the PRD.
   - Example: *Synchronous HTTP request timing out on >5,000 orders* $\rightarrow$ Mandate async Celery task + S3 presigned download + Angular polling toast in P0.
2. **Paper Tigers (High Perceived Fear + Low Actual Threat)**:
   - Calm stakeholder anxiety with data, move the feature request to **Out of Scope**, and add a lightweight metric to detect if the edge case ever materializes.
3. **Elephants (Low Vocal Discussion + High Actual Threat)**:
   - Usually hidden technical debt, dirty production data, or unclear team ownership.
   - Never sweep an Elephant into Sprint 1 hoping it works out; create a **4-to-8-hour Discovery/Data Spike** before Sprint Planning.

---

## 7. Worked End-to-End Example: Multi-Currency Invoice Reconciliation

### Problem Statement
Multi-entity Finance Admins (`FINANCE_ADMIN`) at mid-market tenants (300–10,000 orders/week) spend a median of **4.5 hours every Friday** manually exporting single-currency order batches, looking up daily FX rates, and merging tax breakdowns in Excel. This causes a **22% Friday SLA miss rate** on weekly financial close and generates **18 support tickets/month**.

### Pre-Mortem Summary Table

| Category | Risk Description | Impact | Likelihood | Action / Mitigation Owner |
| :--- | :--- | :--- | :--- | :--- |
| **Tiger** | Tenants with $>25,000$ weekly orders OOM the Django web worker if CSV is built in-memory. | Critical (502 outage) | High | Use `QuerySet.iterator(chunk_size=2000)` inside a dedicated `exports` Celery queue with streaming S3 multipart upload. (**Backend Lead**) |
| **Tiger** | Presigned S3 export URL shared or guessed across tenants exposes confidential financial PII. | Critical (Security breach) | Medium | Generate short-lived (10-min) presigned URLs only after verifying `request.user.organization_id == export_job.organization_id` and log every download in `AuditLog`. (**Security/Backend**) |
| **Elephant** | Historical orders prior to `2025-06-01` stored `fx_rate=NULL` in `OrderLineItem`, which will produce `NaN` totals. | High (Corrupt financial totals) | Confirmed (14% of legacy rows) | Run data backfill migration populating historical ECB daily rates before enabling date filters earlier than `2025-06-01`. (**Data/Backend Spike**) |
| **Paper Tiger** | "Finance admins might want real-time WebSocket progress bars showing exact percentage per 100 rows." | Low | Low (95% of jobs finish in $<6\text{s}$) | Use simple 2-second HTTP status polling in Angular with an indeterminate spinner and email link fallback if $>15\text{s}$. (**Frontend Lead**) |

### Worked Full-Stack Touchpoint Specification (From Approved PRD)

```yaml
initiative_id: PRD-2026-014
feature_flag: ff_multi_currency_reconciliation_v1
stack_touchpoints:
  django_backend:
    models_added:
      - apps.billing.models.ReconciliationExportJob (UUID PK, organization_id FK indexed, status enum)
    selectors:
      - apps.billing.selectors.reconciliation_line_items_qs (uses select_related('order') + iterator(chunk_size=2000))
    api_endpoints:
      - POST /api/v1/billing/reconciliation-exports/ (idempotency-key required, rate_limit: 5/min/tenant)
      - GET  /api/v1/billing/reconciliation-exports/{job_id}/ (enforces organization_id == request.user.organization_id)
    celery_queue: exports_high_memory (soft_time_limit=120s, hard_time_limit=150s, max_retries=2)
  angular_web:
    route: /billing/reconciliation (canMatch: [hasPermissionGuard('BILLING_EXPORT')])
    components:
      - ReconciliationToolbarComponent (standalone, OnPush, Signal-based job poller)
    accessibility:
      - aria-live="polite" announcement when async CSV export transitions from PROCESSING to COMPLETED
  flutter_mobile:
    v1_scope: OUT_OF_SCOPE (web-only workflow for Finance Admins)
    backward_compatibility:
      - AuditLogAction enum in shared mobile DTO must safely map unknown values to AuditLogAction.unknown
  security_and_compliance:
    rbac_roles_allowed: [ORG_OWNER, FINANCE_ADMIN]
    s3_presigned_url_ttl_seconds: 600
    audit_log_event: BILLING_RECONCILIATION_EXPORT_DOWNLOADED
```

### PRD Sign-Off Gate Checklist (Three Amigos Review)

Before transitioning `PRD-2026-014` from `In Review` to `Approved`, require explicit sign-off from all four perspectives:

| Reviewer Role | Core Sign-Off Question | Status |
| :--- | :--- | :---: |
| **Product Manager** | Does the P0 scope solve the validated JTBD and move the primary leading indicator? | `[x]` |
| **Backend / Data Lead** | Are query volumes, async thresholds, migrations, and tenant isolation boundaries realistic? | `[x]` |
| **Frontend / Mobile Lead** | Are empty, loading, error, forbidden, and backward-compatibility states unambiguous? | `[x]` |
| **QA / Security Lead** | Are negative test boundaries, rate limits, and PII/audit requirements testable? | `[x]` |

