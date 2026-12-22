# INVEST User Stories & Exhaustive Gherkin Acceptance Criteria

## Table of Contents
1. [Canonical User Story Anatomy (Mike Cohn Syntax + Full-Stack Context)](#1-canonical-user-story-anatomy-mike-cohn-syntax--full-stack-context)
2. [The INVEST Validation Matrix & Failure Remediation](#2-the-invest-validation-matrix--failure-remediation)
3. [Writing Deterministic Gherkin (`Given / When / Then`) Acceptance Criteria](#3-writing-deterministic-gherkin-given--when--then-acceptance-criteria)
4. [The 4 Mandatory Gherkin Verification Quadrants](#4-the-4-mandatory-gherkin-verification-quadrants)
5. [Copy-Ready Full-Stack User Story Template](#5-copy-ready-full-stack-user-story-template)
6. [Complete Worked Example: Tenant API Key Rotation Story](#6-complete-worked-example-tenant-api-key-rotation-story)

---

## 1. Canonical User Story Anatomy (Mike Cohn Syntax + Full-Stack Context)

A production-grade user story combines **human-centric intent** (Why & Who) with **deterministic verification** (Gherkin ACs) and **architectural guardrails** (Full-Stack Touchpoints):

```text
As a <Specific Persona + RBAC Role / Context>,
I want to <Concrete Capability / Action>,
So that <Measurable Outcome / Value Achieved>.
```

### Persona Specificity Rules
- **Banned**: *"As a user..."*, *"As a developer..."*, *"As the system..."*
- **Required**: Specify the exact domain persona, permission scope, and device/environment constraint:
  - *"As an Organization Billing Admin (`role=ORG_ADMIN`) on the Angular web portal..."*
  - *"As an Assigned Field Technician (`role=FIELD_TECH`) operating offline on the Flutter mobile app..."*
  - *"As an External Webhook Consumer authenticating with an HMAC-SHA256 signature..."*

---

## 2. The INVEST Validation Matrix & Failure Remediation

Run every candidate story through Bill Wake's **INVEST** gate during Backlog Refinement. If any criterion fails, apply the remediation before allowing the story into Sprint Planning:

| Criterion | Diagnostic Question | Symptom of Failure | Concrete Remediation |
| :--- | :--- | :--- | :--- |
| **I — Independent** | Can this story be developed, tested, and deployed in any order within the sprint without blocking on another in-flight story? | "We can't test `STORY-12` until `STORY-11` merges its Angular modal." | Merge the thin end-to-end flow into `STORY-11`, or stub the interface contract and slice by business rule instead of UI layer. |
| **N — Negotiable** | Does the story capture the *essence* of the need while leaving room for engineering to choose the cleanest implementation? | Story dictates exact CSS pixel padding or internal private helper method names inside the narrative. | Move visual tokens to the linked Figma spec and keep the story narrative focused on user behavior and SLA contracts. |
| **V — Valuable** | Does completing this story deliver observable value to a customer, internal operator, or security/reliability SLA? | "Create PostgreSQL migration for `audit_logs` table." | Combine the migration with the first user-visible audit event and read endpoint so value is demonstrable at Sprint Review. |
| **E — Estimable** | Does the team understand the domain rules and technical touchpoints well enough to size it within $\pm 1$ Fibonacci bucket? | Team debates between `3 points` and `13 points` because nobody knows how third-party Stripe webhooks behave on partial refunds. | Extract a 4-hour **Timeboxed Spike** to verify the webhook payload, then estimate the implementation story. |
| **S — Small** | Can a single engineer (or pair/AI agent) take this story from `In Progress` to `Done` (tested & merged) in $\le 3$ ideal days? | Story touches 9 Django models, 4 Angular routes, and 2 Flutter screens. | Apply the 9 Humanizing Work vertical splitting patterns in `references/user-story-mapping-and-splitting.md`. |
| **T — Testable** | Can QA or an automated test suite (`pytest`, Playwright, `flutter test`) prove pass/fail without subjective debate? | AC says: *"Search results should be relevant and load quickly."* | Replace with Gherkin scenarios specifying exact sort order, filter matches, and `p95 < 250ms` response latency. |

---

## 3. Writing Deterministic Gherkin (`Given / When / Then`) Acceptance Criteria

Gherkin provides a ubiquitous language shared by Product Managers, Django/Angular/Flutter Engineers, QA Automation, and AI Coding Agents.

### Gherkin Authoring Rules
1. **`Scenario:` Title Must State the Exact Rule & Expected Outcome**:
   - *Bad*: `Scenario: Test API key creation`
   - *Good*: `Scenario: Org Admin rotates active API key with 24-hour grace period for previous key`
2. **`Given` (Preconditions & Domain State)**:
   - Establish tenant context (`Organization A`), authenticated user role (`ORG_ADMIN`), and existing database records.
3. **`When` (Single Triggering Action)**:
   - Describe **one** user or API action per scenario. Avoid chaining multiple `When` steps (which indicates an E2E journey test rather than an acceptance criterion).
4. **`Then` (Observable Outcomes & Side Effects)**:
   - Assert the UI/HTTP response, database state mutation, security isolation, and emitted domain/audit events.
5. **Use `Scenario Outline:` + `Examples:` for Boundary & Role Matrices**:
   - Compress repetitive validation and RBAC checks into data-driven tables.

---

## 4. The 4 Mandatory Gherkin Verification Quadrants

Every user story in `Agent-Skills-VN` MUST include scenarios covering all four quadrants below:

```mermaid
quadrantChart
    title Mandatory 4-Quadrant Gherkin Coverage
    x-axis Functional Domain Rules --> Non-Functional & Security Boundaries
    y-axis Negative / Failure Paths --> Positive / Recovery Paths
    quadrant-1 Q4: UX States, Idempotency & SLAs
    quadrant-2 Q1: Happy Path & Core Business Logic
    quadrant-3 Q2: Validation & Input Boundaries (400/422)
    quadrant-4 Q3: RBAC, Auth & Tenant Isolation (401/403/404)
```

| Quadrant | What Must Be Tested | Automated Test Target |
| :--- | :--- | :--- |
| **Q1: Happy Path & Business Rules** | Primary success flow, calculations, state transitions, and `AuditLog` / analytics event emission. | `pytest-django` service test + Playwright / `flutter test` widget test |
| **Q2: Validation & Boundary Errors** | Missing required fields, min/max bounds, duplicate keys, expired tokens, or invalid state transitions (`400 Bad Request` / `422`). | Serializer / Form validation unit tests |
| **Q3: Security, RBAC & Tenant Isolation** | Unauthenticated (`401`), insufficient role (`403`), and cross-tenant object access (`404 Not Found` on foreign `organization_id`). | `pytest-django` security matrix test |
| **Q4: UX States, Idempotency & SLAs** | Skeleton/spinner during async calls, double-click idempotency protection, empty state, offline/5xx retry banner, and WCAG focus management. | Angular / Flutter component test |

---

## 5. Copy-Ready Full-Stack User Story Template

```markdown
## [STORY-ID]: [Concise Action-Oriented Title]

### 1. User Story Narrative
- **As a** [Specific Persona + Role (`role=...`) + Platform Context],
- **I want to** [Concrete capability or workflow action],
- **So that** [Quantified user/business outcome].

### 2. Full-Stack Implementation Touchpoints
- **Django 5.x Backend**: [Models, Services/Selectors, API Endpoint, Celery Task, QuerySet `organization_id` filter]
- **Angular 17+ Web**: [Route, Standalone Component, Signal State, Reactive Form, ARIA accessibility]
- **Flutter 3.x Mobile**: [Screen/Widget, Riverpod/Bloc Notifier, Drift Offline Cache, or `Out of Scope`]
- **Telemetry & Audit**: [Exact event name and `AuditLog` action code]

### 3. Gherkin Acceptance Criteria
#### Scenario 1 (Q1 - Happy Path): [Descriptive title]
- **Given** ...
- **When** ...
- **Then** ...

#### Scenario 2 (Q2 - Validation / Boundary Error): [Descriptive title]
- **Given** ...
- **When** ...
- **Then** ...

#### Scenario 3 (Q3 - RBAC & Multi-Tenant Isolation): [Descriptive title]
- **Given** ...
- **When** ...
- **Then** ...

#### Scenario 4 (Q4 - UI States & Idempotency): [Descriptive title]
- **Given** ...
- **When** ...
- **Then** ...

### 4. Out of Scope for This Story
- [Explicitly name adjacent features split into follow-up stories]
```

---

## 6. Complete Worked Example: Tenant API Key Rotation Story

### `[STORY-208]` Rotate Tenant Webhook Signing Secret with Grace Window

- **As a** Tenant Security Administrator (`role=SECURITY_ADMIN`) using the Angular Developer Settings portal,
- **I want to** rotate our active webhook HMAC signing secret with a configurable 1-to-72-hour dual-signing grace window,
- **So that** we can comply with 90-day key rotation policies without dropping in-flight webhook deliveries during deployment.

#### Gherkin Acceptance Criteria

```gherkin
Feature: Tenant Webhook Signing Secret Rotation

  Background:
    Given Organization "AcmeCorp" has an active webhook endpoint "wh_01HXYZ"
    And "wh_01HXYZ" currently has primary signing secret "sec_old_99a"

  Scenario: Q1 - Security Admin rotates secret with a 24-hour dual-signing grace window
    Given I am authenticated as "alice@acmecorp.com" with role "SECURITY_ADMIN" in "AcmeCorp"
    When I submit a rotation request for "wh_01HXYZ" with a grace_period_hours of 24
    Then the response status should be 200 OK
    And a new primary secret "sec_new_77b" is displayed once in a copyable masked dialog
    And outgoing webhooks for "wh_01HXYZ" include both "sec_new_77b" and "sec_old_99a" in the "X-Webhook-Signature-256" header for the next 24 hours
    And an immutable AuditLog entry "WEBHOOK_SECRET_ROTATED" is recorded for "AcmeCorp"

  Scenario Outline: Q2 - Reject invalid grace period boundaries
    Given I am authenticated as "alice@acmecorp.com" with role "SECURITY_ADMIN" in "AcmeCorp"
    When I submit a rotation request for "wh_01HXYZ" with a grace_period_hours of <hours>
    Then the response status should be 400 Bad Request
    And the field error for "grace_period_hours" should state "<error_message>"

    Examples:
      | hours | error_message                                      |
      | -1    | Grace period must be between 0 and 72 hours.       |
      | 73    | Grace period must be between 0 and 72 hours.       |

  Scenario Outline: Q3 - Enforce RBAC permissions and strict multi-tenant isolation
    Given I am authenticated as "<user_email>" with role "<role>" in "<org_name>"
    When I attempt to rotate the secret for "AcmeCorp" webhook "wh_01HXYZ"
    Then the response status should be <http_status>
    And the primary secret for "wh_01HXYZ" must remain "sec_old_99a"

    Examples:
      | user_email          | role           | org_name  | http_status       |
      | viewer@acmecorp.com | READ_ONLY      | AcmeCorp  | 403 Forbidden     |
      | eve@rivalcorp.com   | SECURITY_ADMIN | RivalCorp | 404 Not Found     |

  Scenario: Q4 - Prevent duplicate rotation on rapid double-click and manage UI focus
    Given I am on the Angular Webhook Detail view for "wh_01HXYZ"
    When I click "Confirm Key Rotation" twice within 200 milliseconds
    Then the "Confirm Key Rotation" button is immediately disabled with an aria-busy spinner
    And only 1 POST request is dispatched with a unique "Idempotency-Key" header
    And keyboard focus moves automatically to the "Copy New Secret" button when the modal updates
```
