# Definition of Ready (DoR) & Definition of Done (DoD) Quality Gates

## Table of Contents
1. [Why Explicit DoR and DoD Gates Prevent Technical Debt](#1-why-explicit-dor-and-dod-gates-prevent-technical-debt)
2. [Enforceable Definition of Ready (DoR) Checklist (Pre-Sprint Gate)](#2-enforceable-definition-of-ready-dor-checklist-pre-sprint-gate)
3. [Universal Definition of Done (DoD) Checklist (Pre-Close Gate)](#3-universal-definition-of-done-dod-checklist-pre-close-gate)
4. [Modular Stack-Specific DoD Overlays (Load Only Active Stacks)](#4-modular-stack-specific-dod-overlays-load-only-active-stacks)
5. [Tiered DoD Model: Story DoD vs. Sprint DoD vs. Release DoD](#5-tiered-dod-model-story-dod-vs-sprint-dod-vs-release-dod)
6. [Copy-Ready PR & Ticket Closure Verification Template](#6-copy-ready-pr--ticket-closure-verification-template)

---

## 1. Why Explicit DoR and DoD Gates Prevent Technical Debt

In Scrum, the **Definition of Ready (DoR)** protects engineers from pulling ambiguous, un-estimable tickets into a sprint, while the **Definition of Done (DoD)** protects customers and the codebase from half-tested, insecure, or undocumented increments.

```mermaid
flowchart LR
    Backlog["Product Backlog\n(Raw Stories)"] --> DoR{"Gate 1:\nPasses DoR?"}
    DoR -- "No (Missing ACs / Unspiked)" --> Refine["Return to Backlog Refinement\n(Three Amigos Huddle)"]
    DoR -- "Yes (INVEST + 4-Q Gherkin)" --> Sprint["Sprint Backlog\n(In Progress)"]
    Sprint --> DoD{"Gate 2:\nPasses DoD?"}
    DoD -- "No (Failing Tests / Missing Security)" --> Fix["Remediate Before Merge\n(Keep in In Progress/Review)"]
    DoD -- "Yes (TDD + OWASP + Docs)" --> Increment["Shippable Increment\n(Sprint Review Ready)"]
```

---

## 2. Enforceable Definition of Ready (DoR) Checklist (Pre-Sprint Gate)

Run this audit during **Backlog Refinement** (mid-sprint lookahead) and as a final gate at **Sprint Planning**. Any story scoring `< 100%` on Mandatory items stays out of the Sprint Backlog:

| # | DoR Dimension | Verification Rule | Owner |
| :-: | :--- | :--- | :--- |
| 1 | **Problem & Persona Clarity** | Written in `As a <Specific Role> / I want / So that` format linked to an approved PRD or defect report. | Product Owner |
| 2 | **Vertical Slice Value** | Delivers observable user or system SLA value end-to-end (not a horizontal "database-only" task). | Tech Lead + PO |
| 3 | **4-Quadrant Gherkin ACs** | Explicit `Given/When/Then` scenarios cover: (Q1) Happy Path, (Q2) Validation (`400`), (Q3) Auth/RBAC & Tenant Isolation (`401/403/404`), and (Q4) UI Loading/Empty/Error states. | PO + QA/Eng |
| 4 | **API & UX Contracts Agreed** | Figma/wireframe states and JSON request/response contract (field names, types, status codes) are documented on the ticket. | Design + Eng |
| 5 | **Security & Privacy Scoped** | PII/PHI exposure, OWASP rate-limit tier, and `organization_id` tenant scoping rules are explicitly stated. | Tech Lead |
| 6 | **Sized & Small ($\le 3$ Days)** | Estimated by the engineering team at $\le 5$ Story Points (or $\le 3$ ideal dev-days). | Development Team |
| 7 | **Dependencies Clear** | External API keys, predecessor migrations, or third-party sandbox environments are available right now. | Scrum Master / Lead |

---

## 3. Universal Definition of Done (DoD) Checklist (Pre-Close Gate)

Every User Story, Bug Fix, or Technical Enabler across `Agent-Skills-VN` must satisfy these 8 universal quality gates before transitioning to `Done`:

1. **All Gherkin Acceptance Criteria Verified**:
   - Every Q1, Q2, Q3, and Q4 scenario in the story is verified by automated tests and demonstrated in staging/local integration.
2. **Test-Driven Development (TDD) & CI Green**:
   - Unit and integration tests written alongside or prior to implementation; full CI pipeline (linters, type checks, test suites) passes with 0 errors and coverage on new domain logic $\ge 85\%$.
3. **Strict Multi-Tenant & RBAC Security (OWASP)**:
   - Object-level authorization enforced (`organization_id` scoping verified with cross-tenant negative test returning `404`/`403`); zero hardcoded secrets; inputs validated and sanitized.
4. **Code Review & Static Analysis Approved**:
   - Pull Request reviewed and approved by at least 1 peer engineer (or verified against architectural review checklist); zero unresolved linter, SAST, or dependency vulnerability alerts.
5. **Database & API Backward Compatibility**:
   - Migrations are reversible and zero-downtime safe (expand-then-contract); API changes do not break existing deployed Flutter mobile clients or external webhook consumers.
6. **Observability, Telemetry & Audit Logging**:
   - Structured logs include correlation/request IDs; required product analytics events and security `AuditLog` entries are emitted and verified; no PII leaked in log messages.
7. **UX States & Accessibility (WCAG 2.1 AA)**:
   - Empty, loading, validation error, and network failure states are rendered gracefully; keyboard navigation, focus traps, color contrast ($\ge 4.5:1$), and ARIA labels are verified.
8. **Documentation & Knowledge Sync**:
   - OpenAPI / Swagger schema updated automatically or committed; README, `.env.example`, or Architecture Decision Record (ADR) updated if configuration changed.

---

## 4. Modular Stack-Specific DoD Overlays (Load Only Active Stacks)

Instead of hardcoding every framework into universal Scrum rules, each stack skill ships a modular **`references/scrumban-overlay.md`** defining its PRD touchpoints, DoD & fresh-auditor checklist, and verification commands. Load **only** the overlays listed under **Active Stack Overlays** in `scrumban-docs/specs/project-context.md`:

| Stack Module | Installed Skill Providing `references/scrumban-overlay.md` | Applies When... |
| :--- | :--- | :--- |
| **Django Backend** | `django-backend-architect` | Repo uses Django models, ORM selectors/services, migrations, or DRF/Ninja/Celery. |
| **Modern Angular Web** | `angular-modern-architect` | Repo uses Angular standalone components, Signals, SSR, or reactive forms. |
| **Flutter Mobile** | `flutter-architecture-and-state` | Repo uses Flutter/Dart (`pubspec.yaml`), Riverpod/BLoC, or `go_router`. |
| **Generic Python & CLI** | `secure-coding-python` | Repo is a Python library, data pipeline, or CLI tool without a web framework. |
| **Future / Custom Stack** | `<your-stack-skill>` (or project-local `scrumban-docs/specs/stack-overlays/<stack>.md`) | Adding Go, Rust, React/Next.js, FastAPI, or another stack without editing core `agile-scrum-kanban` skills. |

> **Rule for Auditors & Builders**: Skip overlays for stacks not active in the current project. To add a new stack, author a 4-section `scrumban-overlay.md` (Touchpoints, DoR/DoD Checklist, Verification Commands, Card Template Hints) and register it in `scrumban-docs/specs/project-context.md`.

---

## 5. Tiered DoD Model: Story DoD vs. Sprint DoD vs. Release DoD

For enterprise or regulated deployments, layer your Definition of Done across three horizons:

| Horizon | When Enforced | Additional Verification Gates |
| :--- | :--- | :--- |
| **Level 1: Story DoD** | Every single PR / ticket before moving to `Done` column | All Universal DoD + Stack-Specific DoD gates above. |
| **Level 2: Sprint DoD** | Before Sprint Review at the end of every Sprint | - All `Done` stories deployed and integrated together in staging/pre-prod.<br>- Full E2E regression suite (Playwright / Patrol) green.<br>- Sprint Goal outcome telemetry verified in staging. |
| **Level 3: Release / GA DoD** | Before toggling feature flag to 100% production cohort | - Load / stress test at $2\times$ peak traffic.<br>- Runbook, alert thresholds (PagerDuty/Sentry), and instant rollback procedure verified.<br>- Release notes and support enablement docs published. |

---

## 6. Copy-Ready PR & Ticket Closure Verification Template

Attach this verification checklist to every Pull Request and ticket closure comment:

```markdown
### Definition of Done (DoD) Verification — `[STORY-ID]`

#### 1. Acceptance Criteria & Test Coverage
- [x] Q1 Happy Path, Q2 Validation (`400`), Q3 RBAC/Tenant Isolation (`403/404`), and Q4 UI states covered by automated tests.
- [x] Backend: `pytest` passing (`X` new tests added, N+1 query count asserted).
- [x] Frontend/Mobile: `ng test` / `flutter test` + E2E specs passing.

#### 2. Security, Data & Compatibility
- [x] Multi-tenant isolation verified (`organization_id` filter + negative cross-tenant test).
- [x] Database migrations are backward-compatible and indexed (`makemigrations --check` clean).
- [x] API changes are additive/backward-compatible with deployed Flutter mobile versions.

#### 3. UX, Observability & Docs
- [x] Loading, empty, error, and WCAG 2.1 AA keyboard/ARIA states verified.
- [x] Analytics / `AuditLog` events emitted with zero PII in application logs.
- [x] OpenAPI schema / `.env.example` / technical docs updated.
```

---

## 7. Automated CI/CD Enforcement Mapping for DoD Gates

A Definition of Done that relies 100% on human memory during code review will eventually slip under deadline pressure. Automate every deterministic DoD check inside your GitHub Actions / GitLab CI pipeline:

| DoD Gate Requirement | Automated CI Stage & Tooling | Failure Threshold (Blocks Merge) |
| :--- | :--- | :--- |
| **Formatting & Static Lint** | `ruff check` + `ruff format --check` (Django)<br>`eslint` + `prettier` (Angular)<br>`flutter analyze` (Flutter) | Any error or warning (`--max-warnings=0`) |
| **Static Type Safety** | `mypy` / `pyright` (Django)<br>`ng build --configuration production` (Angular)<br>`dart analyze --fatal-infos` (Flutter) | Any type mismatch or implicit `any` |
| **Migration & Schema Drift** | `python manage.py makemigrations --check --dry-run`<br>OpenAPI schema diff check against committed `openapi.yaml` | Uncommitted migration or undocumented breaking API diff |
| **Unit, Integration & Security Tests** | `pytest --cov=apps --cov-fail-under=85`<br>`ng test --watch=false --code-coverage`<br>`flutter test --coverage` | Any failing test or coverage drop below threshold |
| **OWASP Dependency & Secret Scan** | `pip-audit` / `npm audit --audit-level=high` / `gitleaks` / `bandit` | Any high/critical CVE or leaked credential pattern |
| **Accessibility & E2E Smoke** | Playwright + `@axe-core/playwright` automated WCAG 2.1 AA scan | Any critical/serious WCAG contrast, label, or keyboard trap violation |

---

## 8. Handling "Undone" Work at Sprint Boundary (The Zero Partial-Credit Rule)

When the Sprint timebox expires and `STORY-105` (`5 Story Points`) has its Django backend merged (`SUB-1` and `SUB-2` complete) but its Angular UI (`SUB-3`) failed QA verification:

1. **Velocity Credit in Current Sprint = `0 Points`**:
   - Never award `3 out of 5 points` for partially finished stories. Awarding partial credit corrupts historical velocity forecasting and hides integration bottlenecks.
2. **Sprint Review Transparency**:
   - Do not demo half-baked, non-DoD work as "completed" during Sprint Review. Explain transparently why `STORY-105` missed DoD.
3. **Re-Estimation into Next Sprint**:
   - Move `STORY-105` into Sprint $N+1$ (assuming it remains high WSJF priority) and count all `5 points` when it genuinely passes 100% of DoD gates in Sprint $N+1$—or split the remaining vertical slice cleanly if the completed backend portion was already deployed behind a safe feature flag.

---

## 9.Worked Example: Auditing a Candidate Story Against DoR Before Sprint Pull

| Candidate Ticket | Initial State (Fails DoR) | Three Amigos Remediation (Passes DoR) |
| :--- | :--- | :--- |
| **`STORY-302`**: *"Add password reset flow in Django and Flutter"* (`13 Points`) | - **Fails Gate 3**: Only says *"User can reset password via email"* (no negative or rate-limit scenarios).<br>- **Fails Gate 5**: No mention of token TTL, brute-force throttling, or account enumeration protection.<br>- **Fails Gate 6**: Sized at `13 points` (too large for a 3-day flow). | - **Split into `STORY-302A` (3 pts)** (Request reset link with constant-time `200 OK` response + Redis rate limit `3/15m`) and **`STORY-302B` (3 pts)** (Flutter deep-link token verification + password complexity update + session revocation).<br>- **Added 4-Quadrant Gherkin ACs** covering expired token (`400`), replayed token (`400`), rate limit (`429`), and unauthenticated enumeration protection. |

### Quick DoR / DoD Governance Summary
- **Who owns DoR compliance?** The **Product Owner** leads refinement, but the **Developers** hold veto power to reject pulling any story into Sprint Planning that fails DoR.
- **Who owns DoD compliance?** The **Developers and QA/Security** hold non-negotiable authority—not even the Product Owner can waive automated tests or OWASP security checks to declare a story `Done` early.

### Technical Debt & Bug Ticket DoR / DoD Adaptation Matrix

| Ticket Category | Specific DoR Requirement Before Pull | Specific DoD Requirement Before Closure |
| :--- | :--- | :--- |
| **Production Bug / Defect** | Exact reproduction steps, environment/version, stack trace or Sentry link, and expected vs. actual behavior documented. | Failing regression test added first (proving the bug), fix merged, regression test green in CI, and verified in staging. |
| **Database / Performance Tech Debt** | Baseline `EXPLAIN (ANALYZE, BUFFERS)` query plan, p95 latency, and target SLA threshold documented. | Post-optimization query plan and benchmark recorded on PR; zero-downtime migration verified. |
| **Timeboxed Architecture Spike** | Binary question to answer, timebox cap (`4h` or `8h`), and required output artifact defined. | Spike summary ADR / benchmark committed and follow-up implementation stories sized in backlog. |



