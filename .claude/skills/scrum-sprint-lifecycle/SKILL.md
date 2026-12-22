---
name: scrum-sprint-lifecycle
description: >-
  Runs Scrum sprints: capacity-adjusted planning, sprint goals, Definition of Ready and Done
  gates, daily scrums, reviews and retrospectives (`/agile:plan`, `/agile:standup`,
  `/agile:retro`). Use when planning sprint capacity, checking DoR/DoD, breaking stories
  into subtasks, diagnosing burndown drift or running ceremonies. Do not use for PRD
  discovery (use product-discovery-and-prd) or continuous Kanban flow without sprints (use
  kanban-and-scrumban-flow).
---

# Scrum Sprint Lifecycle, Capacity Planning & DoR/DoD Quality Gates

> [!IMPORTANT]
> **Critical Scrum Sprint Behavioral Rules**
> 1. **A Sprint Is Unified by One Outcome-Driven Sprint Goal, Not a Bag of Tickets**: Never start a sprint whose goal is *"Complete stories 101, 102, 104, and 109."* Every sprint must declare a single coherent **Sprint Goal** that explains the customer or architectural outcome achieved even if low-priority tasks flex.
> 2. **Never Pull a Story That Fails Definition of Ready (DoR)**: If a story lacks Gherkin acceptance criteria, multi-tenant/RBAC security rules, or resolved upstream blockers, reject it at Sprint Planning and keep it in Refinement.
> 3. **Never Close a Ticket That Fails Definition of Done (DoD)**: "Code written on my branch" is not `Done`. A story is `Done` only when TDD automated tests (using the project's canonical test runner), security/trust-boundary gates, active stack overlay checks, and documentation/spec updates pass.
> 4. **Always Reserve Capacity Buffers for Bugs, On-Call & Tech Debt**: Never commit 100% of gross person-days to net-new feature stories. Apply an explicit **Focus Factor ($0.65\text{–}0.75$)** and reserve **15–25%** capacity for bug fixes, security patches, and refactoring.
> 5. **Walk the Board Right-to-Left in Daily Scrum**: Do not run robotic status reports (*"Yesterday I worked on X, today I work on X"*). Inspect tickets from closest-to-Done (`Review / QA`) backward to `In Progress`, focusing on unblocking Sprint Goal completion.

---

## Slash Commands & Stage Switching (`/agile:*` & `/scrumban:*`)

> These commands ship as the `scrumban` and `agile` Claude Code plugins in this library's `plugins/` folder. Install once per machine: `/plugin marketplace add <path-to-agent-skills-vn>`, then `/plugin install scrumban@agent-skills-vn` and `/plugin install agile@agent-skills-vn`. In harnesses without plugins, treat each command as a request to run the matching workflow below.

Use **`/agile:plan [sprint-n]`** at **Human Gate 2 (Sprint Checkout)** to validate DoR, commit capacity, and populate the `Sprint Backlog` pool before pulling cards into execution via `/scrumban:propose`:

| Slash Command | Active Skill | Autonomous Chaining vs. Human Gate Behavior |
| :--- | :--- | :--- |
| **`/agile:plan [sprint-n]`** | **`scrum-sprint-lifecycle`** | **Auto-Chains Phase 1–3 (Human Gate 2)**: Runs 7-Gate DoR Pre-Flight Audit $\rightarrow$ Net Capacity Math ($0.70$ Focus Factor + 70/20/10 buffers) $\rightarrow$ Outcome Sprint Goal $\rightarrow$ decomposes stories into $\le 1\text{-day}$ subtasks and checks committed stories into the `Sprint Backlog` pool. |
| **`/agile:standup`** | **`scrum-sprint-lifecycle`** | **Daily Scrum (Phase 4)**: Walks the board **Right-to-Left** (`Verification` $\rightarrow$ `Human Review` $\rightarrow$ `Dev` $\rightarrow$ `Ready`), inspects `scrumban_spec.py status`, flags cards aging $>70\%$ SLE, and assigns swarming actions. |
| **`/agile:retro [sprint-n]`** | **`scrum-sprint-lifecycle`** | **Review & Blameless Retro (Phase 5)**: Audits Full-Stack Definition of Done (DoD), summarizes Sprint Goal attainment & telemetry, and generates 1–2 owned `RETRO-NN` SMART experiment tickets for Sprint $N+1$. |
| **`/agile:backlog [prd-id]`** | `backlog-and-user-stories` | **Upstream Stage**: Auto-chains 2D Story Map + INVEST vertical stories + 4-Q Gherkin ACs & WSJF ranking before Sprint Planning. |
| **`/scrumban:propose <id>`** $\rightarrow$ **`/scrumban:dev <id>`** $\rightarrow$ **`/scrumban:ship <id>`** | `kanban-and-scrumban-flow` | **Downstream Execution**: Pulls stories from `Sprint Backlog` into `Ready` (`changes/<id>/`), auto-chains `1. Dev Loop` to `2. Human Review` (**Human Gate 3**), and ships (`3. Verification` $\rightarrow$ `4. Archive`). |


### Where the Artifacts Live (`scrumban-docs/`)

Every agile and Scrumban artifact lives under `scrumban-docs/`, never in the project's own `docs/` (which stays theirs, along with `docs/adr/`). Create a folder the first time it is needed:

| Artifact | Path | Written by |
| :--- | :--- | :--- |
| Lean PRD (+ pre-mortem) | `scrumban-docs/prd/PRD-YYYY-NNN-<slug>.md` | `/agile:prd` |
| Stakeholder questionnaire | `scrumban-docs/prd/to-questionnaire-<slug>.md` | `/agile:discover`, `/agile:prd` |
| Story map | `scrumban-docs/backlog/PRD-YYYY-NNN-story-map.md` | `/agile:map`, `/agile:backlog` |
| INVEST stories + ranked backlog | `scrumban-docs/backlog/PRD-YYYY-NNN-backlog.md` | `/agile:stories`, `/agile:backlog` |
| Sprint plan (goal, capacity, commitments) | `scrumban-docs/sprints/SPRINT-NN/plan.md` | `/agile:plan` |
| Sprint review + retro (`RETRO-NN` experiments) | `scrumban-docs/sprints/SPRINT-NN/review-retro.md` | `/agile:retro` |
| Kanban cards, capabilities, archive | `scrumban-docs/specs/` | `/scrumban:*` (`scrumban_spec.py`) |

`GLOSSARY.md` stays at the repository root and ADRs stay in `docs/adr/`. Pass the PRD ID (`PRD-YYYY-NNN`) to `scrumban_spec.py propose --prd` so cards link back to their PRD. A project onboarded before this layout may still keep `docs/specs/`, `docs/prd/`, `docs/backlog/` or `docs/sprints/`: keep using what is there, and suggest `onboard_project.py --migrate-legacy-docs` to move them.

---

## When to Use & Scope Boundaries

| Scenario | Primary Owner | Action / Routing |
| :--- | :--- | :--- |
| Calculating sprint capacity, focus factor, velocity range, & Sprint Goal | **`scrum-sprint-lifecycle`** | Load `references/sprint-planning-and-capacity.md` and run Phase 1 & 2 below. |
| Decomposing committed sprint stories into $\le 1\text{-day}$ full-stack subtasks | **`scrum-sprint-lifecycle`** | Use the Full-Stack Subtask Decomposition Matrix in `references/sprint-planning-and-capacity.md`. |
| Enforcing Definition of Ready (DoR) or Definition of Done (DoD) across Django/Angular/Flutter | **`scrum-sprint-lifecycle`** | Load `references/dor-dod-quality-gates.md`. |
| Synthesizing Daily Scrum updates, diagnosing burndown drift, or running Review/Retro | **`scrum-sprint-lifecycle`** | Load `references/standup-review-and-retro.md`. |
| Writing initial PRDs or validating customer problem assumptions | `product-discovery-and-prd` | Defer upstream before backlog refinement. |
| Splitting epics into vertical stories or scoring RICE/WSJF priorities | `backlog-and-user-stories` | Defer when stories are still oversized or lack Gherkin ACs. |
| Managing WIP limits, Little's Law, CFDs, or hybrid Scrumban pull policies | `kanban-and-scrumban-flow` | Defer for flow metrics and continuous pull optimization. |

---

## Core Workflow

### Phase 1: Definition of Ready (DoR) Pre-Flight Audit

Before any story is eligible for Sprint Planning commitment, verify all 7 DoR gates:

| DoR Gate | Pass Criteria | Action if Failed |
| :--- | :--- | :--- |
| **1. Vertical User Value** | Delivers an observable end-to-end slice across the required stack layers. | Split vertically via `backlog-and-user-stories`. |
| **2. 4-Quadrant Gherkin ACs** | Includes Happy Path, Validation (`400`), Security/RBAC (`401/403/404`), and UI States. | Add missing Gherkin scenarios before pull. |
| **3. Sized & Small** | Estimated by the team at $\le 5$ Story Points (or $\le 3$ ideal dev-days). | Split using Humanizing Work patterns. |
| **4. UX & API Contract Ready** | Wireframes/Figma states and API payload schemas are agreed across Django/Angular/Flutter. | Schedule a 30-min Three Amigos contract huddle. |
| **5. Security & Tenant Scope** | Multi-tenant isolation (`organization_id`) and OWASP controls are explicitly noted. | Add security acceptance criteria. |
| **6. Telemetry Named** | Success/failure analytics event names and `AuditLog` codes are specified. | Define event contract. |
| **7. Zero Blocking Unknowns** | No unresolved external dependencies or unspiked architectural Elephants. | Pull a timeboxed 4-hour Spike instead. |

---

### Phase 2: Capacity-Adjusted Sprint Planning & Sprint Goal Formulation

Never commit based on raw headcount alone. Calculate **Net Sprint Capacity** and **Capacity-Adjusted Velocity**:

1. **Net Available Person-Days**:
   $$\text{Net Person-Days} = \sum_{i=1}^{N} \left(\text{Sprint Workdays} - \text{PTO}_i - \text{Holidays}_i - \text{OnCall/Support Days}_i\right) \times \text{Focus Factor } (0.70)$$
2. **Capacity-Adjusted Story Point Target**:
   $$\text{Target Velocity} = \text{Rolling 3-Sprint Median Velocity} \times \frac{\text{Current Sprint Net Person-Days}}{\text{Historical Average Net Person-Days}}$$
3. **Capacity Allocation Guardrails (70 / 20 / 10 Rule)**:
   - **70% Sprint Goal Feature Stories**: Primary user-facing value aligned to the Sprint Goal.
   - **20% Technical Debt, Performance & Security Hardening**: Database indexing, dependency upgrades, OWASP remediation.
   - **10% Unplanned Defect & Support Buffer**: Protects the Sprint Goal from urgent production escalations.

#### Crafting an Outcome-Driven Sprint Goal

| Weak Sprint Goal (Ticket List — Banned) | Strong Sprint Goal (Outcome-Driven — Required) |
| :--- | :--- |
| "Finish `STORY-104`, `STORY-105`, `STORY-208`, and fix 4 Angular bugs." | **"Enable multi-currency Finance Admins to run and download verified weekly reconciliation CSVs (<50k rows) asynchronously with strict tenant isolation."** |

---

### Phase 3: Full-Stack Subtask Decomposition ($\le 1\text{ Day}$ per Subtask)

Once stories are pulled into the Sprint Backlog, decompose each story into concrete technical subtasks taking **2 to 8 hours ($\le 1\text{ ideal day}$)** so daily progress and blockers are immediately visible:

```
[STORY-104: Async Multi-Currency Reconciliation CSV Export (5 pts)]
  ├── [SUB-1: Django DB & Service] Add ExportJob model, migration, & chunked QuerySet selector + pytest unit tests (4h)
  ├── [SUB-2: Django Celery & API] Add POST/GET /reconciliations/exports/ endpoints, S3 presigning, & RBAC/tenant isolation tests (5h)
  ├── [SUB-3: Angular UI & Poller] Build Export button, Signal status poller, toast notification, & Vitest/Playwright specs (5h)
  └── [SUB-4: Telemetry & Docs] Emit reconciliation_export_* events, update OpenAPI schema, & run staging smoke test (2h)
```

---

### Phase 4: Daily Scrum (Walk the Board) & Mid-Sprint Drift Rescue

Conduct the 15-minute Daily Scrum by inspecting the board **Right-to-Left** (`Testing / Review` $\rightarrow$ `In Progress` $\rightarrow$ `Ready`):

| Burndown / Board Symptom | Root Cause Diagnosis | Immediate Rescue Action |
| :--- | :--- | :--- |
| **Flatline Burndown (Days 1–6)** followed by Day 9 cliff | Stories are too large ($>5\text{ pts}$), or 5+ stories are `In Progress` simultaneously with 0 in `Review`. | Enforce **"Stop Starting, Start Finishing"**: freeze new story starts and swarm on open PRs/QA bottlenecks. |
| **Mid-Sprint Scope Creep** (Burndown line moves upward) | Hidden requirements discovered mid-coding or stakeholders bypassing Product Owner. | Keep Sprint Goal fixed; trade out an equal-sized unstarted `Should/Could` story or split non-essential polish into the Product Backlog. |
| **Blocked Ticket Aging $> 24\text{ Hours}$** | Waiting on external API credentials, design clarification, or cross-team PR review. | Escalate blocker immediately after Daily Scrum; pair-review PR within 2 hours or pivot to mock contract. |

---

### Phase 5: Definition of Done (DoD) Audit, Sprint Review & Blameless Retro

#### 1. Mandatory Definition of Done (DoD) Summary
A story cannot move to `Done` or be demonstrated at Sprint Review unless universal DoD checks **and** the project's **Active Stack Overlays** (`references/scrumban-overlay.md` in installed stack skills, listed in `scrumban-docs/specs/project-context.md`) pass:
- **Code & Architecture**: Reviewed by a fresh auditor and approved by Human Gate 3; adheres to `dev/rules/CODE_STANDARDS.md` and active stack overlay rules.
- **Automated TDD Suite**: Unit, integration, and 4-quadrant Gherkin acceptance tests pass with zero regressions.
- **Security & Trust Boundaries**: Authenticated/authorized (when applicable), tenant/owner scoped, input-validated, free of hardcoded secrets or unsafe sinks.
- **UX & Accessibility (if UI surface)**: Loading, empty, and error states implemented; WCAG 2.1 AA keyboard/ARIA verified.
- **Observability & Docs**: Structured logging, telemetry/audit events verified, and contracts/living capability specs updated.

#### 2. Sprint Review & Blameless Retrospective
- **Sprint Review**: Demonstrate working software in staging/production against the **Sprint Goal** and inspect real telemetry/outcome metrics—never present slide decks of unmerged code.
- **Blameless Retrospective**: Select **1 to 2 highest-leverage experiments**, convert them into concrete backlog tickets with a **named owner** and **due date (next sprint)**, and pull the #1 retro action directly into the next Sprint Backlog.

#### Copy-Ready Sprint Plan Artifact Template

```markdown
## Sprint [N] Execution Plan (`YYYY-MM-DD` to `YYYY-MM-DD`)

- **Outcome Sprint Goal**: [Single cohesive customer or architectural outcome]
- **Goal Verification Signal**: [Exact staging/production demo proof + telemetry event]
- **Net Team Capacity**: `XX.X Net Ideal Days` (Focus Factor: `0.70`) | **Target Velocity**: `XX Story Points`
- **Allocation Breakdown**:
  - **70% Goal Features**: `XX pts` (`STORY-104`, `STORY-105`, `STORY-208`)
  - **20% Tech Debt / Security / Retro**: `X pts` (`STORY-312`, `RETRO-24`)
  - **10% Unplanned Defect Buffer**: `X pts` (Reserved)

| Pull Order | ID | Story / Enabler Summary | Points | Owner(s) | Subtasks (<= 1 Day Each) | DoR Verified |
| :-: | :--- | :--- | :-: | :--- | :--- | :-: |
| 1 | `RETRO-24` | Add OpenAPI breaking-change CI gate | 2 | `@eng2` | `SUB-1` (CI workflow, 4h) | `[x]` |
| 2 | `STORY-208` | Tenant Webhook Secret Rotation | 3 | `@eng1`, `@eng3` | `SUB-1` (Django API, 5h), `SUB-2` (Angular modal, 5h) | `[x]` |
| 3 | `STORY-104` | Async Multi-Currency CSV Export | 5 | `@eng2`, `@eng4` | `SUB-0` (Contract, 1h), `SUB-1` (Celery, 6h), `SUB-2` (Angular UI, 5h) | `[x]` |
```

#### Scrum Ceremony Timebox & Participation Matrix (2-Week Sprint Standard)

| Scrum Event | Strict Timebox | Required Participants | Primary Output Artifact |
| :--- | :---: | :--- | :--- |
| **Backlog Refinement** (Mid-Sprint) | `45–60 min` / week | PO, Tech Lead, Developers, QA | Next 1.5–2 sprints of stories pass all 7 DoR gates |
| **Sprint Planning** (Day 1 AM) | `60–120 min` | Entire Scrum Team | Outcome Sprint Goal + Capacity-adjusted Sprint Backlog + $\le 1\text{-day}$ subtasks |
| **Daily Scrum** (Every Workday) | `15 min` (hard cap) | Developers (PO/SM observe) | Right-to-Left board swarm plan + 16th-minute unblock huddles |
| **Sprint Review** (Day 10 PM) | `45–60 min` | Scrum Team + Stakeholders | Live staging/production demo + telemetry review + updated backlog priorities |
| **Sprint Retrospective** (Day 10 PM) | `45–60 min` | Scrum Team (psychological safety) | 1–2 owned `RETRO-NN` improvement tickets pulled into Sprint $N+1$ |

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide below based on your current Scrum ceremony or sprint execution task:

| Resource File | Read When... |
| :--- | :--- |
| [`references/sprint-planning-and-capacity.md`](references/sprint-planning-and-capacity.md) | Read when calculating net sprint capacity, focus factors, rolling velocity ranges, allocating buffers (70/20/10), writing Sprint Goals, or breaking stories into $\le 1\text{-day}$ subtasks. |
| [`references/dor-dod-quality-gates.md`](references/dor-dod-quality-gates.md) | Read when auditing stories against Definition of Ready (DoR) before sprint entry or enforcing Definition of Done (DoD) across Django, Angular, Flutter, TDD, OWASP, and accessibility. |
| [`references/standup-review-and-retro.md`](references/standup-review-and-retro.md) | Read when synthesizing Daily Scrum updates from git/board state, diagnosing burndown/burnup anomalies, scripting a Sprint Review demo, or facilitating a blameless Sprint Retrospective. |

---

## Common Gotchas & Anti-Patterns

1. **Equating Velocity with Productivity (Weaponized Velocity)**: Comparing velocity across different teams or pressuring engineers to inflate story point estimates to hit an arbitrary target.
   - *Fix*: Treat velocity strictly as an internal **capacity calibration range** for a single team; measure team success by **Sprint Goal attainment rate ($\ge 85\%$)** and customer outcome metrics.
2. **Carrying Over "90% Done" Stories Sprint After Sprint**: Giving partial story point credit at the end of a sprint for unmerged or untested work.
   - *Fix*: Binary credit rule—a story is either `100% Done` (passes all DoD gates, `100%` points counted) or `Not Done` (`0%` points counted in current sprint; remaining work re-estimated for the next sprint).
3. **Treating QA/Security as a Separate "Phase" on Day 9 of a 10-Day Sprint**: Engineers throw 8 stories over the wall to QA on the final afternoon before Sprint Review.
   - *Fix*: Enforce TDD during development, include automated `pytest`/Playwright/`flutter test` suites inside every engineering PR, and cap `In Progress` WIP so stories reach `Done` continuously starting by Day 3.
4. **Retrospectives That Produce Wishful Grievances Instead of Owned Tickets**: Writing *"We should communicate better"* on a sticky note and forgetting it until the next retro.
   - *Fix*: Require every retrospective action item to follow the **SMART Experiment Formula** (*"By Sprint N+1 Day 3, `@owner` will add an automated OpenAPI schema diff check to GitHub Actions so Angular/Flutter clients catch breaking changes before merge"*).
5. **Ignoring Unplanned Interruptions in Capacity Math**: Committing 40 story points when two senior engineers are on primary production on-call rotation.
   - *Fix*: Deduct on-call and support rotation days upfront in the Net Person-Days formula before selecting stories.

---

## Verification & Completion Checklist

Before marking a Sprint Planning, Quality Gate, or Sprint Ceremony task complete, verify all of the following:

- [ ] **DoR Verified**: Every story pulled into the sprint satisfies all 7 Definition of Ready gates.
- [ ] **Capacity Math Explicit**: Net Person-Days, Focus Factor ($0.65\text{–}0.75$), and 70/20/10 buffer allocations (Features / Tech Debt / Bug Buffer) are explicitly calculated.
- [ ] **Outcome Sprint Goal Defined**: A single, measurable Sprint Goal is stated at the top of the Sprint Plan.
- [ ] **Subtasks $\le 1\text{ Day}$**: Each committed story is decomposed into concrete subtasks across the project's active stack layers (plus Tests/Docs) sized at $\le 8\text{ hours}$.
- [ ] **DoD Enforced**: Ticket closure requires passing unit/integration/E2E tests, OWASP/tenant isolation checks, and documentation updates.
- [ ] **Retro Actions Owned**: At least 1 concrete improvement action has a named owner, verification metric, and ticket in the upcoming Sprint Backlog.
