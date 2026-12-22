---
name: backlog-and-user-stories
description: >-
  Turns approved PRDs into story maps, vertically sliced INVEST stories, 4-quadrant Gherkin
  acceptance criteria and RICE/WSJF-ranked backlogs. Use when decomposing epics, splitting
  oversized stories, writing testable acceptance criteria or ranking a backlog
  (`/agile:backlog`). Do not use for discovery or PRD authoring (use
  product-discovery-and-prd) or sprint capacity planning (use scrum-sprint-lifecycle).
---

# Backlog Architecture, Story Mapping & INVEST User Stories

> [!IMPORTANT]
> **Critical Backlog & User Story Behavioral Rules**
> 1. **Never Slice Stories Horizontally by Technical Layer**: Never create a standalone "Backend API Story" and a separate "Frontend UI Story" as independent backlog items when neither delivers observable user value alone. Always slice **vertically** through the project's active stack layers so every completed story is end-to-end demonstrable.
> 2. **Enforce INVEST Before Sprint Entry**: Every user story must pass all 6 **INVEST** criteria (Independent, Negotiable, Valuable, Estimable, Small $\le 3$ dev-days, Testable) before leaving Backlog Refinement.
> 3. **Gherkin Acceptance Criteria Must Cover Negative & Security Paths**: A story with only a "Happy Path" `Given/When/Then` scenario is defective. Every story MUST specify validation error handling (`400`), authorization/tenant isolation (`403/404`), and UI loading/empty/error states.
> 4. **Anchor Every Story to a Specific Persona, Not "As a User"**: Replace generic *"As a user"* framing with exact domain personas and permission roles (e.g., *"As a Tenant Billing Admin (`FINANCE_ADMIN`)"* or *"As an offline Field Technician on Flutter"*).
> 5. **Prioritize Quantitatively with Explicit Denominators**: Never rank a backlog by loudest voice (HiPPO). Use **WSJF** (Cost of Delay $\div$ Job Size) for sprint/release sequencing or **RICE** for quarterly roadmap trade-offs.

---

## Slash Commands & Stage Switching (`/agile:*` & `/scrumban:*`)

> These commands ship as the `scrumban` and `agile` Claude Code plugins in this library's `plugins/` folder. Install once per machine: `/plugin marketplace add <path-to-agent-skills-vn>`, then `/plugin install scrumban@agent-skills-vn` and `/plugin install agile@agent-skills-vn`. In harnesses without plugins, treat each command as a request to run the matching workflow below.

Use **`/agile:backlog [prd-id]`** after **Human Gate 1 (PRD Sign-Off)** to automatically chain all backlog architecture phases before handing off to `/agile:plan`:

| Slash Command | Active Skill | Autonomous Chaining vs. Human Gate Behavior |
| :--- | :--- | :--- |
| **`/agile:backlog [prd-id]`** | **`backlog-and-user-stories`** | **Auto-Chains Phase 1–4**: Converts approved PRD into a 2D User Story Map (`Slice 0 Walking Skeleton` + `Slice 1 MVP`) $\rightarrow$ splits stories vertically ($\le 3\text{d}$) via 9 Humanizing Work patterns $\rightarrow$ writes INVEST stories with **4-Quadrant Gherkin ACs** $\rightarrow$ ranks via WSJF/RICE and presents for **`/agile:plan` (Human Gate 2)**. |
| **`/agile:map [prd-id]`** | **`backlog-and-user-stories`** | **Granular Override (Phase 1 Only)**: Builds the Jeff Patton 2D User Story Map (`Backbone Activities` $\rightarrow$ `Slice 0/1/2+`) without writing full Gherkin tickets yet. |
| **`/agile:stories [slice/epic]`** | **`backlog-and-user-stories`** | **Granular Override (Phase 2–4 Only)**: Splits a specific release slice or oversized story into $\le 3\text{-day}$ INVEST stories with 4-Quadrant Gherkin ACs and WSJF scores. |
| **`/agile:discover [topic]`** $\rightarrow$ **`/agile:prd [idea]`** | `product-discovery-and-prd` | **Upstream Stage (Human Gate 1)**: Runs Decision-Tree Frontier Grilling (`❓ Qn / ➡️ Recommended`) + inline `GLOSSARY.md` / `docs/adr/` domain modeling, then synthesizes JTBD Discovery + Lean PRD + Pre-Mortem before story mapping. |
| **`/agile:plan [sprint-n]`** | `scrum-sprint-lifecycle` | **Downstream Stage (Human Gate 2)**: Audits 7 DoR gates, computes 70/20/10 Net Capacity, sets Outcome Sprint Goal, and moves stories into `Sprint Backlog` for `/scrumban:propose`. |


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
| Converting an approved PRD or epic into a 2D User Story Map & Walking Skeleton | **`backlog-and-user-stories`** | Load `references/user-story-mapping-and-splitting.md` to map Backbone $\rightarrow$ Release slices. |
| Splitting a large story (>5 points / >3 days) into thin vertical slices | **`backlog-and-user-stories`** | Apply the 9 Humanizing Work vertical splitting patterns in `references/user-story-mapping-and-splitting.md`. |
| Writing or auditing User Stories, INVEST compliance, & Gherkin `Given/When/Then` ACs | **`backlog-and-user-stories`** | Load `references/invest-stories-and-gherkin-ac.md`. |
| Ranking competing backlog items using RICE, WSJF, Cost of Delay, MoSCoW, or Kano | **`backlog-and-user-stories`** | Load `references/prioritization-frameworks-rice-wsjf.md`. |
| Upstream problem discovery, JTBD framing, or Lean PRD creation | `product-discovery-and-prd` | Defer when the problem or desired outcome is still unvalidated. |
| Sprint capacity math, Sprint Goal definition, DoR/DoD enforcement, or Retrospectives | `scrum-sprint-lifecycle` | Defer when pulling refined stories into an active Scrum Sprint. |

---

## Core Workflow

### Phase 1: 2D User Story Mapping (Jeff Patton Method)

Flat 1D backlogs destroy context. Always organize epics in two dimensions before writing individual tickets:

1. **Horizontal Axis (Narrative Flow — Left to Right)**:
   - **Activities (Backbone)**: High-level user goals in chronological order (e.g., *1. Filter Orders $\rightarrow$ 2. Reconcile Taxes & FX $\rightarrow$ 3. Export & Audit*).
   - **User Steps (Walking Tasks)**: Concrete actions under each activity.
2. **Vertical Axis (Release Slices — Top to Bottom)**:
   - **Slice 0 — Walking Skeleton**: The thinnest end-to-end slice across Django + Angular/Flutter that proves architectural connectivity and delivers the core outcome for a single happy-path case.
   - **Slice 1 — MVP (P0 Launch)**: Minimum viable completeness required to solve the primary persona's JTBD safely.
   - **Slice 2+ — Fast-Follow Enhancements (P1/P2)**: Bulk optimizations, secondary file formats, advanced filters.

```
[Activity 1: Select Batch] ──> [Activity 2: Verify FX & Tax] ──> [Activity 3: Export & Audit]
==============================================================================================
Slice 0 (Walking Skeleton):
  Single-currency date filter     Inline tax total preview          Sync CSV download (<500 rows)
----------------------------------------------------------------------------------------------
Slice 1 (P0 MVP Release):
  Multi-currency + status filter  ECB daily FX rate lookup + diff   Async Celery S3 export + AuditLog
----------------------------------------------------------------------------------------------
Slice 2 (P1 Fast-Follow):
  Saved filter presets            Manual FX override with reason    Scheduled Friday email delivery
```

---

### Phase 2: Vertical Story Splitting (The 9 Humanizing Work Patterns)

Whenever a story exceeds **3 ideal engineering days** (or 5–8 story points), apply the first matching pattern from Richard Lawrence's **Humanizing Work** hierarchy:

| # | Splitting Pattern | Diagnostic Trigger | Concrete Full-Stack Split Example |
| :-: | :--- | :--- | :--- |
| 1 | **Workflow Steps** | Story spans a multi-step sequence | Story A: Generate & download reconciliation CSV.<br>Story B: Send email notification with signed link to external auditor. |
| 2 | **Business Rule Variations** | Multiple tax, pricing, or validation rules | Story A: Reconcile domestic single-currency orders.<br>Story B: Reconcile cross-border multi-currency orders with ECB FX conversion. |
| 3 | **Major / Minor Effort** | 80% of complexity comes from adding the 1st capability; extra options are trivial | Story A: Export reconciliation in standard UTF-8 CSV.<br>Story B: Add XLSX workbook formatting and UTF-16 BOM option. |
| 4 | **Simple / Complex** | Core scenario works simply, but extra parameters add combinatorial complexity | Story A: Filter batch by date range only.<br>Story B: Combine date range + multi-select payment gateway + refund status. |
| 5 | **Variations in Data** | Different input sources, locales, or media types | Story A: Attach JPEG/PNG inspection photos in Flutter.<br>Story B: Attach annotated PDF schematics and voice memos. |
| 6 | **Data Entry / UI Methods** | Complex interactive UI vs. basic functional input | Story A: Enter date range via standard ISO date inputs.<br>Story B: Interactive drag-to-select fiscal quarter calendar widget. |
| 7 | **Defer System Qualities** | Works functionally at low volume, needs optimization for scale | Story A: Synchronous CSV generation for $\le 500$ orders.<br>Story B: Async Celery streaming S3 export for $50,000+$ orders. |
| 8 | **Operations (CRUD / Lifecycle)** | "Manage X" hides Create, Read, Update, Archive | Story A: Create & view tax mapping rules.<br>Story B: Edit & soft-archive existing tax mapping rules with audit trail. |
| 9 | **Break Out a Spike** | High technical uncertainty prevents estimation | Timeboxed 4-hour Spike: Benchmark Django `QuerySet.iterator()` vs. Postgres `COPY TO STDOUT` for 100k rows. |

---

### Phase 3: Writing INVEST Stories & Exhaustive Gherkin Acceptance Criteria

Format every user story with **Role-Feature-Reason** syntax, technical context notes, and **Gherkin (`Given/When/Then`)** scenarios covering all four mandatory verification quadrants:

```markdown
### [STORY-104] Async Multi-Currency Reconciliation CSV Export

**User Story**:
As a **Tenant Finance Admin (`role=FINANCE_ADMIN`)**,
I want to **export a reconciled CSV of settled orders across multiple currencies for a selected date range**,
So that **I can close weekly regional books in under 15 minutes without manual Excel FX lookups**.

**Vertical Slice Scope (Full-Stack Touchpoints)**:
- **Django 5.x**: `POST /api/v1/reconciliations/exports/` (enqueues Celery task) + `GET /api/v1/reconciliations/exports/{id}/` (returns status & 10-min presigned S3 URL; enforces `organization_id` tenant isolation).
- **Angular 17+**: "Export Reconciled CSV" button on Orders Reconciliation view, 2s Signal-based status poller, toast notification with download link.
- **Flutter 3.x**: Out of scope for v1 (API contract additive only).
```

#### Mandatory 4-Quadrant Gherkin Checklist

| Quadrant | Required Scenarios in Every Story |
| :--- | :--- |
| **1. Happy Path & Business Rules** | Valid inputs, expected domain state mutation, emitted analytics/audit event, and exact UI result. |
| **2. Validation & Edge Boundaries** | Empty dataset, invalid date range (`end < start`), payload exceeding max row limit, duplicate idempotency key. |
| **3. Security, RBAC & Tenant Isolation** | Unauthorized role (`403 Forbidden`), unauthenticated request (`401`), cross-tenant ID access attempt (`404 Not Found` to prevent IDOR enumeration). |
| **4. UX States & Non-Functional SLAs** | Loading/progress state, retryable network failure (`503`), keyboard/ARIA accessibility announcement, and response time ceiling. |

---

### Phase 4: Quantitative Backlog Prioritization (RICE & WSJF)

Select the prioritization formula that matches your planning horizon:

#### 1. RICE Score (Quarterly / Multi-Initiative Roadmap Prioritization)
$$\text{RICE Score} = \frac{\text{Reach} \times \text{Impact} \times \text{Confidence}}{\text{Effort (Person-Weeks)}}$$

- **Reach**: Number of distinct users/tenants affected per quarter (concrete count, e.g., `450 tenants`).
- **Impact**: Standardized discrete scale: `3.0` (Massive), `2.0` (High), `1.0` (Medium), `0.5` (Low), `0.25` (Minimal).
- **Confidence**: Evidence-backed percentage: `100%` (Validated telemetry + prototype), `80%` (Discovery interviews + spike), `50%` (Informed hypothesis).

#### 2. WSJF — Weighted Shortest Job First (Sprint & Release Sequencing)
$$\text{WSJF} = \frac{\text{Cost of Delay (CoD)}}{\text{Job Duration (or Story Points)}} = \frac{\text{User/Business Value} + \text{Time Criticality} + \text{Risk Reduction / Opportunity Enablement}}{\text{Job Size}}$$

Score each numerator component and Job Size using modified Fibonacci (`1, 2, 3, 5, 8, 13, 20`) relative to the smallest item in the table (`= 1`). **Always pull the highest WSJF score first.**

---

### Phase 5: Three Amigos Backlog Refinement Protocol

Run a structured **45-minute Backlog Refinement session** mid-sprint so the top 1.5–2 sprints of stories in the backlog are always INVEST-verified before Sprint Planning:

| Participant Role | Primary Refinement Lens | Questions Brought to the Table |
| :--- | :--- | :--- |
| **Product Owner / PM** | **Value & Scope Lens** | *"What is the smallest vertical slice that proves the outcome? Which edge cases belong in a P1 follow-up story?"* |
| **Full-Stack Engineer (Django / Angular / Flutter)** | **Feasibility & Contract Lens** | *"What is the exact JSON request/response contract? Are there N+1 query risks, migrations, or offline mobile impacts?"* |
| **QA / Security Champion** | **Boundary & Abuse-Case Lens** | *"What happens on empty data, duplicate clicks, cross-tenant ID tampering (`organization_id`), or network timeout?"* |

#### Story Sizing & Splitting Guardrail Table

| Fibonacci Estimate | Typical Ideal Duration | Mandatory Refinement Action |
| :---: | :---: | :--- |
| **1 Point** | $\le 0.5\text{ day}$ | Ready for sprint pull if 4-quadrant Gherkin ACs are present. |
| **2–3 Points** | $1\text{–}2\text{ days}$ | **Sweet Spot.** Optimal size for predictable sprint flow and rapid code review. |
| **5 Points** | $2.5\text{–}3\text{ days}$ | Allowed only if subtasks are clearly understood; inspect for easy vertical split. |
| **8 Points** | $4\text{–}6\text{ days}$ | **Too Large for Sprint Pull.** Must be split into 2–3 smaller stories using Phase 2 patterns. |
| **13+ Points** | $\ge 1\text{ sprint}$ | **Epic / Feature Blob.** Run Phase 1 (2D Story Mapping) and Phase 2 (Vertical Splitting) immediately. |

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide below based on your current backlog or story authoring task:

| Resource File | Read When... |
| :--- | :--- |
| [`references/user-story-mapping-and-splitting.md`](references/user-story-mapping-and-splitting.md) | Read when building a 2D User Story Map, defining a Walking Skeleton vs. MVP release slice, or applying the 9 Humanizing Work patterns to split oversized epics/stories vertically. |
| [`references/invest-stories-and-gherkin-ac.md`](references/invest-stories-and-gherkin-ac.md) | Read when writing or auditing user stories against the INVEST matrix, crafting Gherkin `Given/When/Then` scenarios, or specifying full-stack security, validation, and UI state criteria. |
| [`references/prioritization-frameworks-rice-wsjf.md`](references/prioritization-frameworks-rice-wsjf.md) | Read when prioritizing a product or sprint backlog using RICE, WSJF (Cost of Delay), MoSCoW, or Kano categorization with worked mathematical scoring tables. |

---

## Common Gotchas & Anti-Patterns

1. **Horizontal Technical Slicing ("Backend Ticket + Frontend Ticket")**: Creating `PROJ-101: Build Django endpoint for export` and `PROJ-102: Build Angular button for export`. If `PROJ-101` finishes in Sprint 4 and `PROJ-102` slips to Sprint 5, zero user value ships in Sprint 4 and integration bugs stay hidden.
   - *Fix*: Combine into a single narrow vertical slice (e.g., `PROJ-101: Export single-currency CSV end-to-end in Django + Angular`), then add complexity in `PROJ-102`.
2. **Disguising Tasks as User Stories**: Writing *"As a developer, I want to add a Redis cache to the serializer so that the code is faster."*
   - *Fix*: Frame around the user or system consumer and measurable SLA (*"As a Field Dispatcher, I want the active job board to load in <300ms at p95 during Monday peak hours so I can assign urgent dispatches without UI lag"*).
3. **Vague, Untestable Acceptance Criteria**: Writing *"AC: The export page should be fast, secure, and user-friendly."*
   - *Fix*: Convert every adjective into a deterministic Gherkin `Given/When/Then` rule with exact HTTP status codes, role names, byte/row limits, and millisecond thresholds.
4. **Gaming RICE or WSJF Numerators**: Inflating Impact to `3.0` on a pet feature with zero discovery evidence, or leaving Job Size at `1` for a multi-week architectural migration.
   - *Fix*: Enforce the Evidence-Confidence cap in `references/prioritization-frameworks-rice-wsjf.md` (any item without customer interview or telemetry proof is capped at `Confidence <= 50%`).
5. **Embedding How-To Code Implementation Inside Gherkin Steps**: Writing `Given user clicks <button class="btn-primary" (click)="onSubmit()">` inside Gherkin scenarios.
   - *Fix*: Keep Gherkin steps focused on observable domain behavior and API/UI outcomes so tests survive Angular/Flutter refactoring; place technical implementation notes in the separate **Full-Stack Touchpoints** block.

---

## Verification & Completion Checklist

Before marking a Backlog Decomposition or User Story Authoring task complete, verify all of the following:

- [ ] **Vertical Slicing Verified**: Every user story delivers an observable, end-to-end slice of value across the relevant stack layers (no orphan backend-only or UI-mock-only stories unless explicitly marked as a timeboxed Spike).
- [ ] **INVEST Audit Passed**: Every story is Independent, Negotiable, Valuable, Estimable, Small ($\le 3$ dev-days / $\le 5$ story points), and Testable.
- [ ] **4-Quadrant Gherkin ACs Present**: Every story includes explicit `Given/When/Then` scenarios for (1) Happy Path, (2) Validation/Boundary Errors, (3) Auth/RBAC & Tenant Isolation, and (4) UI Loading/Empty/Error States.
- [ ] **Specific Personas Used**: Generic *"As a user"* phrasing is completely eliminated in favor of concrete roles and permissions.
- [ ] **Quantitative Priority Assigned**: Backlog items are ranked in a structured RICE or WSJF table with explicit formulas and assumptions shown.
