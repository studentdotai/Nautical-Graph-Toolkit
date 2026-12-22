# Sprint Planning, Capacity Math, Focus Factor & Subtask Decomposition

## Table of Contents
1. [Sprint Planning Architecture (Topic 1: Why, Topic 2: What, Topic 3: How)](#1-sprint-planning-architecture-topic-1-why-topic-2-what-topic-3-how)
2. [Capacity-Adjusted Velocity & Focus Factor Formulas](#2-capacity-adjusted-velocity--focus-factor-formulas)
3. [Worked Capacity & Velocity Calculation Table (2-Week Sprint)](#3-worked-capacity--velocity-calculation-table-2-week-sprint)
4. [Strategic Capacity Allocation: The 70 / 20 / 10 Budget](#4-strategic-capacity-allocation-the-70--20--10-budget)
5. [Crafting Outcome-Driven Sprint Goals (With Full-Stack Examples)](#5-crafting-outcome-driven-sprint-goals-with-full-stack-examples)
6. [Decomposing Stories into $\le 1\text{-Day}$ Full-Stack Engineering Subtasks](#6-decomposing-stories-into-le-1-day-full-stack-engineering-subtasks)

---

## 1. Sprint Planning Architecture (Topic 1: Why, Topic 2: What, Topic 3: How)

In the 2020 Scrum Guide, Sprint Planning addresses three integrated topics within a timebox of **2 hours per week of sprint length** (e.g., max 4 hours for a 2-week sprint, often completed in 60–90 minutes when Backlog Refinement and DoR are healthy):

```mermaid
flowchart LR
    T1["Topic 1: WHY is this Sprint valuable?\n• Align on single Sprint Goal\n• Define measurable outcome signal"] --> T2["Topic 2: WHAT can be Done this Sprint?\n• Compute Net Person-Days & Velocity\n• Pull DoR-ready stories by WSJF\n• Apply 70/20/10 capacity budget"]
    T2 --> T3["Topic 3: HOW will the chosen work get done?\n• Decompose stories into <=1-day subtasks\n• Map Django / Angular / Flutter contracts\n• Identify Day 1-3 Walking Skeleton"]
```

---

## 2. Capacity-Adjusted Velocity & Focus Factor Formulas

Never assume a 10-business-day sprint equals 10 days of feature coding per engineer. Ceremonies, PR reviews, context switching, Slack triage, and production support consume **25–35%** of gross time.

### Formula 1: Individual Net Engineering Days
$$\text{Net Days}_i = \left(\text{Gross Sprint Days} - \text{Public Holidays}_i - \text{PTO}_i - \text{OnCall/Support Days}_i\right) \times \text{Availability Ratio}_i \times \text{Focus Factor}$$

- **Gross Sprint Days**: Typically `10` days for a 2-week sprint.
- **Availability Ratio**: `1.0` for full-time dedicated team members; `0.5` for a shared architect or half-time mobile specialist.
- **Focus Factor ($FF$)**:
  - **`0.70` (Standard Baseline)**: Mature full-stack team with automated CI/CD.
  - **`0.60` (High-Interrupt / New Team)**: Newly formed team, heavy legacy maintenance, or high cross-team coordination overhead.
  - **`0.75` (High-Flow Ceiling)**: Stable team with low meeting load and zero external interruptions. **Never plan above `0.75`.**

### Formula 2: Capacity-Adjusted Target Velocity
When team availability fluctuates (holidays, vacations, on-call), scale historical velocity proportionally:

$$\text{Adjusted Velocity Target} = V_{\text{median(last 3 sprints)}} \times \frac{\sum \text{Net Days}_{\text{current}}}{\overline{\text{Net Days}}_{\text{last 3 sprints}}}$$

Define a **Commitment Confidence Band** rather than a single brittle number:
- **Committed Sprint Goal Floor ($85\%$ of Adjusted Velocity)**: High-confidence P0 stories required to achieve the Sprint Goal.
- **Stretch Band ($85\%\text{–}100\%$ of Adjusted Velocity)**: 1–2 small (`1–2 pt`) DoR-ready stories at the top of the backlog ready to pull if the team finishes early.

---

## 3. Worked Capacity & Velocity Calculation Table (2-Week Sprint)

Assume a 5-engineer full-stack team (Django, Angular, Flutter) entering **Sprint 24** (`10` gross workdays). Over the previous 3 sprints, the team averaged **34.0 Net Person-Days** and achieved a median velocity of **38 Story Points** ($\approx 1.12\text{ pts / net day}$).

| Team Member & Primary Stack | Gross Days | Holidays / PTO | On-Call / Support Allocation | Availability Ratio | Focus Factor ($FF$) | **Net Ideal Dev-Days** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eng 1** (Django Lead) | 10 | 1.0 | 0.0 | 1.0 | 0.70 | **6.30** |
| **Eng 2** (Django / Celery) | 10 | 0.0 | 2.0 (Primary On-Call) | 1.0 | 0.70 | **5.60** |
| **Eng 3** (Angular Web) | 10 | 2.0 | 0.0 | 1.0 | 0.70 | **5.60** |
| **Eng 4** (Angular / Full-Stack) | 10 | 0.0 | 0.0 | 1.0 | 0.70 | **7.00** |
| **Eng 5** (Flutter Mobile) | 10 | 0.0 | 0.0 | 1.0 | 0.70 | **7.00** |
| **Sprint 24 Total** | **50** | **3.0** | **2.0** | — | **0.70** | **31.50 Net Days** |

### Sprint 24 Velocity Calibration
$$\text{Adjusted Velocity Target} = 38\text{ pts} \times \frac{31.50\text{ Net Days}}{34.00\text{ Historical Net Days}} = 35.2 \approx \mathbf{35\text{ Story Points}}$$

- **Sprint Goal Commitment Floor ($85\%$)**: **$30\text{ Story Points}$**
- **Full Capacity Target ($100\%$)**: **$35\text{ Story Points}$**

---

## 4. Strategic Capacity Allocation: The 70 / 20 / 10 Budget

Divide the **35 Story Points** across three explicit investment buckets so technical health never starves:

| Allocation Bucket | Target Share | Sprint 24 Budget (`35 pts` total) | Example Committed Items |
| :--- | :---: | :---: | :--- |
| **1. Sprint Goal Feature Stories** | **70%** | **24–25 pts** | `STORY-104` (5 pts), `STORY-105` (5 pts), `STORY-106` (3 pts), `STORY-208` (3 pts), `STORY-401` (5 pts), `STORY-402` (3 pts) |
| **2. Tech Debt, Security & Retro Actions** | **20%** | **7 pts** | `STORY-312`: Add composite Postgres index on `OrderLineItem` (3 pts)<br>`RETRO-23`: Add OpenAPI contract breaking-change CI check (2 pts)<br>`SEC-19`: Upgrade Django 5.x security patch & dependency audit (2 pts) |
| **3. Defect & Support Buffer (Unallocated or Bug Queue)** | **10%** | **3–4 pts** | Reserved for P1/P2 bugs or mid-sprint customer escalations. |

---

## 5. Crafting Outcome-Driven Sprint Goals (With Full-Stack Examples)

Use Roman Pichler's **Sprint Goal Template**:

```markdown
### Sprint [N] Goal
- **Primary Objective**: [Single customer or architectural outcome we want to achieve]
- **Key Verification Signal**: [How we will prove at Sprint Review that the goal was met]
- **Protected Stories (Must Finish)**: [`STORY-ID-1`, `STORY-ID-2`, `STORY-ID-3`]
- **Flex / De-Scope Candidates (If Blocked)**: [`STORY-ID-9` (Stretch / P1 polish)]
```

### Example Sprint Goal Comparison

| Domain | Anti-Pattern Goal | High-Signal Outcome Sprint Goal |
| :--- | :--- | :--- |
| **B2B FinTech** | "Work on invoice export API, fix pagination bug, and update Angular table." | **"Allow Finance Admins to generate and download verified multi-currency reconciliation CSVs (<50k rows) in under 15 seconds without cross-tenant exposure."** |
| **Mobile Field Service** | "Build Drift database tables and camera screen in Flutter." | **"Enable Field Technicians to complete a 5-point HVAC inspection with photo evidence completely offline in airplane mode and auto-sync upon reconnection."** |

---

## 6. Decomposing Stories into $\le 1\text{-Day}$ Full-Stack Engineering Subtasks

During Topic 3 of Sprint Planning, break each committed user story into subtasks of **2 to 8 hours**. This exposes hidden API contract mismatches on Day 1 instead of Day 9 and enables parallel execution (including parallel AI agent worktrees).

### Mandatory Subtask Ordering Pattern (Contract-First Execution)

1. **Subtask 0 — API / Schema Contract Lock ($\le 2\text{h}$, Day 1 Morning)**:
   - Finalize the JSON request/response payload or OpenAPI snippet between Django, Angular, and Flutter engineers so frontend/mobile can build against typed mocks immediately in parallel with backend implementation.
2. **Subtask 1 — Django Domain Model, Selector/Service & Unit Tests ($3\text{–}6\text{h}$)**:
   - Implement migration, business logic service, multi-tenant queryset filter, and `pytest-django` unit tests.
3. **Subtask 2 — Django API Endpoint, Permissions & Security Matrix Tests ($3\text{–}5\text{h}$)**:
   - Wire DRF/Ninja view, RBAC permission classes, rate limits, and 4-quadrant Gherkin API tests (`200`, `400`, `403`, `404`).
4. **Subtask 3 — Angular / Flutter State, UI Component & Widget Tests ($4\text{–}6\text{h}$)**:
   - Build standalone component/screen, Signal/Riverpod store, happy/loading/empty/error states, WCAG accessibility, and component tests.
5. **Subtask 4 — End-to-End Integration, Telemetry Verification & Docs ($2\text{–}3\text{h}$)**:
   - Verify E2E flow against real backend, confirm analytics/`AuditLog` emission, and close DoD checklist.

### Worked Subtask Decomposition Table (`STORY-401`: 5 Story Points)

| Subtask ID | Stack Layer | Concrete Deliverable & Test Target | Estimate | Dependencies |
| :--- | :--- | :--- | :---: | :--- |
| `SUB-401-0` | **Cross-Stack Contract** | Commit OpenAPI schema for `POST /api/v1/inspections/` & `ChecklistItem` JSON payload. | `1.5h` | None (Day 1 AM) |
| `SUB-401-1` | **Django 5.x DB & Service** | Create `Inspection` & `InspectionItem` models, migration, `submit_inspection()` service, and `pytest` unit tests. | `4.5h` | `SUB-401-0` |
| `SUB-401-2` | **Django 5.x API & RBAC** | Add DRF/Ninja view, `IsAssignedTechnician` permission, `organization_id` scoping, and 4-quadrant API security tests. | `4.0h` | `SUB-401-1` |
| `SUB-401-3` | **Flutter 3.x Mobile UI** | Build `InspectionChecklistScreen` with Riverpod controller, 5 pass/fail toggles, loading/error states, and widget tests. | `5.5h` | `SUB-401-0` (parallel with `SUB-401-1`) |
| `SUB-401-4` | **Angular 17+ Web View** | Add read-only inspection status badge on Dispatcher Job Board (`OnPush` + Signals) + Vitest spec. | `3.5h` | `SUB-401-0` (parallel with `SUB-401-1`) |
| `SUB-401-5` | **E2E & DoD Closure** | Verify Flutter $\rightarrow$ Django $\rightarrow$ Angular flow in staging, confirm `inspection_submitted` event, and complete DoD checklist. | `2.0h` | `SUB-401-2`, `SUB-401-3`, `SUB-401-4` |

---

## 7. Mid-Sprint Scope Trade-Off Protocol (Handling Urgent Interruptions)

When an urgent P1 customer escalation or unexpected regulatory change arrives on Day 4 of an active sprint:

```mermaid
flowchart TD
    In["Urgent Mid-Sprint Request Arrives"] --> Q1{"Fits inside 10%\nBug/Support Buffer?"}
    Q1 -- "Yes (<= 3-4 pts)" --> Pull["Absorb into 10% Buffer\n(Sprint Goal & Stories unchanged)"]
    Q1 -- "No (> Buffer)" --> Q2{"Does it invalidate\nthe Sprint Goal?"}
    Q2 -- "No (Sprint Goal still valid)" --> Swap["One-for-One Equal Point Swap:\nRemove unstarted P1/Stretch story\nof equal size from Sprint Backlog"]
    Q2 -- "Yes (Strategic Pivot)" --> Cancel["Product Owner Formally Re-Plans\nSprint with New Goal"]
```

1. **Never Silently Add Points Without Removing Points**: If a `3-point` urgent ticket exceeds the 10% buffer, the Product Owner and Tech Lead must immediately move an unstarted `3-point` story back to the top of the Product Backlog.
2. **Protect In-Flight Work**: Never pull an engineer off a story that is already `80% Done` in `Code Review` unless it is a Sev-1 production outage; let them finish and merge first to avoid context-switching waste.

---

## 8. Copy-Ready Sprint Capacity & Commitment Worksheet

Use this worksheet at the start of every Sprint Planning session:

```markdown
## Sprint [N] Capacity & Commitment Worksheet
- **Sprint Window**: `YYYY-MM-DD` to `YYYY-MM-DD` (`10` Gross Workdays)
- **Rolling 3-Sprint Historical Baseline**:
  - Historical Average Net Days: `34.0 Net Days`
  - Historical Median Velocity: `38 Story Points` (`1.12 pts / Net Day`)

### 1. Individual Availability Ledger
| Engineer | Stack Focus | Gross Days | PTO / Holidays | On-Call / Support | Focus Factor | Net Ideal Days |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| `@eng1` | Django | 10 | 1.0 | 0.0 | 0.70 | `6.30` |
| `@eng2` | Django / Celery | 10 | 0.0 | 2.0 | 0.70 | `5.60` |
| `@eng3` | Angular | 10 | 2.0 | 0.0 | 0.70 | `5.60` |
| `@eng4` | Angular / Full-Stack | 10 | 0.0 | 0.0 | 0.70 | `7.00` |
| `@eng5` | Flutter | 10 | 0.0 | 0.0 | 0.70 | `7.00` |
| **Total** | — | **50** | **3.0** | **2.0** | **0.70** | **`31.50 Net Days`** |

### 2. Capacity-Adjusted Commitment Band
- **Full Capacity Target (100%)**: `35 Story Points`
- **Protected Sprint Goal Floor (85%)**: `30 Story Points`
- **Budget Split**: `25 pts` Goal Features (70%) | `7 pts` Tech Debt/Security/Retro (20%) | `3 pts` Bug Buffer (10%)
```


