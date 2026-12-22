# Kanban Board Architecture, WIP Limits, Swarming Policies & Classes of Service

## Table of Contents
1. [Designing a Full-Stack Kanban Board with Active/Buffer Split Columns](#1-designing-a-full-stack-kanban-board-with-activebuffer-split-columns)
2. [Mathematical Calculation of Per-Column WIP Limits](#2-mathematical-calculation-of-per-column-wip-limits)
3. [Explicit Column Entry & Exit Policies (Pull Agreements)](#3-explicit-column-entry--exit-policies-pull-agreements)
4. [The "Stop Starting, Start Finishing" Swarming Protocol](#4-the-stop-starting-start-finishing-swarming-protocol)
5. [The 4 Classes of Service (Expedite, Fixed Date, Standard, Intangible)](#5-the-4-classes-of-service-expedite-fixed-date-standard-intangible)

---

## 1. Designing a Full-Stack Kanban Board with Active/Buffer Split Columns

A naive `To Do -> In Progress -> Done` board hides where tickets spend 75% of their life: **sitting idle in handoff queues** waiting for code review, staging deployment, or QA verification.

To expose hidden wait time and measure **Flow Efficiency**, split every working stage into two sub-columns sharing a **single combined WIP limit**:
- **`Doing` (Active Touch Time)**: An engineer or automated agent is actively modifying, reviewing, or testing the ticket right now.
- **`Done / Buffer` (Queue Wait Time)**: The stage's work is complete, and the ticket is waiting to be **pulled** by the downstream stage.

```mermaid
flowchart LR
    subgraph Upstream ["Upstream Discovery & PO Checkout"]
        B["Product Backlog\n(Brainstorming & PRD)"] -->|"PO Feature Checkout\n(All Verified Stories)"| SB["Sprint Backlog\n(Checked-Out Waiting Area)"]
        SB -->|"Replenish Trigger\n(When Ready <= 3)"| R["Ready Queue\n[WIP: 8]\n(Spec Sandbox Scaffolded)"]
    end

    subgraph System ["Kanban System Boundary (Cycle Time Clock Active)"]
        direction LR
        subgraph Dev ["1. Development Loop [Combined WIP: 5]"]
            direction TB
            D1["Doing: Coding & TDD\n(Worker Agent executes tasks.md)"] --> DSec["Doing: Agent OWASP & Spec Audit\n(Advisor checks Security & Delta Spec)"]
            DSec -->|"Audit Fails\n(Fix in Worktree)"| D1
            DSec -->|"Audit Green"| D2["Done\n(PR Open / Ready for Human)"]
        end
        subgraph Rev ["2. Human Code Review [Combined WIP: 3]"]
            direction TB
            RV1["Doing\n(Human Architecture Review)"]
            RVR["🔴 Rework Needed\n(Stays in Column! Coding Agent\nSwarms to Push Fix Commit)"]
            RV2["Done\n(Merged to Staging)"]
            RV1 -->|"Changes Requested"| RVR
            RVR -->|"Fix Pushed"| RV1
            RV1 -->|"Approved"| RV2
        end
        subgraph QA ["3. Verification [Combined WIP: 3]"]
            Q1["Doing\n(4-Q Gherkin + E2E)"] --> Q2["Done\n(Release Ready)"]
        end
        Dev --> Rev --> QA
    end

    QA --> Prod["4. Production Done\n(Spec Delta Archived)"]
    Upstream --> System
```

---

## 2. Mathematical Calculation of Per-Column WIP Limits

Setting WIP limits too high (`WIP = 25` for a 5-person team) allows unrestricted multitasking and destroys throughput via context-switching penalties. Setting WIP limits too low (`WIP = 2` for 5 people) causes artificial starvation if stories aren't decomposed cleanly.

### Step-by-Step WIP Limit Calibration for a Full-Stack Team ($N$ Engineers)

| Board Column | Formula | Example ($N = 5$ Engineers) | Rationale |
| :--- | :--- | :---: | :--- |
| **`Sprint Backlog` (PO Checked-Out Pool)** | Iteration / Feature Story Pool | **15–25 cards** (Waiting Pool) | Holds all PO-approved, INVEST-verified user stories for the checked-out feature(s) waiting to be ingested into `Ready`. |
| **`Ready` Queue** | $1.5 \times N \text{ to } 2.0 \times N$ | **8 cards** (Replenish at $\le 3$) | Keeps 3–5 days of spec-scaffolded (`changes/<story-id>/`) work ready to pull without flooding active change folders. |
| **`Development` (`Doing` + `Done`)** | $\lfloor 1.0 \times N \rfloor \text{ to } \lfloor 1.25 \times N \rfloor$ | **5 cards** | Prevents any engineer from juggling $>1\text{–}2$ active branches. Because `Dev: Done` shares this cap, unreviewed PRs block new coding until reviewed. |
| **`Code Review` (`Doing` + `Done`)** | $\lceil 0.5 \times N \rceil$ | **3 cards** | Forces rapid peer review turnaround ($< 4\text{ hours}$). |
| **`Verification / QA` (`Doing` + `Done`)** | $\lceil 0.5 \times N \rceil$ | **3 cards** | Prevents end-of-week QA pileups; triggers developer swarming on E2E verification if QA queue fills. |
| **Total System WIP** | $\sum \text{Active Column Caps}$ | **11 cards max** (Target avg: $6\text{–}8$) | Keeps average WIP at $\approx 1.3\text{ cards/engineer}$, maximizing flow efficiency and pairing. |

### Context-Switching Penalty Table (Gerald Weinberg Empirical Law)

Why strict WIP caps per engineer matter:

| Simultaneous Active Tasks per Engineer | Productive Time on Each Task | Total Time Lost to Context Switching |
| :---: | :---: | :---: |
| **1 Task** | **100%** | **0%** |
| **2 Tasks** | 40% each | **20% lost** |
| **3 Tasks** | 20% each | **40% lost** |
| **5 Tasks** | 5% each | **75% lost** |

---

## 3. Explicit Column Entry & Exit Policies (Pull Agreements)

Post these **Explicit Policies** directly at the top of the board so no card moves right without meeting its stage gate (when running Spec-Driven Kanban Deltas, see [`spec-driven-kanban-deltas.md`](spec-driven-kanban-deltas.md) for the exact `scrumban-docs/specs/changes/<story-id>/` artifacts):

| Stage Transition | Mandatory Exit Policy (To Move Card into Stage's `Done` Buffer) |
| :--- | :--- |
| **`Product Backlog` $\rightarrow$ `Sprint Backlog`** | **PO Feature Checkout Gate**: Lean PRD approved; feature decomposed into a 2D Story Map with complete, INVEST-verified vertical user stories and 4-quadrant Gherkin ACs signed off by the Product Owner. |
| **`Sprint Backlog` $\rightarrow$ `Ready`** | Pulled when `Ready <= 3` (up to `WIP: 8` cap); passes all 7 Definition of Ready (DoR) checks. **Spec Gate (`Propose`)**: `scrumban-docs/specs/changes/<story-id>/` scaffolded with `proposal.md`, `design.md` (contract lock), `tasks.md`, and 4-quadrant delta `specs/`. |
| **`1. Dev Loop: Doing` $\rightarrow$ `Dev: Done`** | **Inner Loop (`Coding <-> Agent OWASP & Spec Audit`)**: Worker agent implements required stack layers (`tasks.md` checked off) and passes local tests (`pytest`, `ng test`, `flutter test`). Advisor/Security agent audits OWASP, `organization_id` tenant isolation, N+1 queries, and zero drift vs. `changes/<story-id>/specs/`. If audit fails, loops back to Coding inside `1. Development`. Only when green does card move to `Dev: Done (PR Open)`. |
| **`2. Human Review: Doing` $\rightarrow$ `Review: Done`** | $\ge 1$ Human Lead approval on architecture and intent. **Rework Rule**: If human requests changes, card stays inside `2. Human Code Review` flagged `🔴 Rework` (consuming 1 of 3 WIP slots) while the Coding Agent immediately swarms to push the fix commit. Once approved, squash-merged to `main` and auto-deployed to `staging`. |
| **`3. Verification: Doing` $\rightarrow$ `4. Production Done`** | All 4-quadrant Gherkin scenarios verified in `staging`; WCAG 2.1 AA keyboard/ARIA check passed; telemetry/audit events verified; **Spec & Memory Gate (`Archive & Learn`)**: `ADDED/MODIFIED/REMOVED` delta requirements merged into `scrumban-docs/specs/capabilities/<domain>/spec.md`, new engineering lessons added to `## Technical Guardrails & Lessons Learned` + `capabilities/<domain>/learn/<issue>.md`, and change folder moved to `scrumban-docs/specs/archive/`. |

---

## 4. The "Stop Starting, Start Finishing" Swarming Protocol

When an engineer completes their active coding task and tries to move their card to `Dev: Done`, or wants to pull a new card from `Ready`, they MUST follow the **5-Step Pull Priority Ladder** in strict order:

1. **Priority 1 — Unblock Any `Expedite` or Blocked Card**:
   - Is there an active `Expedite` ticket or a red-flagged blocked card anywhere on the board? Help resolve it immediately.
2. **Priority 2 — Clear Downstream Verification (`QA / Staging`)**:
   - Is `Verification` at its WIP limit (`3/3`)? Run staging verification or write missing E2E specs for a teammate's card so it can move to `Production Done`.
3. **Priority 3 — Clear `Code Review` & `Dev: Done` PRs**:
   - Are there open PRs waiting in `Dev: Done` or `Code Review`? Review and test them before touching any new work.
4. **Priority 4 — Pair on an Aging `In Progress` Card**:
   - Has any card in `Development: Doing` exceeded $70\%$ of its Cycle Time SLE (e.g., $>3\text{ days}$ old)? Offer to pair on the remaining frontend/backend slice.
5. **Priority 5 — Pull the Top Card from `Ready`**:
   - **Only when Steps 1–4 are clear AND `Development` is below its WIP cap (`< 5`)** may the engineer pull the highest-priority card from `Ready`.

---

## 5. The 4 Classes of Service (Expedite, Fixed Date, Standard, Intangible)

David J. Anderson's **Classes of Service (CoS)** govern how different risk profiles compete for capacity inside a pull system:

```mermaid
quadrantChart
    title Cost of Delay Profile by Class of Service
    x-axis Gradual / Deferred Urgency --> Immediate / Cliff Urgency
    y-axis Indirect / Future Value --> Direct / Immediate Impact
    quadrant-1 1. Expedite (Immediate Crisis Cost)
    quadrant-2 3. Standard (Linear Immediate Cost of Delay)
    quadrant-3 4. Intangible (Future Compounding Risk)
    quadrant-4 2. Fixed Delivery Date (Step-Function Cliff at Date T)
```

### Governance Rules for Each Class of Service

1. **Class 1: Expedite (White-Hot Crisis)**
   - **Cost of Delay Shape**: Immediate, massive ongoing loss every hour (e.g., production checkout down, active CVSS 9.8 vulnerability).
   - **Strict Guardrail**: **Hard limit of `1` Expedite card on the entire board.** If a 2nd crisis emerges, leadership must explicitly demote the 1st or split a dedicated incident war-room. Every Expedite triggers a mandatory Blameless 5-Whys RCA once resolved.
2. **Class 2: Fixed Delivery Date (Calendar Cliff)**
   - **Cost of Delay Shape**: Zero penalty before date $T_{\text{deadline}}$, followed by a vertical cliff penalty on date $T_{\text{deadline}}$ (e.g., GDPR compliance deadline, tax year changeover, partner conference keynote).
   - **Pull Rule**: Calculate **Latest Responsible Start Date**:
     $$T_{\text{Start}} = T_{\text{Deadline}} - \left(\text{95th Percentile Cycle Time} \times 1.5\right)$$
     Keep in `Ready` until $T_{\text{Start}}$, then pull with priority right below `Expedite`.
3. **Class 3: Standard (Core Product Features & Bug Fixes)**
   - **Cost of Delay Shape**: Linear accumulation of value/delay over time.
   - **Pull Rule**: Pulled in strict WSJF order (`Cost of Delay / Job Size`) within the `60–70%` Standard capacity allocation.
4. **Class 4: Intangible (Tech Debt, Refactoring, Architecture Enablers)**
   - **Cost of Delay Shape**: Flat in the near term, but exponentially catastrophic if neglected (turns into a future `Expedite` outage).
   - **Pull Rule**: Reserve a guaranteed **15–20% WIP allocation** (e.g., at least 1 of the 5 `Development` WIP slots is always reserved for `Intangible` tech debt/security hardening).

---

## 6. Blocker Management & Root-Cause Escalation Protocol

Never move a blocked card backward to an upstream column (which corrupts Cumulative Flow Diagram arrival counts and hides rework). Instead, manage blockers **in place**:

| Blocker Age | Required Board & Escalation Action |
| :--- | :--- |
| **$0\text{–}4\text{ Hours}$** | Mark card with **Red Blocked Badge**, log the exact blocking dependency + `@owner` on the card, and switch to reviewing open PRs in `Code Review` (do NOT pull a new card from `Ready` if column WIP is full). |
| **$4\text{–}24\text{ Hours}$** | Highlight first during the Right-to-Left Daily Standup walk; assign a second engineer or Tech Lead to pair/unblock immediately in the 16th-minute huddle. |
| **$> 24\text{ Hours}$** | Escalate to Engineering Manager / Product Owner to remove external organizational blocker, stub the third-party interface behind a feature flag, or formally cancel and return to Refinement. |

---

## 7. Copy-Ready Kanban Board Configuration Specification (YAML / Jira / Linear)

Use this blueprint when provisioning or auditing a team's Kanban board configuration:

```yaml
board_name: "Full-Stack Product Delivery (Django / Angular / Flutter)"
team_size_engineers: 5
total_system_wip_cap: 11

swimlanes:
  - name: "Expedite (Sev-1 / Critical Security)"
    wip_limit: 1
    sle_85th_percentile_hours: 24
    preemption_policy: "Immediate swarm; only lane allowed temporary +1 column WIP override"
  - name: "Standard, Fixed-Date & Intangible Flow"
    wip_limit: 10
    sle_85th_percentile_days: 4.5
    intangible_reserved_slots: 2

columns:
  - id: sprint_backlog
    name: "0. Sprint Backlog (PO Checked-Out Pool)"
    wip_max_limit: null
    entry_policy: "PO Feature Checkout passed: Lean PRD approved and all feature user stories INVEST + 4-Q Gherkin verified"
  - id: ready
    name: "Ready (DoR + Spec Sandbox Scaffolded)"
    wip_min_watermark: 3
    wip_max_limit: 8
    entry_policy: "Pulled from Sprint Backlog when Ready <= 3; passes all 7 DoR gates; scrumban-docs/specs/changes/<story-id>/ scaffolded"
  - id: development
    name: "1. Development Loop"
    sub_columns: ["Doing (Coding & TDD <-> Agent OWASP/Spec Audit)", "Done (PR Open & Ready for Human)"]
    combined_wip_limit: 5
    exit_policy: "All tasks.md items checked; unit/integration tests green; verify-gate --test-cmd green; security + Delta Spec audit passed"
  - id: code_review
    name: "2. Human Code Review"
    sub_columns: ["Doing (Human Lead Review / 🔴 Rework In-Place)", "Done (Merged to Staging)"]
    combined_wip_limit: 3
    exit_policy: ">=1 Human Lead approval; if changes requested, flag 🔴 Rework in place for immediate agent swarm fix; squash-merged to staging"
  - id: verification
    name: "3. Verification & QA"
    sub_columns: ["Doing (4-Q Gherkin & E2E)", "Done (Release Ready)"]
    combined_wip_limit: 3
    exit_policy: "All 4 Gherkin quadrants verified in staging; WCAG 2.1 AA passed; telemetry active"
  - id: done
    name: "4. Production Done"
    combined_wip_limit: null
```

