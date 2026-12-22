# Hybrid Scrumban Playbook: Operating Agile + Scrum + Kanban Together

## Table of Contents
1. [What Is Scrumban and Why Modern Engineering Teams Use It](#1-what-is-scrumban-and-why-modern-engineering-teams-use-it)
2. [How Agile, Scrum, and Kanban Responsibilities Map Together](#2-how-agile-scrum-and-kanban-responsibilities-map-together)
3. [On-Demand Replenishment Watermarks vs. Heavy Sprint Planning](#3-on-demand-replenishment-watermarks-vs-heavy-sprint-planning)
4. [The Scrumban Operating Rhythm (Cadences & Triggers)](#4-the-scrumban-operating-rhythm-cadences--triggers)
5. [Orchestrating Parallel AI Coding Agents & Git Worktrees with Kanban WIP](#5-orchestrating-parallel-ai-coding-agents--git-worktrees-with-kanban-wip)
6. [Step-by-Step Migration Playbook: Transitioning from Scrum to Scrumban](#6-step-by-step-migration-playbook-transitioning-from-scrum-to-scrumban)

---

## 1. What Is Scrumban and Why Modern Engineering Teams Use It

Originally formulated by Corey Ladas and evolved for continuous-delivery software teams, **Scrumban** is not "watered-down Scrum." It is a deliberate **synthesis of Scrum's strategic alignment cadences with Kanban's mathematical pull flow and WIP governance**.

Pure Scrum struggles when:
- Production support, security patches, or fast customer discovery findings arrive mid-sprint and break rigid 2-week batch locks.
- Teams waste 3 hours every two weeks debating whether a ticket is `3 points` or `5 points` instead of slicing every ticket right-sized ($\le 3\text{ days}$) and measuring actual **Cycle Time** and **Throughput**.

Pure Kanban struggles when:
- Teams lose a shared sense of urgency, strategic milestones, and structured product demonstrations because every day feels like an endless conveyor belt of isolated tickets.

**Scrumban solves both** by wrapping a **Kanban Pull Engine** inside a **Scrum Strategic Cadence Envelope**.

```mermaid
flowchart TB
    subgraph ScrumEnvelope ["Scrum Strategic Cadences (Bi-Weekly Heartbeat)"]
        direction LR
        Goal["1. Iteration Goal & PO Checkout\n(Moves Verified Feature Stories\ninto Sprint Backlog Pool)"] --> Demo["2. Bi-Weekly Stakeholder Review\n(Live Staging/Prod Demo + Telemetry)"]
        Demo --> Retro["3. Blameless Flow Retro\n(CFD + Cycle Time SLE + 5 Whys)"]
    end

    subgraph KanbanEngine ["Kanban Continuous Pull Engine (Daily Execution)"]
        direction LR
        SB["Sprint Backlog\n(Waiting Pool of\nPO-Verified Stories)"] -->|"Ready <= 3\nReplenish up to 8"| Watermark["Ready Queue [WIP: 8]\n(Scaffold changes/<id>/)"]
        Watermark --> Pull["Strict Per-Column WIP Caps\n(Dev: 5 | Review: 3 | QA: 3)"]
        Pull --> Walk["Right-to-Left Daily Board Walk\n(Monitor Work Item Age > 70% SLE)"]
        Walk --> Deploy["Continuous Merge & Spec Archive\n(Enforce DoD + Sync capabilities/)"]
    end

    ScrumEnvelope === KanbanEngine
```

---

## 2. How Agile, Scrum, and Kanban Responsibilities Map Together

| Dimension | Borrowed from **Agile Principles** | Borrowed from **Scrum Framework** | Borrowed from **Kanban Method** |
| :--- | :--- | :--- | :--- |
| **Planning & Scope** | Deliver working vertical slices frequently; welcome changing priorities based on user evidence. | Maintain a single **Iteration Goal** (1–2 week outcome horizon) so the team pulls cohesive stories rather than random requests. | Replace rigid 2-week batch lock-in with **On-Demand Replenishment** triggered when the `Ready` queue drops to the minimum watermark. |
| **Sizing & Estimation** | Focus on simplicity—maximize the amount of work not done. | Enforce **Definition of Ready (DoR)** and **Definition of Done (DoD)** quality gates on every item. | Replace story point poker with **Right-Sizing** (split every story so 85% finish in $\le 4\text{ days}$) + **Throughput Monte Carlo forecasting**. |
| **Daily Execution** | Self-organizing cross-functional collaboration across Django, Angular, and Flutter. | 15-minute **Daily Scrum** focused on achieving the current Goal. | **Per-Column WIP Limits**, active/buffer split columns, Classes of Service, and monitoring **Work Item Age**. |
| **Continuous Improvement** | Reflect at regular intervals and tune behavior. | **Blameless Retrospective** with owned improvement experiments. | Use quantitative **CFD**, **Cycle Time Scatterplots**, and **Flow Efficiency** data to drive retrospective experiments. |

---

## 3. `Sprint Backlog` Waiting Pool & On-Demand `Ready` Replenishment Watermarks

In Scrumban, you separate **Product Owner Feature Checkout (`Sprint Backlog`)** from **Active Spec-Scaffolded Execution (`Ready` Queue)**:

- **`Sprint Backlog` (PO Checked-Out Story Pool)**: Once the Product Owner signs off on a feature's Lean PRD and its complete set of INVEST-verified, 4-quadrant Gherkin user stories, all stories for that feature move from the `Product Backlog` into the **`Sprint Backlog`** column. It acts as the staging/waiting reservoir for the Scrumban pipeline.
- **Maximum `Ready` Queue Limit (e.g., `8 cards`)**: Never allow more than 8 cards in `Ready` at once. Moving all 20 stories from `Sprint Backlog` into `Ready` simultaneously would create unstarted `scrumban-docs/specs/changes/` clutter and inventory waste.
- **Minimum Replenishment Trigger / Watermark (e.g., `3 cards`)**: The moment the `Ready` column drops to **3 cards**, it triggers a **20-to-30-minute Replenishment Huddle** to pull the next 4–5 cards from `Sprint Backlog` into `Ready`.
- **Mid-Sprint Proposals Wait in `backlog`**: A card scaffolded with `scrumban_spec.py propose` while a sprint is active lands in the `backlog` column, outside the sprint. It joins the sprint only when a human promotes it at a replenishment huddle (`move <id> ready`, Human Gate 2); otherwise it waits for the next sprint. `sprint-close` blocks on every card outside `backlog`, so finish or defer (`move <id> backlog`) each sprint card first; backlog cards carry over.

### The 25-Minute Replenishment Huddle Protocol (`Sprint Backlog` $\rightarrow$ `Ready`)
1. **Check the Current Iteration Goal (2 mins)**: Which remaining slice in the `Sprint Backlog` is needed next to achieve the active outcome goal?
2. **Select Top 4–5 Candidates from `Sprint Backlog` by WSJF (5 mins)**: Pull highest `Cost of Delay / Job Size` items (plus any required `Fixed Date` or `Intangible` tech debt allocation).
3. **Verify DoR, Right-Size Check & Scaffold Spec Sandbox (15 mins)**:
   - Does each card have 4-quadrant Gherkin ACs and agreed Django/Angular/Flutter contracts?
   - Can a single engineer/agent complete it within the **85th-percentile SLE ($\le 4\text{ days}$)**? If not, split it vertically on the spot using the 9 Humanizing Work patterns.
   - Scaffold `scrumban-docs/specs/changes/<story-id>/` (`proposal.md`, `design.md`, `tasks.md`, and 4-Q delta `specs/`).
4. **Move Approved Cards from `Sprint Backlog` into `Ready` up to Cap (`8 cards`) (3 mins)**.

---

## 4. The Scrumban Operating Rhythm (Cadences & Triggers)

| Cadence / Event | Trigger | Duration | Mandatory Inputs & Outputs |
| :--- | :--- | :---: | :--- |
| **Daily Flow Walk** | Every workday morning | `15 min` | **Input**: Kanban board sorted Right-to-Left + Work Item Age badges.<br>**Output**: Swarming assignments for any PR open $>4\text{h}$ or card aging $>70\%$ SLE. |
| **On-Demand Replenishment** | Event-driven whenever `Ready <= 3 cards` (or weekly) | `25 min` | **Input**: Story Map + WSJF rankings + DoR checklist.<br>**Output**: `Ready` queue refilled to `8` right-sized vertical stories. |
| **Iteration Goal & Demo Review** | Bi-weekly (every 2 weeks) | `45 min` | **Input**: Live staging/production features + PRD telemetry.<br>**Output**: Stakeholder feedback + next 2-week **Outcome Goal**. |
| **Flow & Quality Retrospective** | Bi-weekly (immediately after Review) | `45 min` | **Input**: CFD chart, Cycle Time 85th-percentile trend, escaped defects.<br>**Output**: 1–2 owned system/WIP/CI improvement tickets pulled into `Ready`. |

---

## 5. Execution Modes: Single-Task Stability (Default) vs. Parallel AI Worktrees

### Mode A (Default): Single-Task Stability — Ephemeral `dev` + Branch-per-Story

For teams prioritizing **stability, maintainability, and low human review load**, run **1 active story at a time per project** using a hardened two-level ephemeral branch lifecycle enforced by `scripts/scrumban_spec.py`:

```text
main (production line — never coded on directly)
  └── dev (ephemeral sprint integration branch created by `sprint-start`; also protected!)
        ├── story/STORY-104 ──► Story DoD & Human Gate 3 ──► merge to dev & delete branch
        ├── story/STORY-105 ──► Story DoD & Human Gate 3 ──► merge to dev & delete branch
        └── Sprint Close (`sprint-close`, Level 2 Sprint DoD) ──► merge dev -> main & delete dev
```

- **Protected No-Direct-Coding Branches**: Both `main` (production) and `dev` (sprint integration) are mechanically blocked in `scrumban_spec.py move <id> dev_doing` so even weaker models cannot commit directly to either branch.
- **External Staging / Test Repos**: Because `dev` accumulates verified sprint stories without moving `main`, separate staging or test repositories can pull `dev` to validate multi-story integration safely before `sprint-close` promotes `dev -> main`.
- **Mid-Sprint `Expedite` Hotfix Bypass**: `Expedite` cards branch directly from `main` (`hotfix/<story-id>`), merge into `main`, delete the hotfix branch, and immediately sync `main -> dev` via `ship-branch`.
- **Non-Sprint Fallback**: When no sprint is active, `scrumban_spec.py` falls back cleanly to `main -> story/<id> -> merge to main -> delete branch`.

### Mode B (Opt-In): Orchestrating Parallel AI Coding Agents & Git Worktrees with Kanban WIP

When pairing human engineers with autonomous AI coding subagents (e.g., running parallel tasks across Django backend, Angular frontend, and Flutter mobile in isolated `git worktree` branches), **code generation speed is no longer the bottleneck—code review, integration verification, and merge conflict resolution are the bottlenecks.**

```mermaid
flowchart LR
    Ready["Ready Queue [WIP: 8]\n(Contract Locked + 4-Q Delta Spec)"] --> DevLoop
    subgraph DevLoop ["1. Development Loop [Combined WIP: 5]"]
        direction TB
        AgentPool["Coding & TDD in Worktree\n(Worker Agent executes tasks.md)"] --> SecGate["Agent OWASP & Spec Audit\n(Advisor checks Tenant Isolation,\nTDD & Delta Spec Alignment)"]
        SecGate -->|"Audit Fails\n(Fix in Worktree)"| AgentPool
        SecGate -->|"Audit Green"| DevDone["Dev: Done\n(PR Ready for Human)"]
    end
    DevDone --> HumanRev["2. Human Code Review [WIP: 3]\n(If Changes Requested -> Flag 🔴 Rework\nIn-Place & Swarm Fix Immediately)"]
    HumanRev --> Main["Squash Merge to main,\nVerify Staging & Archive Spec Delta"]
```

### 5 Rules for AI-Augmented Scrumban Flow

1. **Contract-First & Per-Card Spec Sandbox Before Spawning Parallel Worktrees**:
   - Never launch a Django subagent and an Angular/Flutter subagent in parallel on the same feature until **Subtask 0 (OpenAPI / JSON Contract Lock)** is committed in `scrumban-docs/specs/changes/<story-id>/design.md` (see [`spec-driven-kanban-deltas.md`](spec-driven-kanban-deltas.md)). Otherwise, agents hallucinate mismatched field names and create integration rework.
2. **Bound Active Agent Worktrees by Review Capacity**:
   $$\text{Max Concurrent Agent Worktrees} = \min\left(\text{Available Independent Vertical Slices}, \; 2 \times N_{\text{Human Reviewers}}\right)$$
   - If `2. Human Code Review` hits its WIP cap (`3 PRs`), **pause spawning new agent worktrees** until open PRs are reviewed and merged.
3. **Require Disjoint File & Spec Capability Ownership Across Parallel Slices**:
   - Before pulling two cards into `1. Development: Doing` simultaneously, check their **Full-Stack Touchpoints** and delta specs (`scrumban-docs/specs/changes/<story-id>/specs/`). Each worktree modifies only its own `changes/<story-id>/` folder during coding; avoid running two parallel worktrees that mutate the same Django migration history, shared Angular state store, or identical `### Requirement:` block simultaneously.
4. **Enforce the Inner `Coding <-> Agent OWASP/Spec Audit` Loop Before `Dev: Done`**:
   - An AI agent card cannot move from `Dev: Doing` to `Dev: Done (PR Open)` until the Worker Agent has checked off all items in `tasks.md` and passed `pytest`, `ng test` / `flutter test`, **AND** the Advisor/Security Agent has audited the diff for OWASP vulnerabilities, `organization_id` tenant isolation, N+1 queries, and 100% alignment with `changes/<story-id>/specs/`. If the agent audit fails, it loops directly back to coding inside the worktree without consuming human review bandwidth.
5. **In-Place Rework on Human Review & Living Spec + `learn/` Sync on Archive**:
   - If `2. Human Code Review` or `3. Verification` requests changes, **keep the card in that downstream column flagged `🔴 Rework`** (consuming its WIP slot) while the Coding Agent immediately swarms to push the fix commit. When the card passes staging verification, merge its `ADDED/MODIFIED/REMOVED` delta requirements into `scrumban-docs/specs/capabilities/<domain>/spec.md`, record any rework/bug lessons in `## Technical Guardrails & Lessons Learned` + `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md`, and move the change folder to `scrumban-docs/specs/archive/`.

---

## 6. Step-by-Step Migration Playbook: Transitioning from Scrum to Scrumban

If an existing Scrum team wants to adopt Scrumban without disrupting stakeholder reporting, execute this 4-step transition over two sprints:

1. **Step 1 (Week 1 — Visualize Real Queues)**:
   - Replace the basic `To Do / In Progress / Done` board with active/buffer split columns (`Dev Doing/Done`, `Review Doing/Done`, `Verification Doing/Done`) and start recording Cycle Time and Work Item Age automatically.
2. **Step 2 (Week 2 — Enforce Per-Column WIP Limits & Right-to-Left Standups)**:
   - Apply the initial WIP limits ($\text{Dev} = 1.25 N$, $\text{Review} = 0.5 N$) and switch Daily Scrum to walking the board Right-to-Left with the **"Stop Starting, Start Finishing"** rule.
3. **Step 3 (Week 3 — Introduce Watermark Replenishment & Right-Sizing)**:
   - Cap `Ready` at `8` cards with a replenishment trigger at `3`. Replace prolonged story-point debates with a simple binary sizing check: *"Can this vertical slice finish inside our 85th-percentile SLE ($\le 4\text{ days}$)? If yes, pull it; if no, split it."*
4. **Step 4 (Week 4+ — Shift Forecasting to Throughput & Monte Carlo)**:
   - Keep the bi-weekly **Outcome Goal**, **Sprint Review Demo**, and **Blameless Retro**, while using actual weekly **Throughput** and **Monte Carlo simulations** for release date commitments.

---

## 7. Worked Example: Parallel AI Agent Worktree Execution Plan in Scrumban

Consider a team delivering an **Outcome Iteration Goal**: *"Ship end-to-end Tenant Webhook Management (Secret Rotation + Delivery Retry Logs + Flutter Push Alerts)"* using **2 Human Senior Engineers** (`@lead_backend`, `@lead_frontend`) orchestrating **Parallel AI Coding Agents**:

### Step 1: Lock Cross-Stack Contracts First (`SUB-0`)
Before spawning any parallel coding worktrees, `@lead_backend` and `@lead_frontend` lock and commit `docs/contracts/webhooks-v1.openapi.yaml` (`45 minutes`).

### Step 2: Enforce Agent Worktree WIP Cap
$$\text{Max Concurrent Agent Worktrees} = 2 \times N_{\text{Human Reviewers } (2)} = \mathbf{4\text{ Worktrees Max}}$$

| Worktree Slot | Assigned Vertical Story / Slice | Touched Files / Directories (Disjoint Ownership) | Local Pre-PR Gate Executed by Agent | Human Reviewer |
| :---: | :--- | :--- | :--- | :--- |
| **Worktree 1** (`wt-webhook-rotate`) | `STORY-208`: Rotate Webhook Secret + Grace Window (Django + Angular Settings Modal) | `apps/webhooks/services/rotation.py`, `web/src/app/features/webhooks/rotate-modal/` | `pytest apps/webhooks` + `ng test` + 4-Q Gherkin check | `@lead_backend` |
| **Worktree 2** (`wt-webhook-logs`) | `STORY-209`: Paginated Webhook Delivery Attempt Log Viewer (Django Selector + Angular Table) | `apps/webhooks/selectors/delivery_logs.py`, `web/src/app/features/webhooks/delivery-table/` | `pytest` (`assertNumQueries`) + `ng test` + WCAG check | `@lead_frontend` |
| **Worktree 3** (`wt-flutter-alerts`) | `STORY-210`: Flutter Mobile Webhook Failure Banner & Manual Retry Trigger | `mobile/lib/features/webhooks/` (uses `unknownEnumValue` safe DTOs) | `flutter analyze` + `flutter test` | `@lead_frontend` |
| **Worktree 4** (`wt-rate-limit`) | `STORY-315` (*Intangible CoS*): Redis Sliding-Window Rate Limiter on Webhook Replay Endpoint | `apps/core/throttling.py`, `apps/webhooks/api/replay.py` | `pytest` rate-limit boundary matrix | `@lead_backend` |

### Step 3: Pull-Based Review & Continuous Integration
- When Worktree 1, 2, and 3 open their PRs, the `Code Review` column reaches its **hard WIP limit of `3 PRs`**.
- Even if a 5th story (`STORY-211`) is sitting in `Ready`, **no 5th agent worktree is spawned** until `@lead_backend` and `@lead_frontend` review, verify, and squash-merge at least one of the 3 open PRs into `main`.
- Result: Zero merge-conflict pileups, $< 3\text{-hour}$ PR review turnaround, and 100% DoD verification across every merged slice.

### Copy-Ready Scrumban Iteration & Replenishment Status Template

```markdown
## Scrumban Flow & Iteration Status — [Iteration Goal Title]
- **Current 2-Week Outcome Goal**: [Single measurable customer or architectural outcome]
- **Flow Health Snapshot**:
  - Active WIP: `6 / 11 cap` (`Dev: 3/5` | `Review: 2/3` | `Verification: 1/3` | `Expedite: 0/1`)
  - `Ready` Queue Level: `4 cards` (Replenishment trigger at `<= 3 cards`)
  - Rolling 85th-Percentile Cycle Time SLE: `3.8 days` (Target: `<= 4.5 days`)
  - Rolling Weekly Throughput: `9.0 stories/week` | Flow Efficiency: `41%`
- **Next Replenishment Candidates (WSJF Order)**:
  1. `[STORY-211]` Webhook Exponential Backoff Dead-Letter Queue (WSJF: `9.5`, Size: `<= 3d`)
  2. `[STORY-212]` Angular Webhook Payload JSON Diff Inspector (WSJF: `6.0`, Size: `<= 2d`)
```


