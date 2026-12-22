---
name: kanban-and-scrumban-flow
description: >-
  Runs Kanban and Scrumban delivery: WIP limits, classes of service, flow metrics, CFD
  bottlenecks, Monte Carlo forecasts and the spec-driven card lifecycle in scrumban-docs/specs/
  (`/scrumban:*`). Use when designing a board, moving cards through dev, review and
  verification, archiving specs into capabilities/, or forecasting delivery. Do not use for
  PRD authoring (use product-discovery-and-prd) or story slicing (use
  backlog-and-user-stories).
---

# Kanban Flow Architecture, Little's Law Metrics & Hybrid Scrumban

> [!IMPORTANT]
> **Critical Kanban & Scrumban Behavioral Rules**
> 1. **A Board Without WIP Limits Is Not Kanban**: Visualizing columns without strict, mathematical **Work-In-Progress (WIP) limits** is merely a passive todo list. Every active + buffer column pair MUST enforce an explicit WIP cap.
> 2. **"Stop Starting, Start Finishing" (Pull, Never Push)**: When a column reaches its WIP limit, upstream engineers MUST NOT push more work or start a new ticket from `Ready`. They must swarm downstream (code review, QA verification, unblocking) until a slot opens.
> 3. **Split Active Columns into `Doing` and `Done` (Buffer) Sub-Columns**: Never hide queuing wait time inside a single column. Split `Development` into `Dev: Doing` + `Dev: Ready for Review` so starvation and bottlenecks are immediately visible on the Cumulative Flow Diagram (CFD).
> 4. **Respect Little's Law ($\text{Cycle Time} = \text{WIP} \div \text{Throughput}$)**: The fastest way to cut Cycle Time in half without working overtime is to **cut Work In Progress (WIP) in half**.
> 5. **Cap `Expedite` Lane at Max 1 Ticket Across the Entire Board**: If two items are in the `Expedite` lane simultaneously, neither is truly expedited and standard flow collapses.
> 6. **Enforce Zero Spec Drift & Progressive-Disclosure Lessons Learned (`capabilities/` vs. `changes/`)**: Every active card pulled from `Ready` runs inside an isolated spec sandbox (`scrumban-docs/specs/changes/<story-id>/` with `proposal.md`, `design.md`, `tasks.md`, and 4-quadrant `ADDED/MODIFIED/REMOVED` delta `specs/`). Moving a card to `Production Done` requires merging its delta into `scrumban-docs/specs/capabilities/<domain>/spec.md`, recording any new engineering lessons in the `## Technical Guardrails & Lessons Learned` index table (with detailed Issue-Solution notes in `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md`), and archiving the change folder.

---

## Slash Commands & Autonomous vs. Human-Gated Stage Switching (`/scrumban:*`)

> These commands ship as the `scrumban` and `agile` Claude Code plugins in this library's `plugins/` folder. Install once per machine: `/plugin marketplace add <path-to-agent-skills-vn>`, then `/plugin install scrumban@agent-skills-vn` and `/plugin install agile@agent-skills-vn`. In harnesses without plugins, treat each command as a request to run the matching workflow below.

To prevent command fatigue, **`/scrumban:dev`** and **`/scrumban:ship`** execute **autonomous multi-stage loops** via [`scripts/scrumban_spec.py`](scripts/scrumban_spec.py) and pause only at **Human Decision Gates** (`Gate 2: Ready Replenishment` and `Gate 3: 2. Human Code Review`):

### A. Primary User Commands (Auto-Chaining Inner Loops)

| Slash Command | Kanban Stages Chained | Autonomous Agent Behavior & CLI Execution (`scrumban_spec.py`) |
| :--- | :--- | :--- |
| **`/scrumban:propose <id>`** | `Sprint Backlog` $\rightarrow$ `Ready` | **Human Gate 2 (Replenishment)**: Runs `scrumban_spec.py propose <id> --capability <cap> --title "..."` (pass `--create-branch` to scaffold directly on `story/<id>` instead of `dev`/`main`; pass `--update-meta` to refine complexity/surfaces in `ready` without overwriting card files; while a sprint is active the card lands in `backlog`, outside the sprint, until a human promotes it with `move <id> ready`), populates `proposal.md`, `design.md` (`SUB-0` contract lock), `tasks.md`, and 4-Q `specs/<cap>/spec.md`, replaces every `TODO(scaffold)` placeholder, and runs `verify-gate <id> --allow-incomplete-tasks`. Projects can override templates in `scrumban-docs/specs/templates/` and policy in `scrumban-docs/specs/scrumban.json`. |
| **`/scrumban:dev <id>`** | `Ready` $\rightarrow$ `dev_doing` $\leftrightarrow$ `dev_audit` $\rightarrow$ `dev_done` $\rightarrow$ `human_review` | **Autonomous Dev Loop**:<br>1. Runs `scrumban_spec.py branch-start <id>` + `move <id> dev_doing` (enforcing `Dev WIP` cap, branch protection, and requirement disjointness; the card's column is anchored in the `.git` control ledger, so hand-editing `board_column` in `proposal.md` is rejected as `[CONTROL TAMPERING]`).<br>2. Implements all subtasks in `tasks.md` (`- [x]`) with unit/integration tests.<br>3. Moves to `dev_audit`, runs `scrumban_spec.py verify-gate <id>` (uses canonical `checks_cmd` and `protected_paths` anchored to `base_branch:scrumban-docs/specs/scrumban.json`, with `--test-cmd` fallback if unset) + `route <id> --json`, and dispatches fresh read-only auditors who stamp `VERDICT` + `CODE_FINGERPRINT` (gate receipts live in the `.git` ledger, and the scrumban plugin hooks attest each auditor's report, so hand-written `gate.md`/`audit-*.md` files never count; loops back to `dev_doing` up to `max_rounds`).<br>4. Marks `dev_done` (mechanically verifies gate receipt + auditor fingerprints), auto-moves to `human_review` if capacity allows (re-verified; a stale card returns via `dev_audit`), writes `review-brief.md`, and **PAUSES at Human Gate 3** (never run `approve-review` or `/scrumban:ship` yourself). |
| **`/scrumban:rework <id> "<reason>"`** | `2. Human Review` $\rightarrow$ `🔴 Rework` $\rightarrow$ `human_review` | **In-Place Rework Loop**: Runs `scrumban_spec.py move <id> rework --rework-note "<reason>"` (stays in `2. Human Review` slot, increments `audit_round`, clears stale approval), fixes the code, writes `specs/<cap>/learn/<issue>.md`, re-runs `verify-gate <id>` + fresh auditor(s), and moves back to `human_review` (`rework -> human_review`) for human sign-off. |
| **`/scrumban:approve <id>`** | `2. Human Review` (Human Gate 3) | **Human-Typed Approval**: The human typing the command is the chat consent; runs `scrumban_spec.py approve-review <id> --via-agent` and stops. Works only for `low`/`medium` cards without sensitive surfaces; otherwise the human must run `approve-review <id>` in their own terminal (`/dev/tty`). Not model-invocable (`disable-model-invocation`). |
| **`/scrumban:ship <id>`** | `2. Human Review` $\rightarrow$ `verification` $\rightarrow$ `4. Production Done` | **Autonomous Verification & Archive (Post-Review Approval)**:<br>1. Requires Human Gate 3 approval bound to current `CODE_FINGERPRINT` (`require_human_approval=true`, default): upon explicit user approval in chat, the agent may run `scrumban_spec.py approve-review <id> --via-agent` **only** for `low`/`medium` complexity cards without `security`, `billing`, `accounting`, or `data_migration`; high-complexity or sensitive-domain cards block `--via-agent` (even with `--force`) and require the human to run `approve-review <id>` in their own terminal and type the story id (read from `/dev/tty`, which agent shells lack).<br>2. Runs `scrumban_spec.py move <id> verification`, re-runs `verify-gate <id>` (stamps `gate-verification.md`), and verifies 4-Q DoD gates.<br>3. Auto-runs `scrumban_spec.py archive <id>` (merges deltas + `learn/*.md` into `capabilities/`, moves to `archive/`, queues Honcho outbox), commits the archive on the story branch, and **stops before merging**: it prints `scrumban_spec.py ship-branch <id>` (merges the archived story branch into `dev`/`main` and deletes it) for the human to run, or runs it only on the human's explicit request. |

### B. Diagnostic & Granular Override Commands (Run on Demand)

| Slash Command | Target Action | What It Executes |
| :--- | :--- | :--- |
| **`/scrumban:merge <id>`** | *Post-Archive Merge* | Human-typed request to run `scrumban_spec.py ship-branch <id>` (passes through `--squash`, `--keep-branch`, `--delete-remote`, `--merge-mode`): merges the archived story branch into `dev`/`main` and deletes it. Not model-invocable. |
| **`/scrumban:status`** | *Board Inspection* | Runs `scrumban_spec.py status` to report column WIP vs. caps, Work Item Age vs. 85th-percentile SLE, `Ready <= 3` replenishment triggers, and capability requirement collisions. |
| **`/scrumban:audit <id>`** | *Single-Step Override* | Runs only the `dev_audit` base-anchored gate (`scrumban_spec.py verify-gate <id>`) + routed fresh auditors without advancing to `human_review`. |
| **`/scrumban:verify <id>`** | *Single-Step Override* | After human `approve-review <id>`, moves card to `verification` and runs `verify-gate <id>` (`gate-verification.md`) without auto-archiving. |
| **`/scrumban:archive <id>`** | *Single-Step Override* | Runs only `scrumban_spec.py archive <id>` to merge deltas into `capabilities/` and archive `changes/<id>/`. Refuses unless the card is in `verification`, all tasks are done and no placeholders remain (`--force` overrides, only on explicit human request); never overwrites an existing archive folder. Also writes the interim changelog record `scrumban-docs/specs/changelog/interim/<id>.json` (one file per card; input for the sprint-closure `CHANGELOG.md` / release notes). |
| **`/scrumban:move <id> <col>`** | *Manual Stage Switch* | Runs `scrumban_spec.py move <id> <col>` (`backlog \| ready \| dev_doing \| dev_audit \| dev_done \| human_review \| rework \| verification`) with WIP & gate validation. |
| **`/scrumban:forecast`** | *Monte Carlo SLE* | Runs `scrumban_spec.py forecast --from-log --remaining ...` (or `--history ...`) to compute 50th, 85th (Standard SLE), and 95th (Fixed Date) delivery weeks. |
| **`/scrumban:board`** | *Multi-Project Board & Calibration* | Registers the repo in `~/.memsearch/scrumban-projects.json` and launches `scrumban_board.py` (`assets/board.html`) to track all active projects, sprint `dev` status, Agent vs. Human flow time, and Estimate vs. Actual calibration. |
| **`/triage:issue`** | *Isolated Issue Triage* | Firewalled `triage` plugin workflow: fetches a GitHub/GitLab issue as quoted untrusted data via `triage_issue.py`, runs read-only diagnosis + an isolated draft reproduction test on `triage/<id>`, and stops for human promotion decision without touching Scrumban. |

---

## When to Use & Scope Boundaries

| Scenario | Primary Owner | Action / Routing |
| :--- | :--- | :--- |
| Designing a Kanban board, calculating per-column WIP limits, or defining pull policies | **`kanban-and-scrumban-flow`** | Load `references/kanban-board-wip-and-policies.md` and run Phase 1 & 2 below. |
| Computing Cycle Time, Throughput, Flow Efficiency, Little's Law, CFD, or Monte Carlo forecasts | **`kanban-and-scrumban-flow`** | Load `references/flow-metrics-cfd-and-littles-law.md`. |
| Combining Agile + Scrum cadences with Kanban pull flow (Scrumban) or orchestrating parallel AI agents | **`kanban-and-scrumban-flow`** | Load `references/hybrid-scrumban-playbook.md`. |
| Managing repo-local Living Spec Deltas (`capabilities/` vs. `changes/<story-id>/`) across Kanban stages | **`kanban-and-scrumban-flow`** | Load `references/spec-driven-kanban-deltas.md`. |
| Framing customer problems, JTBD, or authoring Lean PRDs | `product-discovery-and-prd` | Defer upstream before items enter the `Ready` replenishment queue. |
| Slicing epics into INVEST stories, Gherkin ACs, or RICE/WSJF rankings | `backlog-and-user-stories` | Defer when items entering the board are oversized or lack testable ACs. |
| Fixed-sprint velocity math, Sprint Goal planning, or DoR/DoD checklists | `scrum-sprint-lifecycle` | Combine with `kanban-and-scrumban-flow` when running hybrid Scrumban. |

---

## Core Workflow

### Phase 1: Kanban Board Architecture & Active/Buffer Column Design

Never use a simplistic 3-column (`To Do / Doing / Done`) board for production software delivery. Design the workflow with **Split Active (`Doing`) and Buffer (`Waiting / Done`) Columns** and explicit **Pull Criteria** (combining universal rules with only the project's **Active Stack Overlays** from `scrumban-docs/specs/project-context.md`):

```
+----------------+-----------+----------------------------------+-----------------------+-----------------------+---------+
| Sprint Backlog |   Ready   |      1. Development Loop         |  2. Human Code Review |   3. Verification/QA  | 4. Done |
| (PO Checked-Out|  (Queue)  | [Coding -> Agent OWASP] | [Done] |  [Doing]  |  [Done]   |  [Doing]  |  [Done]   | (Live)  |
|  Story Pool)   |  WIP: 8   |         WIP Limit: 5             |    WIP Limit: 3       |    WIP Limit: 3       |  No Cap |
+----------------+-----------+----------------------------------+-----------------------+-----------------------+---------+
                             |<--------------------------- System Cycle Time Window --------------------------->|
                 |<------------------------------------- System Lead Time Window ------------------------------>|
```

#### Per-Column WIP Limit Formulas

1. **Total System WIP Cap (Little's Law Baseline)**:
   $$\text{Total Active WIP Cap} = \left(N_{\text{Engineers}} \times 1.2\right) \text{ to } \left(N_{\text{Engineers}} \times 1.5\right)$$
   *(Ideal high-collaboration target: $N_{\text{Engineers}} - 1$ to force pairing/swarming on at least one story).*
2. **Development Column WIP Limit**:
   $$\text{WIP}_{\text{Dev}} = \max\left(2, \lfloor N_{\text{Devs}} \times 1.25 \rfloor\right)$$
   *(Includes both `Dev: Doing` and `Dev: Done (Awaiting Review)` so unreviewed PRs consume Development WIP and force developers to review peers' code before starting new stories).*
3. **Code Review Column WIP Limit**:
   $$\text{WIP}_{\text{Review}} = \max\left(2, \lceil 0.5 \times N_{\text{Devs}} \rceil\right)$$

---

### Phase 2: Explicit Pull Policies, Swarming Rules & Classes of Service

Every column boundary requires an explicit **Exit Policy (Definition of Stage Done)** and every card requires a **Class of Service (CoS)** with a target Service Level Expectation (SLE):

| Class of Service (CoS) | Visual Badge | Board WIP Allocation | Pull Policy & Preemption Rule | Target SLE (85th Percentile) |
| :--- | :---: | :---: | :--- | :--- |
| **1. Expedite** | Red / Fire | **Max 1 card** on entire board | Preempts all other work immediately; allowed temporary +1 WIP breach only for Sev-1 outage or critical OWASP breach. | $\le 24\text{ hours}$ |
| **2. Fixed Delivery Date** | Purple / Calendar | $\le 20\%$ of total WIP | Pulled ahead of Standard items as soon as $\text{Remaining Calendar Days} \le \text{85th Percentile Cycle Time} \times 1.5$. | Must finish before regulatory/event date |
| **3. Standard** | Blue | $60\%\text{–}70\%$ of WIP | Strict FIFO or WSJF pull order; zero preemption once started. | $\le 5\text{ business days}$ (85% confidence) |
| **4. Intangible (Tech Debt / Enabler)** | Green | $15\%\text{–}20\%$ of WIP | Dedicated capacity prevents architectural Elephants from becoming future Expedites. | $\le 6\text{ business days}$ |

---

### Phase 3: Flow Metrics, Little's Law & CFD Bottleneck Diagnostics

Track the **Four Core Kanban Flow Metrics** continuously rather than relying solely on story point guesses:

1. **Cycle Time ($CT$)**: Elapsed time from the moment work actively starts (`Dev: Doing`) until it reaches `Done`.
   - Report as a **Percentile Service Level Expectation (SLE)**: e.g., *"85% of Standard stories finish in $\le 4.5\text{ days}$"* (never report only the mean, which is skewed by outliers).
2. **Throughput ($TH$)**: Count of completed stories/items per unit of time (e.g., `8.5 stories / week`).
3. **Work Item Age**: Elapsed time an **in-progress** card has been active so far. Inspect any card whose $\text{Work Item Age} > 70\%$ of the 85th-percentile SLE during Daily Standup.
4. **Flow Efficiency ($FE$)**:
   $$\text{Flow Efficiency} = \frac{\text{Active Touch Time (Doing)}}{\text{Total Cycle Time (Doing + Waiting in Buffers)}} \times 100\%$$
   *(Typical software teams start at $10\%\text{–}15\%$ Flow Efficiency; healthy Kanban flow targets $\ge 40\%$).

#### Little's Law for Software Delivery
$$\text{Average Cycle Time} = \frac{\text{Average WIP}}{\text{Average Throughput}} \iff \text{WIP} = \text{Throughput} \times \text{Cycle Time}$$

| CFD / Flow Symptom | Visual Signal on Cumulative Flow Diagram | Root Cause & Immediate Fix |
| :--- | :--- | :--- |
| **Widening Band in `Dev: Done / Review`** | Vertical distance (WIP) of review band grows while lower slope flattens | Code review bottleneck. **Fix**: Reviewers prioritize open PRs before morning coding; lower `Dev` WIP limit by 1. |
| **Diverging Top Arrival vs. Bottom Departure Slope** | Arrival slope ($m_{\text{in}}$) is steeper than departure slope ($m_{\text{out}}$) | Work is being pushed faster than throughput capacity. **Fix**: Freeze `Ready` replenishment until total WIP drops to cap. |
| **Stair-Step Flatlines on `Done` Band** | `Done` line stays flat for 7 days then jumps vertically | Batching releases or QA handoffs at sprint end. **Fix**: Enable continuous PR merges and automated CI/CD staging promotion. |

---

### Phase 4: Hybrid Scrumban & Spec-Driven Kanban Deltas (`capabilities/` vs. `changes/`)

**Scrumban** combines the best of Agile, Scrum, Kanban, and **Spec-Driven Development (SDD)** for modern full-stack and AI-assisted teams:
- **From Agile**: Iterative customer feedback, vertical value slicing, and adaptive response to change.
- **From Scrum**: Strategic cadence alignment (**Sprint Goal**, **Sprint Review**, **Blameless Retrospective**, and **DoR/DoD quality gates**).
- **From Kanban**: Continuous pull flow, strict **per-column WIP limits**, **on-demand replenishment triggers**, and **Cycle Time / Throughput Monte Carlo forecasting** instead of rigid multi-hour story point arguments.
- **From Spec-Driven Development (OpenSpec Pattern)**: Every active Kanban card maps `1:1` to an isolated change sandbox (`scrumban-docs/specs/changes/<story-id>/` containing `proposal.md`, `design.md`, `tasks.md`, and 4-quadrant `ADDED/MODIFIED/REMOVED` delta `specs/`). When the card reaches `Production Done`, its delta is merged into the permanent living specification (`scrumban-docs/specs/capabilities/<domain>/spec.md`) and archived (`scrumban-docs/specs/archive/`), eliminating spec drift across parallel branches.

```
[Scrum Cadence Envelope (1-2 Week Rhythm: Sprint Goal + PO Feature Checkout -> Sprint Backlog)]
   └── [Kanban Pull Engine + Living Spec Ledger Inside the Sprint]
         • PO Feature Checkout -> Sprint Backlog : Holds all verified INVEST stories for the active feature/iteration
         • Ready Replenishment (<= 3 cards)      : Pulls from Sprint Backlog up to 8 cards & scaffolds scrumban-docs/specs/changes/<story-id>/
         • 1. Dev Loop (WIP: 5)                  : Coding (Worker Agent) <-> Agent OWASP/Spec Audit (Advisor) -> Dev: Done
         • 2. Human Code Review (WIP: 3)         : Human architecture review (if changes requested, flag 🔴 Rework in place)
         • 3. Verification -> 4. Production Done : Staging 4-Q E2E check, merge ADDED/MODIFIED/REMOVED into capabilities/ & archive
```

---

### Phase 5: Monte Carlo Probabilistic Forecasting & AI Agent WIP Governance

Replace single-point deadline guesses with empirical **Throughput Monte Carlo Simulations** and govern parallel AI coding agents via strict downstream review WIP caps:

1. **Probabilistic Forecasting Rule**:
   - Never promise a 50th-percentile (coin-flip) average date. Run a Monte Carlo simulation over the last 6–10 weeks of actual weekly **Throughput** and commit externally to the **85th Percentile (Standard SLE)** or **95th Percentile (Fixed Delivery Date)** completion date.
2. **Parallel AI Coding Agent Worktree WIP Cap**:
   $$\text{Max Concurrent Agent Worktrees} = \min\left(\text{Independent Vertical Slices in Ready}, \; 2 \times N_{\text{Human Reviewers}}\right)$$
   - Whenever the `Human / Lead Review` column hits its WIP cap (`3 PRs`), **freeze spawning new AI agent coding worktrees** and prioritize reviewing, verifying, and merging existing agent PRs.
   - Each parallel agent worktree modifies only its own isolated `scrumban-docs/specs/changes/<story-id>/` sandbox during coding; living specs in `scrumban-docs/specs/capabilities/` are updated only when archiving at merge/completion.
3. **Loosely Coupled Dual-Memory Orchestration (`MemSearch` Local + Out-of-Band `Honcho` Sync)**:
   - **Local / Offline Plane (`MemSearch`)**: Keep coding loops 100% self-contained offline. `memsearch watch` indexes `scrumban-docs/specs/capabilities/<domain>/` (`spec.md` + `learn/*.md`), `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, and `REPO_MAP.md` while excluding `scrumban-docs/specs/changes/**` and `scrumban-docs/specs/archive/**`.
   - **Out-of-Band Strategic Plane (`Honcho`)**: Never call Honcho inside inner coding/testing loops. Use [`scripts/sync_scrumban_honcho.py`](scripts/sync_scrumban_honcho.py) strictly via **Hooks** (`Stop` / `post-archive`), **Cron**, or **Explicit User Request** to push distilled signals from `changes/` (intent, Class of Service, stage/age, `🔴 Rework` notes) and `archive/` (completed outcomes, Cycle Time, 1-line `learn/` takeaways).

#### Copy-Ready Kanban / Scrumban Board Policy Charter

```markdown
## Team Kanban & Scrumban Flow Charter
- **Iteration Outcome Goal (2-Week Horizon)**: [Single measurable outcome target]
- **PO Feature Checkout (`Product Backlog` -> `Sprint Backlog`)**: Once the Product Owner approves a feature's Lean PRD and 2D Story Map (with complete INVEST + 4-Q Gherkin user stories), all stories for that committed feature/iteration move into the `Sprint Backlog` waiting pool.
- **Replenishment Policy (`Sprint Backlog` -> `Ready`)**: Trigger Replenishment whenever `Ready <= 3 cards` to pull top WSJF stories from `Sprint Backlog` into `Ready` (Max `Ready` cap: `8 cards`).
- **Living Spec Ledger & Progressive-Disclosure Memory Policy**:
  - `Ready Entry (Propose)`: Scaffold `scrumban-docs/specs/changes/<story-id>/` (`proposal.md`, `design.md`, `tasks.md`, and 4-Q delta `specs/`).
  - `Done Exit (Archive & Learn)`: Merge `ADDED/MODIFIED/REMOVED` deltas into `scrumban-docs/specs/capabilities/<domain>/spec.md`, append 1-line guardrails to `## Technical Guardrails & Lessons Learned` (linking to detailed Issue-Solution files in `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md`), and move the change folder to `scrumban-docs/specs/archive/`.
- **Column WIP Caps & SLE Targets (Team Size: 5 Engineers)**:
  - `Sprint Backlog (PO Checked-Out Pool)`: Waiting area for verified feature stories feeding `Ready`
  - `Ready Queue (Spec Sandbox Scaffolded)`: **WIP Limit = 8** (Min Watermark = `3`)
  - `1. Development Loop (Coding <-> Agent OWASP/Spec Audit + Done)`: **WIP Limit = 5**
  - `2. Human Code Review (Doing + Done | 🔴 Rework stays in place)`: **WIP Limit = 3** (PR pickup SLA: `< 4 hours`)
  - `3. Verification / QA (Doing + Done)`: **WIP Limit = 3**
  - `Expedite Lane`: **Max 1 card across entire board** (85th-percentile SLE: `<= 24 hours`)
  - `Standard Class of Service`: **85th-percentile Cycle Time SLE = `<= 4.5 business days`**
- **Aging Escalation Trigger**: Any card with `Work Item Age >= 3.0 days` (`> 65%` of SLE) is inspected first in Daily Standup for immediate pairing/swarming.
```

---

## Reference Library (Progressive Disclosure)

Load the specific reference guide below based on your current Kanban or Scrumban flow task:

| Resource File | Read When... |
| :--- | :--- |
| [`references/kanban-board-wip-and-policies.md`](references/kanban-board-wip-and-policies.md) | Read when designing a full-stack Kanban board with active/buffer split columns, calculating per-column WIP limits, writing explicit pull policies, or configuring the 4 Classes of Service. |
| [`references/flow-metrics-cfd-and-littles-law.md`](references/flow-metrics-cfd-and-littles-law.md) | Read when calculating Cycle Time, Lead Time, Throughput, Flow Efficiency, or Little's Law, diagnosing Cumulative Flow Diagrams (CFDs), or running Monte Carlo delivery date forecasts. |
| [`references/hybrid-scrumban-playbook.md`](references/hybrid-scrumban-playbook.md) | Read when operating Agile + Scrum + Kanban together (Scrumban), setting replenishment watermarks, transitioning from Scrum to Scrumban, or orchestrating parallel AI coding agents via Kanban WIP gates. |
| [`references/spec-driven-kanban-deltas.md`](references/spec-driven-kanban-deltas.md) | Read when scaffolding per-card spec sandboxes (`scrumban-docs/specs/changes/<story-id>/`), writing 4-quadrant `ADDED/MODIFIED/REMOVED` delta specifications, merging completed deltas into living specs (`scrumban-docs/specs/capabilities/`), or configuring loosely coupled `MemSearch` + `Honcho` memory sync. |
| [`references/fresh-auditor-and-routing.md`](references/fresh-auditor-and-routing.md) | Read when routing cards by complexity/surfaces (`scrumban_spec.py route`), dispatching fresh-context read-only auditors (`auditor-code-spec`, `auditor-security`, `auditor-ui-ux`, `auditor-architecture`), or generating the Human Gate 3 `review-brief.md`. |
| [`references/isolated-issue-triage.md`](references/isolated-issue-triage.md) | Read when safely investigating external GitHub/GitLab issues (`/triage:issue`) with quoted-data prompt-injection protection, read-only diagnosis, and draft reproduction tests firewalled from Scrumban. |
| [`scripts/scrumban_spec.py`](scripts/scrumban_spec.py) | Run to manage sprint/story branches (`sprint-start`, `sprint-close` [after the DoD checks and before the merge it turns the sprint's `changelog/interim/*.json` records into a `CHANGELOG.md` section and `changelog/release-notes/<version>.md`, commits them on the sprint branch, and moves the records to `changelog/released/<version>/`; `--release-version` sets the heading, default the sprint id; `--no-changelog` skips], `branch-start`, `ship-branch`), inspect WIP/age/collisions (`status`), scaffold or refine cards (`propose [--create-branch] [--update-meta]`), route fresh tiered auditors (`route`), record Human Gate 3 sign-off (`approve-review`), track Agent/Human flow time (`pause`, `resume`, `calibrate`), manage the global registry (`registry`; opt out via `SCRUMBAN_NO_GLOBAL_REGISTER=1` or override dir via `SCRUMBAN_GLOBAL_DIR`), verify base-anchored deterministic gates (`verify-gate`), merge/archive deltas (`archive`), or run Monte Carlo forecasts (`forecast --from-log`). |
| [`scripts/scrumban_git.py`](scripts/scrumban_git.py), [`scripts/scrumban_fingerprint.py`](scripts/scrumban_fingerprint.py) | Internal modules imported by `scrumban_spec.py` (git helpers and the `CODE_FINGERPRINT` algorithm); never run directly. Keep them beside `scrumban_spec.py`; changing the fingerprint invalidates every in-flight gate receipt and approval. |
| [`scripts/scrumban_board.py`](scripts/scrumban_board.py) | Run to serve the loopback multi-project visual board ([`assets/board.html`](assets/board.html)) aggregating all projects registered in `~/.memsearch/scrumban-projects.json` with Agent vs. Human timing and Estimate vs. Actual calibration. |
| [`scripts/triage_issue.py`](scripts/triage_issue.py) | Run via `/triage:issue` to fetch GitHub/GitLab/local issues as quoted untrusted data, create temporary `triage/<id>` branches, enforce test-only repro scope (`verify-repro-scope`), and clean up discarded branches. |
| [`scripts/sync_scrumban_honcho.py`](scripts/sync_scrumban_honcho.py) | Run out-of-band via Hooks (`--trigger hook-stop` / `hook-archive`), Cron (`--trigger cron`), or User Request (`--trigger manual` / `--dry-run`) to extract high-signal WIP, `🔴 Rework`, and completion takeaways from `changes/` and `archive/` for Honcho with fail-open offline queuing. |

### Where Scrumban State Lives

- **Project (committed)**: everything under `scrumban-docs/specs/`, including `changes/<id>/timeline.jsonl`, which `approve-review` stamps with the approver's `git config user.name` (or `--approver`; never the email).
- **Clone (not shared)**: `.git/scrumban-cards.json` anchors card columns, gate receipts, auditor attestations, and approvals. A second clone or CI has no ledger, so it treats every card as legacy and trusts frontmatter; run gated `move`/`approve-review`/`ship-branch` from the clone that did the work.
- **User (global by design)**: `~/.memsearch/scrumban-projects.json` lists every project keyed by its repo root (name, specs dir, last seen) and is refreshed by `status`, `propose`, `move`, `archive`, and `registry` (debounced to once per 10 minutes); `~/.memsearch/scrumban-metrics.jsonl` gets one calibration record per archived card, tagged with `project` and `repo_root`. Both feed the multi-project board and keep each project's records separate. Set `SCRUMBAN_NO_GLOBAL_REGISTER=1` (CI, sandboxes) to skip both, or `SCRUMBAN_GLOBAL_DIR=<path>` to move them.

### Migrating from a pre-`c06d254` CLI copy

Re-syncing a project that ran an older `scrumban_spec.py` changes these defaults silently. Pin any you want to keep in `scrumban-docs/specs/scrumban.json`:

- **WIP caps** drop from Ready 8 / Dev 5 / Review 3 / QA 3 to **8 / 1 / 2 / 1** (`"wip_caps": {"dev": 5, ...}` restores them).
- **Story branches** must be `story/<id>` (or `hotfix/<id>` for `Expedite`); `move <id> dev_doing` on any other prefix is `[BRANCH BLOCKED]`. Finish or merge old `feat/*` cards before syncing.
- **Gates** are on by default: `require_auditor_verdicts`, `require_human_approval`, and hook-attested auditor reports (`audit_attestation: hook`, needs the updated `scrumban` plugin).
- **Ledger**: card columns and gate receipts live in `.git/scrumban-cards.json`, which is per clone and not shared; on first sync, existing cards are read from frontmatter as legacy.
- **`/scrumban:ship`** archives and commits on the story branch, then stops; the human runs `ship-branch <id>` to merge and delete the branch.

---

## Common Gotchas & Anti-Patterns

1. **Treating WIP Limits as "Soft Suggestions"**: Allowing engineers to pull a 6th ticket into a `WIP: 5` column because *"my current ticket is blocked waiting on code review."*
   - *Fix*: If your ticket is waiting on review, the column is full for a reason—go review a teammate's PR, help write E2E tests, or pair to resolve the blocker so a slot opens legitimately.
2. **Measuring Mean Cycle Time Instead of 85th/95th Percentile SLEs**: Promising stakeholders a `3-day average turnaround` when 40% of tickets take 6–12 days due to right-skewed tail latency.
   - *Fix*: Always communicate **Service Level Expectations (SLEs)** using the **85th percentile** (e.g., *"85% of stories finish within 5 business days"*).
3. **Hiding Subtasks or Bug Rework Off the Board**: Fixing QA rejections via direct Slack messages without moving the ticket or flagging it as blocked/rework.
   - *Fix*: Keep tickets in the downstream column where the defect was discovered, flag with a red **Blocked / Rework** indicator, and swarm immediately until it passes the column exit policy.
4. **Spawning Unlimited Parallel AI Coding Subagents Without Review Capacity**: Launching 8 parallel AI agent branches simultaneously when only 1 human Tech Lead is available to review PRs and resolve merge conflicts.
   - *Fix*: Apply the **AI Agent Worktree WIP Formula** in `references/hybrid-scrumban-playbook.md`—bound active agent worktrees by downstream CI and human/verifier review throughput.
5. **Dropping Retrospectives and Goals When Adopting Kanban ("Kanban Means No Meetings")**: Abandoning cadences entirely and drifting into reactive ticket-taking without strategic direction.
   - *Fix*: Use the **Hybrid Scrumban Cadence**—keep lightweight Sprint/Iteration Goals, bi-weekly Demos, and Blameless Flow Retrospectives driven by CFD and Cycle Time Scatterplot data.
6. **Allowing Code to Merge Without Syncing Living Spec Deltas ("Ephemeral Ticket Decay")**: Merging a PR that alters API or UX behavior while leaving the change sandbox unarchived or out of sync with `scrumban-docs/specs/capabilities/`.
   - *Fix*: Enforce the `Verification -> Done` Archive gate in `references/spec-driven-kanban-deltas.md`—merge `ADDED/MODIFIED/REMOVED` requirements into `capabilities/` and archive `changes/<story-id>/` before closing the card.

---

## Verification & Completion Checklist

Before marking a Kanban Board Design, Flow Diagnostics, or Scrumban Architecture task complete, verify all of the following:

- [ ] **Split Active/Buffer Columns**: Every workflow stage distinguishes active touch states (`Doing`) from queue states (`Done / Waiting`).
- [ ] **Explicit WIP Limits**: Every active column and the `Ready` replenishment queue have calculated numeric WIP caps based on team size and Little's Law.
- [ ] **Pull Criteria & Classes of Service**: Explicit entry/exit policies exist for every column, and the 4 Classes of Service (with `Expedite <= 1`) are defined with 85th-percentile SLEs.
- [ ] **Flow Metrics & CFD Verified**: Cycle Time, Throughput, Work Item Age, and Flow Efficiency formulas are applied accurately, and any CFD bottlenecks have concrete remediation steps.
- [ ] **Scrumban, Living Spec Deltas & Agent Governance**: Replenishment triggers, DoR/DoD quality gates, per-card spec delta sandboxes (`changes/` $\rightarrow$ `capabilities/`), and parallel developer/agent worktree WIP rules are explicitly documented.
