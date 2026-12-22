# Spec-Driven Kanban Deltas: Living Spec Ledger (`capabilities/` vs. `changes/`)

## Table of Contents
1. [Why Combine Scrumban Pull Flow with Living Spec Deltas](#1-why-combine-scrumban-pull-flow-with-living-spec-deltas)
2. [Repository Directory Architecture (`capabilities/`, `changes/`, `archive/`)](#2-repository-directory-architecture-capabilities-changes-archive)
3. [Mapping Kanban Column Transitions to the Spec Delta Lifecycle](#3-mapping-kanban-column-transitions-to-the-spec-delta-lifecycle)
4. [Artifact Templates Inside Each Active Card (`changes/<story-id>/`)](#4-artifact-templates-inside-each-active-card-changesstory-id)
5. [The 4-Quadrant Normative Delta Spec Format (`ADDED`, `MODIFIED`, `REMOVED`)](#5-the-4-quadrant-normative-delta-spec-format-added-modified-removed)
6. [Deterministic Delta Merge & Archive Protocol (`Verification` -> `Done`)](#6-deterministic-delta-merge--archive-protocol-verification---done)
7. [Preventing Spec Merge Conflicts Across Parallel AI Agent Worktrees](#7-preventing-spec-merge-conflicts-across-parallel-ai-agent-worktrees)
8. [Loosely Coupled Dual-Memory Orchestration (`MemSearch` Local + Out-of-Band `Honcho` Sync)](#8-loosely-coupled-dual-memory-orchestration-memsearch-local--out-of-band-honcho-sync)

---

## 1. Why Combine Scrumban Pull Flow with Living Spec Deltas

Traditional Agile tickets (Jira/Linear user stories) are **ephemeral**: once a card reaches `Done`, its acceptance criteria are buried in closed sprint history, and nobody knows what the system's cumulative requirements actually are 6 months later. Conversely, lightweight Spec-Driven Development (SDD) tools (such as OpenSpec) maintain repo-local specs but lack upstream product discovery, vertical story slicing, and mathematical Work-In-Progress (WIP) limits.

By binding **1 Active Kanban Card = 1 Isolated Spec Delta Sandbox (`scrumban-docs/specs/changes/<story-id>/`)**, teams achieve both:
- **Kanban & Scrumban Governance**: Controls *how much* work is active simultaneously (WIP caps, Little's Law, Classes of Service, and parallel AI worktree limits).
- **Zero-Drift Living Specifications**: Controls *how intent translates to code and permanent documentation* by separating **Current Production Truth (`scrumban-docs/specs/capabilities/`)** from **In-Flight Proposed Changes (`scrumban-docs/specs/changes/`)**.

```mermaid
flowchart LR
    subgraph Truth ["Living Source of Truth (Progressive Disclosure)"]
        Cap[("scrumban-docs/specs/capabilities/<domain>/\n• spec.md (Requirements + Guardrail Index)\n• learn/<issue>.md (Deep Issue-Solution Notes)")]
    end

    subgraph KanbanWIP ["Scrumban Pipeline (Sprint Backlog -> Active Spec WIP)"]
        direction LR
        SB["Sprint Backlog\n(PO Checked-Out\nStory Waiting Pool)"] -->|"Ready <= 3\n(Pull up to 8)"| R["Ready Queue [WIP: 8]\n(Propose / Scaffold\nchanges/STORY-ID/)"]
        R --> D["1. Dev Loop [WIP: 5]\n(Coding <-> Agent OWASP\n& Delta Spec Audit)"]
        D --> RV["2. Human Review [WIP: 3]\n(Intent & Arch Check\n🔴 Rework In-Place)"]
        RV --> V["3. Verification [WIP: 3]\n(Staging E2E, Archive Merge\n& Lessons Learned Capture)"]
    end

    subgraph Archive ["Immutable Audit Trail"]
        Arc[("scrumban-docs/specs/archive/\nYYYY-MM-DD-STORY-ID/")]
    end

    Cap -.->|"1. Read Spec & Guardrails\n(Load learn/*.md on demand)"| R
    V ==>|"2. Merge ADDED / MODIFIED / REMOVED\n+ Append Lessons to spec.md & learn/"| Cap
    V ==>|"3. Move Completed\nChange Sandbox"| Archive
```

---

## 2. Repository Directory Architecture (`capabilities/`, `changes/`, `archive/`)

Store the living specification ledger directly in version control under `scrumban-docs/specs/` (or `openspec/` if interoperating with existing SDD tooling):

```text
scrumban-docs/specs/
├── project-context.md                # Global stack conventions (Django 5.x, Angular 17+, Flutter 3.x, OWASP)
├── capabilities/                     # SOURCE OF TRUTH: Cumulative behavior & lessons live in production today
│   ├── orders-reconciliation/
│   │   ├── spec.md                   # Permanent requirements, 4-Q scenarios, & ## Technical Guardrails index
│   │   └── learn/                    # PROGRESSIVE DISCLOSURE MEMORY: Detailed Issue-Solution notes
│   │       ├── s3-chunked-csv-oom.md
│   │       └── ecb-fx-weekend-fallback.md
│   └── webhooks-delivery/
│       ├── spec.md
│       └── learn/
├── changes/                          # ACTIVE KANBAN WIP: Bounded strictly by Board WIP Caps
│   └── STORY-104-multi-currency-csv/ # Scaffolds at Ready entry; deleted/archived at Production Done
│       ├── proposal.md               # Why (JTBD + PRD link), What Changes, Capabilities & Touchpoints
│       ├── design.md                 # Cross-stack contract lock (SUB-0 OpenAPI/JSON, DB migration notes)
│       ├── tasks.md                  # Sequential <= 1-day implementation checklist (- [ ] 1.1 ...)
│       └── specs/                    # Delta specifications (ONLY what this card adds, modifies, or removes)
│           └── orders-reconciliation/
│               ├── spec.md           # Uses ## ADDED | MODIFIED | REMOVED Requirements + new Guardrail rows
│               └── learn/            # Optional: New Issue-Solution markdown files discovered during this story
└── archive/                          # HISTORICAL LEDGER: Completed change folders moved here at Done
    └── 2026-11-14-STORY-104-multi-currency-csv/
```

### Core Invariant: Change Folder Count $\le$ Board WIP Limit
The number of folders inside `scrumban-docs/specs/changes/` at any moment MUST never exceed $\text{WIP}_{\text{Ready}} + \text{Total Active System WIP}$. Abandoned or deprioritized cards must be removed from `changes/` so the directory reflects true active WIP.

---

## 3. Mapping Kanban Column Transitions to the Spec Delta Lifecycle

Every movement of a card across the Kanban board triggers an explicit spec-driven action (invoked via `/agile:*` and `/scrumban:*` slash commands, where **`/scrumban:dev`** and **`/scrumban:ship`** autonomously chain internal sub-stages and pause only at Human Gates):

| Kanban Stage Transition | Slash Command & Autonomous vs. Human-Gated Flow | Mandatory Exit Gate |
| :--- | :--- | :--- |
| **`Product Backlog` $\rightarrow$ `Sprint Backlog`** | **0. PO Feature Checkout (`/agile:prd` $\rightarrow$ `/agile:backlog` $\rightarrow$ `/agile:plan`)**:<br>**Human Gate 1 & 2**: Product Owner signs off on the feature's Lean PRD and complete 2D Story Map; all verified user stories move to `Sprint Backlog` waiting area. | All stories for the checked-out feature are INVEST-compliant and include 4-Quadrant Gherkin ACs; waiting to be pulled when `Ready <= 3`. |
| **`Sprint Backlog` $\rightarrow$ `Ready`** | **1. Propose (`/scrumban:propose <story-id>`)**:<br>**Human Gate 2 (Replenishment)**: When `Ready <= 3` (up to `WIP: 8`), pull top stories from `Sprint Backlog` and run `scrumban_spec.py propose <story-id> --capability <cap>` to create `scrumban-docs/specs/changes/<story-id>/` (`proposal.md`, `design.md`, `tasks.md`, and delta `specs/<capability>/spec.md`). | Delta spec contains normative `SHALL/MUST` requirements and all **4 Gherkin Quadrants** (Happy Path, `400` Validation, `401/403/404` Tenant Isolation, UI/SLA states). |
| **`Ready` $\rightarrow$ `1. Dev Loop` $\rightarrow$ `2. Human Review`** | **2. Autonomous Dev & Audit Loop (`/scrumban:dev <story-id>`)**:<br>• Auto-Step A (`dev_doing`): Runs `scrumban_spec.py move <id> dev_doing` (checks `Dev WIP < 5` & requirement disjointness) and implements `tasks.md` sequentially.<br>• Auto-Step B (`dev_audit`): Auto-switches to `dev_audit`, runs `scrumban_spec.py verify-gate <id> --test-cmd "<project test command>"` + a security and spec audit (self-healing back to `dev_doing` if the gate or the tests fail).<br>• Auto-Step C (`dev_done` $\rightarrow$ `human_review`): Marks `dev_done`, and if `Review WIP < 3`, auto-moves to `human_review` and **PAUSES at Human Gate 3**. | Every item in `tasks.md` is checked off (`- [x]`); unit/integration tests pass; Advisor Agent OWASP + Delta Spec audit is green before entering `human_review`. |
| **`2. Human Review` $\leftrightarrow$ `🔴 Rework`** | **3. Human Architecture Review & In-Place Rework (`/scrumban:rework <id> "<note>"`)**:<br>**Human Gate 3**: Human Lead reviews the pre-audited PR alongside `changes/<story-id>/specs/`. If changes are requested, `/scrumban:rework` runs `scrumban_spec.py move <id> rework --rework-note "..."` in-place, fixes the issue, writes `specs/<cap>/learn/<issue>.md`, re-audits, and returns to `human_review`. | Human approval granted; zero divergence between `changes/<story-id>/specs/` and implemented code; squash-merged to `staging`. |
| **`2. Human Review` $\rightarrow$ `3. Verification` $\rightarrow$ `4. Production Done`** | **4. Autonomous Verification & Archive (`/scrumban:ship <story-id>`)**:<br>1. Moves approved card to `verification` (`scrumban_spec.py move <id> verification`) and runs 4-Quadrant staging E2E checks.<br>2. Auto-runs `scrumban_spec.py archive <id>`: merges `## ADDED`, `## MODIFIED`, and `## REMOVED` sections + `learn/*.md` guardrails into `capabilities/<cap>/spec.md`, moves folder to `archive/YYYY-MM-DD-<story-id>/`, and queues Honcho outbox. | `capabilities/<cap>/spec.md` and `capabilities/<cap>/learn/` reflect new production reality and lessons learned; `changes/<story-id>/` is cleared from active WIP. |

---

## 4. Artifact Templates Inside Each Active Card (`changes/<story-id>/`)

Keep per-card artifacts concise, deterministic, and linked to upstream discovery (`product-discovery-and-prd`) so you never duplicate a 10-page PRD inside a single user story change folder.

### 4.1 `proposal.md` Template (With Repo-Local Board State Frontmatter)

Include a lightweight YAML frontmatter block at the top of `proposal.md` so agents and `scripts/scrumban_spec.py` can inspect Kanban column state, Class of Service, Work Item Age, and `🔴 Rework` notes deterministically offline:

```markdown
---
story_id: STORY-104
parent_prd: PRD-2026-014
board_column: ready              # ready | dev_doing | dev_audit | dev_done | human_review | rework | verification
class_of_service: standard       # expedite | fixed_date | standard | intangible
capabilities: [orders-reconciliation]
started_at: 2026-11-14
rework_note: ""
---

# Proposal: [STORY-104] Async Multi-Currency Reconciliation CSV Export

- **Parent Initiative / PRD**: `PRD-2026-014` | **Class of Service**: `Standard` (85th SLE: `<= 4.5 days`)
- **Persona & JTBD**: As a **Tenant Finance Admin (`role=FINANCE_ADMIN`)**, when closing weekly regional books, I want to export a reconciled CSV across currencies so I can finish reconciliation in `< 15 minutes`.

## Why
Synchronous CSV exports time out at `> 5,000` rows and lack ECB daily FX rate conversion, forcing finance admins into 4.5 hours of manual spreadsheet work every Friday.

## What Changes
- **ADDED**: Asynchronous Celery export pipeline (`POST` & `GET /api/v1/reconciliations/exports/`) with 10-minute S3 presigned download URLs.
- **ADDED**: Angular 17+ Signal-based export status poller and toast download trigger.
- **MODIFIED**: `ReconciliationAuditLog` schema to record `currency_count` and `fx_source_date`.

## Capabilities & Disjoint File Ownership
- **Capability Affected**: `orders-reconciliation` (`scrumban-docs/specs/capabilities/orders-reconciliation/spec.md`)
- **Django 5.x Touchpoints**: `apps/reconciliations/api/`, `apps/reconciliations/tasks.py`
- **Angular 17+ Touchpoints**: `web/src/app/features/reconciliations/export-bar/`
- **Flutter 3.x Touchpoints**: `Out of Scope for v1` (API additive only)
```

### 4.2 `design.md` Template (`SUB-0` Cross-Stack Contract Lock)

```markdown
# Technical Design & Contract Lock: [STORY-104]

## 1. API Contract (`SUB-0` Locked Before Parallel Worktrees)
- **`POST /api/v1/reconciliations/exports/`**
  - Request JSON: `{"start_date": "2026-11-01", "end_date": "2026-11-07", "currencies": ["EUR", "GBP"]}`
  - Response `202 Accepted`: `{"job_id": "exp_01J9...", "status": "PROCESSING", "poll_after_ms": 2000}`
- **`GET /api/v1/reconciliations/exports/{job_id}/`**
  - Scoped strictly by `request.user.organization_id` (returns `404 Not Found` on cross-tenant ID).
  - Response `200 OK`: `{"job_id": "exp_01J9...", "status": "COMPLETED", "download_url": "https://s3...", "expires_in_seconds": 600}`

## 2. Database & Security Notes
- Index required: `CREATE INDEX CONCURRENTLY idx_orders_org_settled_at ON orders (organization_id, settled_at);`
- Rate limit: Max `5` concurrent export jobs per `organization_id` (`429 Too Many Requests`).
```

### 4.3 `tasks.md` Template ($\le 1\text{-Day}$ Sequential Execution Checklist)

```markdown
# Implementation Tasks: [STORY-104]

## 1. Contract & Backend (`apps/reconciliations/`)
- [ ] 1.1 (`SUB-0`, 1h) Commit OpenAPI schema update for `/api/v1/reconciliations/exports/`
- [ ] 1.2 (`SUB-1`, 4h) Implement `ExportJob` model, `QuerySet.iterator(chunk_size=2000)` CSV streamer, and `pytest` unit tests
- [ ] 1.3 (`SUB-2`, 4h) Wire Celery task, S3 presigned URL generation, RBAC (`FINANCE_ADMIN`), and `organization_id` isolation tests

## 2. Web Client (`web/src/app/features/reconciliations/`)
- [ ] 2.1 (`SUB-3`, 4h) Build `ReconciliationExportBarComponent` (`OnPush`, Angular Signals) with `2000ms` status polling and `aria-live="polite"` banner
- [ ] 2.2 (`SUB-4`, 2h) Add Vitest/Playwright specs verifying all 4 Gherkin quadrants (`202`, `400`, `403/404`, `503` retry)
```

---

## 5. The 4-Quadrant Normative Delta Spec Format (`ADDED`, `MODIFIED`, `REMOVED`)

Inside `scrumban-docs/specs/changes/<story-id>/specs/<capability>/spec.md`, combine **OpenSpec's strict heading hierarchy** (`## ADDED|MODIFIED|REMOVED Requirements` $\rightarrow$ `### Requirement:` $\rightarrow$ `#### Scenario:`) with our **Mandatory 4-Quadrant Gherkin Verification Matrix**:

```markdown
# Delta Specification: orders-reconciliation (STORY-104)

## ADDED Requirements

### Requirement: Asynchronous Multi-Currency Export & Tenant Isolation
The system SHALL generate multi-currency order reconciliation CSV exports asynchronously via background workers and S3 presigned URLs, enforcing strict `organization_id` tenant isolation and `FINANCE_ADMIN` role authorization.

#### Scenario: [Q1 Happy Path] Finance Admin exports multi-currency batch within SLA
- **GIVEN** an authenticated user with `role=FINANCE_ADMIN` in `org_A` and `1,200` settled orders in `EUR` and `GBP`
- **WHEN** the user submits `POST /api/v1/reconciliations/exports/` for `2026-11-01` through `2026-11-07`
- **THEN** the system responds with `202 Accepted` and `status="PROCESSING"`
- **AND** completes CSV generation with a 10-minute presigned S3 URL in `< 15 seconds`

#### Scenario: [Q2 Validation & Boundary] Date range exceeds 90-day ceiling
- **GIVEN** an authenticated user with `role=FINANCE_ADMIN`
- **WHEN** the user submits an export request where `end_date - start_date > 90 days`
- **THEN** the system rejects the request with `400 Bad Request` and error code `DATE_RANGE_MAX_90_DAYS_EXCEEDED`

#### Scenario: [Q3 Security & Tenant Isolation] Cross-tenant export job lookup blocked (IDOR prevention)
- **GIVEN** export job `exp_999` belongs to `org_B`
- **WHEN** an authenticated `FINANCE_ADMIN` in `org_A` requests `GET /api/v1/reconciliations/exports/exp_999/`
- **THEN** the system returns `404 Not Found` without leaking job metadata and records a security audit event

#### Scenario: [Q4 UX States & Resilience] Accessible progress banner and retryable worker timeout
- **GIVEN** the Angular web client has initiated export job `exp_01J9`
- **WHEN** the status endpoint returns `status="PROCESSING"` or a transient `503 Service Unavailable`
- **THEN** the UI announces progress via an `aria-live="polite"` region and exposes an idempotent retry action on failure

## MODIFIED Requirements

### Requirement: Reconciliation Audit Trail Logging
The system SHALL record an immutable `ReconciliationAuditLog` entry for every initiated and completed export, including `tenant_id`, `actor_id`, `row_count`, `currency_codes`, and `fx_rate_source_date`.

#### Scenario: [Q1 Happy Path] Audit log records multi-currency FX metadata
- **GIVEN** export job `exp_01J9` finishes generating a CSV for `EUR` and `GBP`
- **WHEN** the background task commits completion state
- **THEN** `ReconciliationAuditLog` persists `currency_codes=["EUR", "GBP"]` and the exact ECB `fx_rate_source_date`

## REMOVED Requirements
*(None in this change)*
```

### Formatting Rules for Machine & Agent Readability
1. **Normative Keywords**: Every `### Requirement: <Name>` paragraph MUST state behavior using **`SHALL`**, **`MUST`**, **`SHOULD`**, or **`SHALL NOT`**.
2. **Exact Header Hierarchy**: Always use `### Requirement: <Title>` followed by `#### Scenario: [Q1..Q4] <Title>` and bulleted `- **GIVEN**`, `- **WHEN**`, `- **THEN**`, `- **AND**`.
3. **Full Replacement on `MODIFIED`**: When placing a requirement under `## MODIFIED Requirements`, write the **complete updated requirement text and scenarios** (not a partial line diff) so that during the Archive step it cleanly replaces the old `### Requirement:` block in `capabilities/<cap>/spec.md`.

---

## 6. Deterministic Delta Merge, Archive & Progressive-Disclosure Lessons Learned (`Verification` -> `Done`)

### 6.1 Two-Tier Capability Memory (`spec.md` Guardrail Index + `learn/` Reference Files)

Just as Agent Skills keep `SKILL.md` concise and store deep guides in `references/`, each capability under `scrumban-docs/specs/capabilities/<capability>/` uses **Progressive Disclosure** to record Lessons Learned (from `🔴 Rework` loops, staging bugs, or tricky stack edge cases) without bloating the main `spec.md`:

1. **Tier 1 — Immediate Guardrail Summary inside `capabilities/<capability>/spec.md`**:
   - At the bottom of `capabilities/<capability>/spec.md`, maintain a **`## Technical Guardrails & Lessons Learned`** table.
   - Every agent reading `spec.md` during `Propose` or `Apply` immediately sees all active domain pitfalls in a 1-line summary and knows *when* to load the detailed file in `learn/`.
2. **Tier 2 — Detailed Issue-Solution File inside `capabilities/<capability>/learn/<issue-slug>.md`**:
   - Stores the complete context: **Symptom / Failure Mode**, **Root Cause (Why Naive Approaches Fail)**, **Verified Code / Architecture Solution**, and **Source Story ID**.

#### Example `## Technical Guardrails & Lessons Learned` Section in `capabilities/orders-reconciliation/spec.md`

```markdown
## Technical Guardrails & Lessons Learned (Progressive Disclosure)

> **Agent Instruction**: Scan the guardrail rules below before designing or coding changes in this capability. Load the linked `learn/*.md` file ONLY when your task touches the specified trigger condition.

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
| **Never call `list(QuerySet)` or `pd.DataFrame` on Order exports**; always stream via `QuerySet.iterator(chunk_size=2000)` to `s3fs`/multipart upload. | Touching CSV/XLSX export workers, memory limits, or large `Order` queries (`> 5k` rows). | [`learn/s3-chunked-csv-oom.md`](learn/s3-chunked-csv-oom.md) |
| **ECB daily FX rates are not published on weekends/TARGET holidays**; always join using `LATERAL` lookback (`<= settled_date ORDER BY rate_date DESC LIMIT 1`). | Writing SQL/ORM queries or tests involving multi-currency FX conversion. | [`learn/ecb-fx-weekend-fallback.md`](learn/ecb-fx-weekend-fallback.md) |
```

#### Copy-Ready Template for `capabilities/<capability>/learn/<issue-slug>.md`

```markdown
# Lesson Learned: [Short Descriptive Title of Issue & Solution]

- **Source Story & Date**: `STORY-104` (`2026-11-14`) | **Discovered During**: `1. Dev OWASP Audit` | `2. Human Review Rework` | `3. Staging Verification`
- **Stack Layer**: `Django 5.x ORM & Celery` | `Angular 17+ Signals` | `Flutter 3.x Offline`

## 1. Symptom / What Broke
[Exact error, test failure, OOM spike, race condition, or security flaw encountered during implementation or verification.]

## 2. Root Cause (Why the Naive Approach Failed)
[Why the obvious or default implementation failed in our architecture.]

## 3. Verified Solution & Reusable Pattern
[Exact code pattern, query structure, or architectural rule future agents MUST follow.]
```

---

### 6.2 Step-by-Step Spec Archive & Sync Protocol (`3. Verification` $\rightarrow$ `4. Production Done`)

When a card passes staging verification (`3. Verification & QA`) and is ready to move to `4. Production Done`, execute this 5-step **Spec Archive & Sync Protocol**:

1. **Locate Target Living Spec(s)**:
   - For each `scrumban-docs/specs/changes/<story-id>/specs/<capability>/spec.md`, open the corresponding living spec at `scrumban-docs/specs/capabilities/<capability>/spec.md` (create it and its `learn/` directory if this is a brand-new capability).
2. **Apply Structured Requirement Deltas**:
   - **`## ADDED Requirements`**: Append each `### Requirement: <Name>` block (and its `#### Scenario:` children) to `scrumban-docs/specs/capabilities/<capability>/spec.md`.
   - **`## MODIFIED Requirements`**: Locate the matching `### Requirement: <Name>` block in `scrumban-docs/specs/capabilities/<capability>/spec.md` and replace it in-place with the updated block from the change delta.
   - **`## REMOVED Requirements`**: Delete the matching `### Requirement: <Name>` block from `scrumban-docs/specs/capabilities/<capability>/spec.md`.
3. **Sync Lessons Learned (`## Technical Guardrails & Lessons Learned` + `learn/`)**:
   - If the story triggered any `🔴 Rework` loop, uncovered a non-obvious technical constraint, or solved a tricky bug during `1. Dev`, `2. Human Review`, or `3. Verification`:
     - Write a concise Issue-Solution file to `scrumban-docs/specs/capabilities/<capability>/learn/<issue-slug>.md`.
     - Append a 1-line summary row and trigger condition to the `## Technical Guardrails & Lessons Learned` table at the bottom of `scrumban-docs/specs/capabilities/<capability>/spec.md`.
4. **Archive the Change Folder & Queue Outbox**:
   - Move `scrumban-docs/specs/changes/<story-id>/` to `scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/` so `scrumban-docs/specs/changes/` contains only active in-progress Kanban cards (or run `python skills/agile-scrum-kanban/kanban-and-scrumban-flow/scripts/scrumban_spec.py archive <story-id>`).
5. **Enforce Capability Compaction (`<= 400 Lines` / `<= 10 Requirements`) & Commit**:
   - Keep each `capabilities/<capability>/spec.md` under **400 lines** (or $\le 10$ `### Requirement:` blocks). If a capability grows beyond 400 lines, shard it into sub-capabilities (e.g., `capabilities/orders-reconciliation/csv-exports/spec.md`) so agents never overload context windows.
   - Commit the updated `capabilities/<capability>/spec.md`, any new `capabilities/<capability>/learn/*.md` files, and the archived folder so `main` always has 100% synchronization between production code, living specifications, and engineering memory.

---

## 7. Preventing Spec Merge Conflicts Across Parallel AI Agent Worktrees

When running multiple AI coding subagents in parallel git worktrees (governed by $\text{Max Worktrees} \le 2 \times N_{\text{Human Reviewers}}$), follow these 3 rules to prevent spec delta collisions:

1. **Isolate Active Changes by Story ID Folder**:
   - During development (`Dev: Doing` $\rightarrow$ `Code Review`), each agent worktree ONLY writes inside its own isolated directory: `scrumban-docs/specs/changes/<story-id>/`. It NEVER edits `scrumban-docs/specs/capabilities/<capability>/spec.md` directly during coding, guaranteeing zero Git merge conflicts on living specs across parallel feature branches.
2. **Check Capability Requirement Disjointness at `Ready` Pull**:
   - Before pulling two stories into `Development: Doing` simultaneously that touch the *same* `<capability>`, inspect their `proposal.md` (or run `scrumban_spec.py status`). Modifying two different requirements (`### Requirement: A` vs. `### Requirement: B`) in the same capability is safe; mutating the *exact same* `### Requirement:` block simultaneously in two worktrees is forbidden—sequence them one after another.
3. **Merge Delta into `capabilities/` Only at Final Squash-Merge / Archive**:
   - Perform the delta merge into `scrumban-docs/specs/capabilities/<capability>/spec.md` as the final step when promoting the verified slice to `main` / `Production Done`.

---

## 8. Loosely Coupled Dual-Memory Orchestration (`MemSearch` Local + Out-of-Band `Honcho` Sync)

When operating Spec-Driven Scrumban alongside the Dual-Layer Memory stack from `memory-systems-advisor`, keep **MemSearch** and **Honcho** strictly decoupled so offline coding sessions never degrade:

1. **Plane 1: Spec-Driven Truth $\rightarrow$ Local MemSearch (Always-On & 100% Offline-Capable)**:
   - **MemSearch** maintains its own complete local memory: `MEMORY.md`, `.memsearch/PROJECT.md`, `.memsearch/USER.md`, `.memsearch/memory/REPO_MAP.md`, `.memsearch/memory/YYYY-MM-DD.md`, and `scrumban-docs/specs/capabilities/<domain>/` (`spec.md` + `learn/*.md`).
   - Configure `.memsearch.toml` to **exclude `scrumban-docs/specs/changes/**` and `scrumban-docs/specs/archive/**`** so `memsearch search` returns only verified production capabilities and `learn/` guardrails in `<10ms`.
2. **Plane 2: Scrumban Progress & Backlog $\rightarrow$ Honcho (Hooks, Cron, or User Request Only)**:
   - Never call Honcho inside inner coding/testing loops.
   - Instead, invoke `scripts/sync_scrumban_honcho.py` strictly via **(1) Lifecycle / Git Hooks** (`--trigger hook-stop` or `--trigger hook-archive`), **(2) Scheduled Cron** (`--trigger cron`), or **(3) Explicit User Request** (`--trigger manual`).
   - If the workstation is offline, `sync_scrumban_honcho.py` fails open (`exit 0`) and preserves unsynced archive milestones in `.memsearch/.honcho-sync-state.json` until the next online trigger.

### What Honcho Is Fed from `changes/` and `archive/` (Signal vs. Noise)

| Source Folder | **Extracted & Sent to Honcho** *(Strategic, Progress & ToM Signals)* | **Excluded from Honcho** *(Kept Local in MemSearch)* |
| :--- | :--- | :--- |
| **`scrumban-docs/specs/changes/<id>/`** *(Active WIP)* | • Story ID, Parent PRD & **Class of Service** (`Expedite`, `Fixed Date`, `Standard`, `Intangible`)<br>• Persona, JTBD, 1-line `## What Changes`, & explicit `Out of Scope` items<br>• Subtask progress ratio (`X/Y done`), Kanban column, **Work Item Age**, and **`🔴 Rework` / Blocker notes** from Human Code Review | File path trees, `design.md` JSON schemas, DB index DDL, and `specs/<cap>/spec.md` 4-Quadrant Gherkin blocks. |
| **`scrumban-docs/specs/archive/YYYY-MM-DD-<id>/`** *(Completed Delivery)* | • **Completion Milestone**: Story ID reached `Production Done` on `YYYY-MM-DD` (resolves earlier "in-progress" conclusions via Honcho Dreams)<br>• **Cycle Time** vs. SLE & delivered outcomes<br>• **1-Sentence Behavioral/Estimation Takeaway** (`Symptom` + `Root Cause`) from any `specs/<cap>/learn/*.md` file | Full `## 3. Verified Solution` code blocks and stack traces (already merged into `capabilities/<cap>/learn/` for local MemSearch). |
