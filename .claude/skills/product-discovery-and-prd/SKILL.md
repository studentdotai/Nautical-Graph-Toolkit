---
name: product-discovery-and-prd
description: >-
  Runs product discovery and writes Lean PRDs: grill-me interviews, GLOSSARY.md and ADR
  domain modeling, JTBD, opportunity solution trees and pre-mortem risks (`/agile:discover`,
  `/agile:prd`). Use when framing a new initiative, stress-testing requirements, aligning
  domain vocabulary or drafting a PRD before backlog slicing. Do not use for splitting PRDs
  into stories (use backlog-and-user-stories) or sprint planning (use
  scrum-sprint-lifecycle).
---

# Product Discovery & Lean PRD Architect

> [!IMPORTANT]
> **Critical Product Discovery & PRD Behavioral Rules**
> 1. **Never Jump Straight to Solutions**: Every feature request or stakeholder idea MUST first be reframed into an evidence-backed **Customer Problem Statement** and measurable **Desired Outcome** before specifying UI screens or API endpoints.
> 2. **Grill the Decision Frontier & Model the Domain Before Freezing Specs**: Never silently guess ambiguous product decisions or accept overloaded domain words (e.g., *"account"*, *"order"*, *"cancel"*). Map open decisions as a **design tree**, ask only the **current frontier** in numbered rounds (`❓ Q1 ... ➡️ Recommended answer`), dispatch subagents to verify codebase facts yourself, and update `GLOSSARY.md` (plus `docs/adr/` for hard-to-reverse trade-offs) inline as terms crystallize.
> 3. **Explicit Non-Goals Are Mandatory**: A PRD without an explicit **Out of Scope (Non-Goals)** table is incomplete and guarantees scope creep during engineering execution.
> 4. **Separate Outputs from Outcomes**: Shipping an API endpoint, CLI flag, or UI screen is an *output*; changing user behavior, task completion rate, or latency p95 is an *outcome*. Every PRD must pair a North Star / Leading Indicator with a Counter-Metric (Guardrail).
> 5. **Run a Pre-Mortem Before Engineering Commit**: Classify risks into **Tigers** (real, severe threats requiring mitigation), **Paper Tigers** (loudly feared non-issues), and **Elephants** (unspoken organizational or technical truths) before locking scope.
> 6. **Bridge Product & Real System Architecture (Stack-Agnostic + Active Overlays)**: Every Lean PRD must explicitly map **System Touchpoints** across the project's actual architectural layers (Backend/Data, Client UI/CLI, Integrations, and Security/Trust Boundaries) using only the **Active Stack Overlays** (`references/scrumban-overlay.md` in installed stack skills, declared in `scrumban-docs/specs/project-context.md`).

---

## Slash Commands & Stage Switching (`/agile:*` & `/scrumban:*`)

> These commands ship as the `scrumban` and `agile` Claude Code plugins in this library's `plugins/` folder. Install once per machine: `/plugin marketplace add <path-to-agent-skills-vn>`, then `/plugin install scrumban@agent-skills-vn` and `/plugin install agile@agent-skills-vn`. In harnesses without plugins, treat each command as a request to run the matching workflow below.

Use `/agile:*` for macro product/Scrum transitions and `/scrumban:*` for Kanban pull execution. `/agile:discover` and `/agile:prd` combine **decision-tree frontier grilling** and **active domain modeling** (`GLOSSARY.md` / ADRs) with structured Lean PRD synthesis, pausing at **Human Gate 1 (PRD Sign-Off)**:

| Slash Command | Active Skill | Autonomous Chaining vs. Human Gate Behavior |
| :--- | :--- | :--- |
| **`/agile:discover [topic]`** | **`product-discovery-and-prd`** | **Interactive Frontier Grilling & Domain Discovery (Phase 0–2)**: Maps the product decision tree, dispatches background subagents for repo facts, interviews the user in **Frontier Rounds** (`❓ Q1 ... ➡️ Recommended answer`), sharpens domain language inline in `GLOSSARY.md` (and `docs/adr/` when hard-to-reverse), frames JTBD & Opportunity Solution Tree, and generates Mom Test scripts or stakeholder `to-questionnaire-<slug>.md` docs for external gaps. |
| **`/agile:prd [idea]`** | **`product-discovery-and-prd`** | **Frontier Resolution $\rightarrow$ Lean PRD Synthesis (Phase 0–6)**:<br>• **Post-`/agile:discover` (Frontier Settled)**: No redundant re-interviewing (`to-spec` mode)—synthesizes settled decisions, `GLOSSARY.md` vocabulary, and ADRs across Phases 1–6 into `assets/prd-template.md` and **PAUSES at Human Gate 1 (PRD Sign-Off)**.<br>• **Cold Start (Unsettled Idea)**: Runs a compact **Frontier Grilling & Domain Modeling round** first to resolve high-impact product/architecture branches (unless `--fast` is passed), then auto-chains Phases 1–6 into the Lean PRD and pauses at **Human Gate 1**. |
| **`/agile:backlog [prd-id]`** | `backlog-and-user-stories` | **Next Stage (After PRD Sign-Off)**: Auto-chains 2D User Story Mapping $\rightarrow$ Vertical Story Splitting ($\le 3\text{d}$) $\rightarrow$ 4-Quadrant Gherkin ACs & RICE/WSJF ranking using the canonical `GLOSSARY.md` terms. *(Granular overrides: `/agile:map`, `/agile:stories`)*. |
| **`/agile:plan [sprint-n]`** | `scrum-sprint-lifecycle` | **Stage 3 (Human Gate 2 — Sprint Checkout)**: Runs 7-Gate DoR Audit $\rightarrow$ Net Capacity Math (70/20/10) $\rightarrow$ Outcome Sprint Goal & $\le 1\text{-day}$ subtasks $\rightarrow$ checks stories into `Sprint Backlog`. |
| **`/scrumban:propose <id>`** $\rightarrow$ **`/scrumban:dev <id>`** $\rightarrow$ **`/scrumban:ship <id>`** | `kanban-and-scrumban-flow` | **Stage 4 (Kanban Pull & Spec Deltas)**: `/scrumban:propose` scaffolds `scrumban-docs/specs/changes/<id>/`; `/scrumban:dev` auto-chains `dev_doing` $\leftrightarrow$ `dev_audit` $\rightarrow$ `dev_done` $\rightarrow$ `human_review` (**Human Gate 3**); `/scrumban:ship` auto-chains `verification` $\rightarrow$ `archive`. |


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
| Vague stakeholder idea, new feature initiative, or high-uncertainty problem | **`product-discovery-and-prd`** | Run Phase 0 Frontier Grilling & Domain Modeling (`GLOSSARY.md`), frame JTBD, build OST, and draft Lean PRD. |
| Stress-testing product requirements via multi-round interview & ubiquitous language | **`product-discovery-and-prd`** | Load `references/jtbd-and-discovery-interviews.md` (Section 1: Decision-Tree Grilling & Domain Modeling). |
| Customer interview script design, assumption experiments, or async SME questionnaires | **`product-discovery-and-prd`** | Load `references/jtbd-and-discovery-interviews.md` for Mom Test scripts, experiment matrix, & `to-questionnaire-<slug>.md`. |
| Drafting or reviewing a Product Requirements Document (PRD) & Pre-Mortem | **`product-discovery-and-prd`** | Load `references/lean-prd-and-pre-mortem.md` and `assets/prd-template.md`. |
| Slicing an approved PRD into 2D Story Maps, INVEST stories, & Gherkin ACs | `backlog-and-user-stories` | Defer after PRD sign-off to create vertical slices and RICE/WSJF priorities. |
| Capacity planning, Sprint Goal creation, DoR/DoD gates, or retrospectives | `scrum-sprint-lifecycle` | Defer once stories are refined and ready for sprint execution. |
| Continuous flow optimization, WIP limits, Cycle Time, or CFD diagnosis | `kanban-and-scrumban-flow` | Defer for board flow governance and throughput forecasting. |

---

## Core Workflow

### Phase 0: Interactive Decision-Tree Grilling & Active Domain Modeling (`grill-with-docs` Pattern)

Whenever `/agile:discover` is invoked—or when `/agile:prd` receives an underspecified idea with unsettled product branches—interview the user relentlessly until you reach a shared understanding while actively sharpening the repository's domain model:

1. **Work the Product Decision Tree in Frontier Rounds (`grilling`)**:
   - Map open product and architectural choices as a **design tree** spanning: *(a) Target Persona & JTBD Trigger*, *(b) Domain Vocabulary & Invariants*, *(c) Scope Boundaries & Non-Goals*, *(d) Outcome Metrics & SLAs*, and *(e) Full-Stack Touchpoints & Pre-Mortem Tigers/Elephants*.
   - The **frontier** is every decision whose prerequisites are already settled—the questions you can ask *right now* without guessing at upstream answers.
   - Ask the **entire current frontier in one round**, numbering each question and providing your recommended answer worded so `"yes"` accepts your recommendation:

   ```markdown
   ❓ **Q1** - **<Question Title>**: <Question body explaining the trade-off or boundary, including options if applicable>

   ➡️ **Recommended**: <Your opinionated recommendation based on repo context and Lean PRD best practices>

   ---

   ❓ **Q2** - **<Question Title>**: <Question body>

   ➡️ **Recommended**: <Your opinionated recommendation>
   ```

   - Wait for the user's answers before advancing. Each round reshapes the tree and unlocks downstream questions for the next frontier round. The interview is complete when the frontier is empty (or when the user explicitly requests immediate PRD synthesis).

2. **Facts Are the Agent's Job; Decisions Are the User's Job**:
   - Never ask the user for facts that already exist in the repository (e.g., existing Django models, DRF/Ninja endpoints, Angular Signal stores, Flutter DTO enums, or RBAC roles).
   - Dispatch a read-only exploration subagent (or inspect files directly) to gather codebase facts. While an exploration is running, only questions downstream of that fact wait; ask the rest of the current frontier immediately.

3. **Active Domain Modeling (`GLOSSARY.md` & `docs/adr/`)**:
   - **Challenge & Sharpen Fuzzy Language**: If the user uses an overloaded term (*"account"*, *"organization"*, *"invoice"*, *"cancel"*) or contradicts existing terminology, call it out in the frontier round (*"Your codebase uses `Organization` for tenants, not `Account`—should we standardize on `Organization`?"*).
   - **Update `GLOSSARY.md` Inline**: As soon as a domain term is resolved, create or update `GLOSSARY.md` at the repo root (or the relevant bounded context in `GLOSSARY-MAP.md`) lazily and immediately. Keep definitions to 1–2 tight sentences of pure domain meaning with an `_Avoid_:` line—never put implementation details in `GLOSSARY.md`.
   - **Record ADRs Sparingly (`docs/adr/NNNN-slug.md`)**: Offer or write a concise 1-paragraph Architecture Decision Record in `docs/adr/` **only** when all three criteria hold:
     1. **Hard to reverse** (high future switching cost),
     2. **Surprising without context** (future engineers would wonder *"why did they do it this way?"*), and
     3. **Result of a real trade-off** (genuine alternatives were evaluated and rejected for specific reasons).

4. **External Knowledge Gaps (`to-questionnaire` vs. Mom Test)**:
   - If a frontier question cannot be answered because the knowledge lives in an external stakeholder or SME's head (legal, finance ops, partner team), **grill the send, not the subject** (ask *who* it goes to and *what decisions* you need back) and generate a targeted async questionnaire at `scrumban-docs/prd/to-questionnaire-<slug>.md`.
   - If the gap is empirical customer behavior or value risk, generate a **Mom Test** past-behavior interview script or rapid assumption experiment in Phase 2.

---

### Phase 1: Problem Framing & Jobs-to-be-Done (JTBD) Synthesis

Before writing requirements, interrogate the problem space:

1. **Extract the Core Job Statement**:
   $$\text{When } [\text{struggling moment / trigger}], \text{ I want to } [\text{motivation / progress}], \text{ so I can } [\text{desired outcome without current friction}].$$
2. **Quantify the Baseline Pain**:
   - **Who** experiences the problem? (Persona, role, tenant tier, permission level)
   - **How often** does the trigger occur? (Hourly, daily, monthly billing cycle)
   - **What is the current workaround?** (Spreadsheets, manual support tickets, multi-tab copy-paste)
   - **What is the cost of inaction?** (Churn risk, SLA breach, support load, lost conversion)

| Dimension | Weak Problem Framing (Output-Biased) | Strong Problem Framing (Outcome-Driven) |
| :--- | :--- | :--- |
| **Problem** | "Users need a bulk CSV export button on the orders page." | "Finance managers spend 4.5 hours every Friday manually reconciling 1,200+ weekly orders across 3 regional currencies because line-item tax breakdowns are only visible inside individual order modals." |
| **Target Persona** | "All users" | "Multi-entity Finance Admins (`role=FINANCE_ADMIN`) handling >300 orders/week" |
| **Evidence** | "Sales requested it in Slack" | "18 Zendesk tickets/month + 6 recorded session replays showing 40+ tab openings per session" |

---

### Phase 2: Opportunity Mapping & Assumption De-Risking

Map the path from business outcome to validated solutions using Teresa Torres's **Opportunity Solution Tree (OST)** and test the riskiest assumptions before writing production code.

```
[Desired Product Outcome] (e.g., Reduce weekly financial reconciliation time from 4.5h to <15m)
   ├── [Opportunity 1: Unmet Need / Pain Point]
   │      ├── [Candidate Solution 1A] ──> [Riskiest Assumption Test 1A]
   │      └── [Candidate Solution 1B] ──> [Riskiest Assumption Test 1B]
   └── [Opportunity 2: Friction / Workaround]
          └── [Candidate Solution 2A] ──> [Riskiest Assumption Test 2A]
```

Evaluate every candidate solution across the **Four Core Product Risks** (Marty Cagan) and score assumptions on **Importance $\times$ Uncertainty**:

$$\text{Assumption Priority Score} = \text{Impact if Wrong } (1\text{–}5) \times \text{Evidence Deficit } (1\text{–}5)$$

| Risk Category | Diagnostic Question | Validation Experiment (Fastest Proof) |
| :--- | :--- | :--- |
| **1. Value Risk** | Will customers actually use or choose this to solve their job? | Mom Test interview, Fake-Door / Painted-Door CTA, Concierge MVP |
| **2. Usability Risk** | Can users figure out how to complete the workflow without assistance? | 5-user task-based prototype test (Figma / Angular storybook spike) |
| **3. Feasibility Risk** | Can our team build this within latency, data, and infra constraints? | Timeboxed 4-hour technical spike (Django query plan, Flutter offline sync test) |
| **4. Viability / Security Risk** | Does this comply with legal, privacy, unit economics, and OWASP gates? | Threat model review, GDPR/PCI check, unit cost calculation |

---

### Phase 3: Outcome Metrics & Guardrail Design

Every Lean PRD must define three tiers of telemetry so engineering knows what events and audit logs to instrument in Django, Angular, and Flutter:

1. **Primary Outcome Metric (Leading Indicator)**: Measures whether the user achieved the JTBD outcome within a short feedback window.
   $$\text{Task Success Rate} = \frac{\text{Completed Workflows Meeting Target SLA}}{\text{Initiated Workflows}} \times 100\%$$
2. **Adoption & Engagement Metric**: Measures feature discovery, repeat usage, and time-to-value ($TTV$).
3. **Counter-Metrics (Guardrails)**: Metrics that MUST NOT degrade when the feature ships.

| Metric Tier | Example Definition | Baseline | Target (30 Days Post-GA) | Guardrail Threshold |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Outcome** | Median time from reconciliation start to ERP-ready export | 270 min | $< 12\text{ min}$ | — |
| **Adoption** | % of active `FINANCE_ADMIN` tenants completing $\ge 1$ automated reconciliation/week | 0% | $\ge 65\%$ | — |
| **Technical Guardrail** | Django export endpoint p95 latency & memory ceiling | N/A | p95 $< 800\text{ ms}$ (async job $>5\text{k}$ rows) | Abort rollout if DB CPU $> 70\%$ or error rate $> 0.5\%$ |
| **Business Guardrail** | Support ticket volume on billing discrepancies | 18 / mo | $\le 4\text{ / mo}$ | Rollback if discrepancy tickets spike $> 25\%$ |

---

### Phase 4: Scope Boundaries & System Touchpoints (Stack-Agnostic + Active Overlays)

Prevent mid-sprint surprises by explicitly declaring **In Scope (P0/P1)**, **Out of Scope (Non-Goals)**, and **System Touchpoints**. Load stack-specific touchpoint questions only from the **Active Stack Overlays** installed in the project (e.g., `references/scrumban-overlay.md` inside installed Django, Angular, Flutter, or Python skills listed in `scrumban-docs/specs/project-context.md`):

| Architectural Layer | Required PRD Readiness Questions |
| :--- | :--- |
| **Backend / Domain & Data** | Which domain models, storage schemas, indexes, async workers, CLI commands, or API endpoints are added/mutated? Does it require a zero-downtime migration or feature flag? |
| **Client UI / Presentation** | Which views, routes, state stores, and validations change (or `N/A` for headless/CLI)? What are the empty, loading, error, and forbidden UI states? |
| **Secondary Clients & Integrations** | Is cross-platform/mobile parity required in v1 or explicitly Out of Scope (API backward-compatible)? How do older client binaries, offline caches, or external webhooks behave? |
| **Security, Privacy & Trust Boundaries** | Which roles/callers can invoke this? Does it touch PII/secrets or untrusted files/URLs? Are rate limits, audit logs, and tenant/owner isolation enforced? |

---

### Phase 5: Shreyas Doshi Pre-Mortem Risk Classification

Before handing the PRD to `backlog-and-user-stories`, run a structured **Pre-Mortem**: *"Imagine it is 60 days after launch and this initiative failed spectacularly. What went wrong?"*

Classify every surfaced concern into three buckets:

| Classification | Definition | Required Action in PRD |
| :--- | :--- | :--- |
| **Tiger** | A genuine, high-probability or high-severity threat that will sink the launch if ignored (e.g., synchronous CSV generation timing out Cloudflare at 50k rows). | Assign a **Concrete Mitigation**, **Owner**, and **Pre-Launch Gate** directly in the PRD architecture/scope section. |
| **Paper Tiger** | A vocal stakeholder worry that looks scary on the surface but has negligible real-world probability or impact (e.g., "What if a user wants to export in XML for Lotus 1-2-3?"). | Document why it is low risk, place it in **Out of Scope**, and monitor via lightweight telemetry rather than over-engineering v1. |
| **Elephant** | An uncomfortable truth everyone on the team knows privately but avoids saying aloud (e.g., "Our legacy billing ledger has 4% unindexed duplicate rows that will corrupt any automated report"). | Surface explicitly, schedule an immediate **Data/Architecture Spike**, and block commitment until resolved. |

#### Pre-Mortem Facilitation Script (15-Minute Team Huddle)

```markdown
1. Silent Brainstorm (3 mins):
   "Imagine it is 60 days after GA and this initiative failed. Write down:
    - 1 technical/security failure (Django, DB, S3, Flutter offline, OWASP)
    - 1 user adoption/UX failure (Angular/Flutter usability, untrusted data)
    - 1 unspoken dependency or legacy data truth"
2. Cluster & Label (5 mins):
   Tag each sticky note as [TIGER], [PAPER TIGER], or [ELEPHANT].
3. Commit Mitigations (7 mins):
   - Every [TIGER] becomes a P0 requirement in Section 3.1 of the PRD.
   - Every [ELEPHANT] becomes a timeboxed 4-8h Pre-Sprint Spike with a named owner.
   - Every [PAPER TIGER] moves to Section 3.2 (Explicit Non-Goals) with a telemetry trigger.
```

---

### Phase 6: Phased Rollout, Feature Flags & Kill-Switch Governance

Never launch a full-stack initiative to 100% of tenants without a progressive rollout plan:

| Rollout Stage | Target Cohort | Duration | Promotion Gate to Next Stage | Automatic Rollback / Kill-Switch Trigger |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 0: Dark Launch** | Internal Staging & Synthetic Monitors | 2 days | Zero migration locks, p95 latency within budget | Any 5xx spike or DB query plan regression |
| **Stage 1: Design Partners** | 5–10 Opt-in Beta Tenants (`ff_enabled`) | 5–7 days | $\ge 60\%$ task completion + qualitative confirmation | Data accuracy mismatch or P1 usability blocker |
| **Stage 2: Cohort Ramp** | 10% $\rightarrow$ 50% $\rightarrow$ 100% Production | 3–5 days | Primary Leading Metric trending toward target | Error rate $> 0.5\%$ or support ticket spike $> 25\%$ |

---

## Reference Library (Progressive Disclosure)

Load the specific reference or template file below based on your current discovery or PRD authoring task:

| Resource File | Read When... |
| :--- | :--- |
| [`references/lean-prd-and-pre-mortem.md`](references/lean-prd-and-pre-mortem.md) | Read when synthesizing settled frontier decisions into a Lean PRD (`to-spec` mode), defining full-stack Django/Angular/Flutter touchpoints, establishing non-goals, linking `GLOSSARY.md` / `docs/adr/`, or facilitating a Tigers / Paper Tigers / Elephants pre-mortem. |
| [`references/jtbd-and-discovery-interviews.md`](references/jtbd-and-discovery-interviews.md) | Read when running a Phase 0 Decision-Tree Frontier Grilling interview, modeling domain vocabulary in `GLOSSARY.md` and `docs/adr/`, writing JTBD statements, mapping Opportunity Solution Trees, scripting Mom Test interviews, or drafting a stakeholder `to-questionnaire-<slug>.md`. |
| [`assets/prd-template.md`](assets/prd-template.md) | Read when generating a complete, copy-ready Lean Product Requirements Document artifact for a new feature, epic, or architectural initiative. |

---

## Common Gotchas & Anti-Patterns

1. **The "Feature Factory" Solution Spec**: Writing a PRD that starts with *"Add a toggle in settings and a new column in Postgres"* without stating what user problem is solved or how success will be measured.
   - *Fix*: Reject solution-first prompts; complete Phase 0–1 (Frontier Grilling + JTBD + Baseline Pain) and Phase 3 (Outcome Metrics) first.
2. **Guessing Decisions or Asking the User for Codebase Facts**: Generating a full PRD with 10 silently assumed product choices, or asking the user *"What fields are currently on the Django Order model?"*
   - *Fix*: Dispatch a read-only subagent to look up codebase facts yourself, and ask the user only the unsettled **Product Decision Frontier** (`❓ Q1 ... ➡️ Recommended`).
3. **Allowing Fuzzy or Overloaded Domain Terms into the PRD**: Letting terms like *"Account"*, *"Client"*, and *"Organization"* mean the same thing across different sections of the PRD.
   - *Fix*: Challenge ambiguous terminology during Phase 0 grilling and record canonical terms + `_Avoid_:` synonyms immediately in `GLOSSARY.md`.
4. **Vanity Metrics Instead of Behavioral Outcomes**: Using "Total page views" or "Number of clicks" as the primary success metric.
   - *Fix*: Pair task completion rate or time-to-value with a strict Counter-Metric (e.g., error rate, rollback rate, p95 latency).
5. **Hidden Cross-Platform Drift**: Writing a web-centric PRD that forgets how Flutter mobile clients handle older app binaries, push payloads, or new enum values returned by the Django API.
   - *Fix*: Always populate the Full-Stack System Touchpoints matrix (Django, Angular, Flutter, Security) even if a layer is explicitly marked `Out of Scope for v1 (API backward-compatible)`.
6. **Asking Hypothetical Future Questions in Interviews**: Asking users *"Would you use a feature that automatically exports reports?"* (guaranteed false-positive compliments).
   - *Fix*: Apply **The Mom Test** rules from `references/jtbd-and-discovery-interviews.md`—anchor every question in past behavior (*"Walk me through the last time you reconciled weekly orders"*).
7. **Treating Paper Tigers Like Real Tigers**: Delaying v1 launch by 4 sprints to build complex edge-case automation for a scenario that occurs $<0.1\%$ of the time, while ignoring the Elephant in the database schema.
   - *Fix*: Run the Phase 5 Pre-Mortem table and require empirical frequency data before promoting any edge case to P0 scope.

---

## Verification & Completion Checklist

Before marking a Product Discovery or Lean PRD task complete, verify all of the following:

- [ ] **Decision Frontier Settled & Domain Modeled**: Open product branches were grilled via numbered frontier rounds (`❓ Qn / ➡️ Recommended`), resolved domain terms are updated in `GLOSSARY.md` (with `_Avoid_:` lists), and any hard-to-reverse architectural trade-offs are recorded in `docs/adr/`.
- [ ] **Problem & JTBD**: The PRD states a clear, solution-agnostic problem statement, target persona, quantified baseline pain, and JTBD formula using canonical `GLOSSARY.md` vocabulary.
- [ ] **Metrics & Guardrails**: At least one Primary Leading Outcome Metric (with baseline and target) and one Counter-Metric / Technical Guardrail are defined with exact telemetry event names.
- [ ] **Explicit Scope Boundaries**: Both **In Scope (P0 / P1)** and **Out of Scope (Non-Goals with rationale)** are documented in structured tables.
- [ ] **System Touchpoints**: Impact across the project's active layers (Backend/Data, Client UI/CLI, Secondary Clients/Integrations, and Security/Trust Boundaries) is mapped using only the project's active stack overlays from `scrumban-docs/specs/project-context.md`.
- [ ] **Pre-Mortem Completed**: At least 1 Tiger, 1 Paper Tiger, and 1 Elephant (or explicit architectural risk) are analyzed with concrete mitigation owners.
- [ ] **Open Questions Resolved or Owned**: Every remaining external question has a named owner, decision deadline, default fallback assumption, or generated `to-questionnaire-<slug>.md` so engineering is not blocked.
