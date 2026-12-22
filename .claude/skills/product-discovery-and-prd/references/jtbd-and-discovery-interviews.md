# Interactive Frontier Grilling, Domain Modeling, JTBD & Discovery Interviews

## Table of Contents
1. [Interactive Decision-Tree Grilling & Active Domain Modeling (`grill-with-docs` Protocol)](#1-interactive-decision-tree-grilling--active-domain-modeling-grill-with-docs-protocol)
2. [Jobs-to-be-Done (JTBD) Framework & Switch Timeline](#2-jobs-to-be-done-jtbd-framework--switch-timeline)
3. [Four Forces of Progress (Push, Pull, Anxiety, Habit)](#3-four-forces-of-progress-push-pull-anxiety-habit)
4. [Teresa Torres Opportunity Solution Tree (OST)](#4-teresa-torres-opportunity-solution-tree-ost)
5. [The Mom Test: Customer Interview Script & Question Bank](#5-the-mom-test-customer-interview-script--question-bank)
6. [Stakeholder & SME Gap Questionnaires (`to-questionnaire` Pattern)](#6-stakeholder--sme-gap-questionnaires-to-questionnaire-pattern)
7. [Assumption Mapping & Rapid Experiment Selection](#7-assumption-mapping--rapid-experiment-selection)
8. [Synthesizing Discovery Notes into Opportunity Snapshots](#8-synthesizing-discovery-notes-into-opportunity-snapshots)

---

## 1. Interactive Decision-Tree Grilling & Active Domain Modeling (`grill-with-docs` Protocol)

When `/agile:discover` (or a cold-start `/agile:prd`) runs, do not dump a guessed specification. Instead, interview the user in **Frontier Rounds** while actively maintaining `GLOSSARY.md` and `docs/adr/`.

### 1.1 The 5-Branch Product Decision Tree & Frontier Calculation

Map every product initiative across five interdependent branches. A question is on the **current frontier** only when its upstream prerequisites are settled:

```mermaid
flowchart TD
    Root["Raw Product Idea / Feature Request"]
    Root --> B1["Branch 1: Persona & JTBD Trigger\n(Who struggles, when, and what is the baseline workaround?)"]
    Root --> B2["Branch 2: Ubiquitous Domain Language\n(Canonical terms in GLOSSARY.md vs. overloaded synonyms)"]
    B1 --> B3["Branch 3: Scope Matrix & Non-Goals\n(P0 Walking Skeleton/MVP vs. Explicit Non-Goals)"]
    B2 --> B3
    B3 --> B4["Branch 4: Outcome Metrics & Guardrails\n(Primary Leading Metric + Technical/Business Counter-Metrics)"]
    B3 --> B5["Branch 5: Full-Stack Touchpoints & Pre-Mortem\n(Django / Angular / Flutter / OWASP + Tigers & Elephants)"]
```

### 1.2 Frontier Round Formatting & Execution Rules

1. **Ask the Whole Current Frontier in One Round**: Group all currently unblocked questions into a single numbered turn. Do not ask downstream questions that depend on an unanswered question in the current round.
2. **Word Questions So `"Yes"` Accepts Your Recommendation**: Always pair every question with an opinionated `➡️ **Recommended**:` answer grounded in the codebase and Lean PRD principles.
3. **Facts Are Your Job; Decisions Are the User's Job**:
   - Before or during a frontier round, inspect the codebase (or dispatch a read-only subagent) to find existing Django models, API serializers, Angular routes/stores, Flutter DTOs, and permission guards.
   - Never ask the user a factual codebase question you can look up yourself. While a subagent is exploring a technical fact, ask the non-blocked product frontier questions immediately.

```markdown
❓ **Q1** - **Target Persona & Tenant Scope**: Our Django `apps.users` module defines `ORG_OWNER`, `FINANCE_ADMIN`, and `BILLING_VIEWER`. Should bulk multi-currency reconciliation be restricted strictly to `ORG_OWNER` and `FINANCE_ADMIN`, leaving `BILLING_VIEWER` with read-only access to completed export snapshots?

➡️ **Recommended**: Yes — restrict reconciliation triggers to `ORG_OWNER` and `FINANCE_ADMIN`, and expose read-only history to `BILLING_VIEWER`.

---

❓ **Q2** - **Canonical Domain Term (`GLOSSARY.md`)**: You mentioned "fixing invoice batches", while `GLOSSARY.md` and `apps.billing` distinguish between a `SettlementBatch` (payout group from Stripe) and a `ReconciliationRun` (internal tax + FX audit export). Are we building `ReconciliationRun`?

➡️ **Recommended**: Yes — standardize on **ReconciliationRun** in `GLOSSARY.md` (marking *invoice batch* under `_Avoid_`).
```

### 1.3 Active Domain Modeling (`GLOSSARY.md`, `GLOSSARY-MAP.md`, and `docs/adr/`)

Update domain artifacts **lazily and inline** the moment a term or architectural trade-off settles during a frontier round—never wait until the end of the session:

1. **`GLOSSARY.md` Format (Pure Domain Language, Zero Implementation Details)**:
   - Single-context repos use `/GLOSSARY.md`. Multi-context repos use `/GLOSSARY-MAP.md` pointing to per-context glossaries (e.g., `src/billing/GLOSSARY.md`).
   - Keep definitions to 1–2 sentences describing *what the concept is* in the domain, followed by `_Avoid_:` for rejected synonyms.

   ```markdown
   # Billing & Reconciliation

   Defines core financial reconciliation concepts for multi-entity organizations.

   ## Language

   **ReconciliationRun**:
   An immutable audit pass that aggregates settled orders over a date range, normalizes line-item taxes into the organization's base currency, and produces a signed accounting export.
   _Avoid_: Invoice batch, billing export, payout sync

   **BaseCurrency**:
   The primary reporting ISO-4217 currency configured on an `Organization` for general ledger consolidation.
   _Avoid_: Default currency, home currency
   ```

2. **Architecture Decision Records (`docs/adr/NNNN-slug.md`) — The 3-Gate Test**:
   - Only offer or write an ADR in `docs/adr/` when **all three** are true:
     1. **Hard to reverse**: Changing direction later carries meaningful migration or rewrite cost.
     2. **Surprising without context**: A future engineer reading the code would ask *"Why did they build it this way?"*
     3. **Result of a real trade-off**: Genuine alternatives were weighed and one was chosen for specific reasons.
   - Keep ADRs concise (1–3 sentences stating context, decision, and why; optional `Status`, `Considered Options`, and `Consequences` only when they add high signal).

---

## 2. Jobs-to-be-Done (JTBD) Framework & Switch Timeline

Customers do not "buy products"—they **hire** a product to make progress in a specific struggling circumstance. Every JTBD statement must decompose into three dimensions:

| JTBD Dimension | Question to Answer | Concrete Example (B2B Field Service App) |
| :--- | :--- | :--- |
| **Functional Job** | What practical task is the user trying to accomplish? | Record completed HVAC inspection checklists and parts used while inside a basement with zero cellular reception. |
| **Emotional / Personal Job** | How does the user want to feel (or avoid feeling) while doing it? | Feel confident that my 45 minutes of inspection photos won't vanish when the app background-refreshes, without staying 1 hour unpaid at night re-typing paper notes. |
| **Social Job** | How does the user want to be perceived by peers, managers, or clients? | Be seen by the building manager and dispatcher as a reliable, compliant technician who delivers instant signed PDF certificates before leaving the site. |

### The JTBD Switch Timeline

When interviewing users who recently adopted a workaround or switched tools, map their journey across the 5 milestones:

```mermaid
flowchart LR
    T1["1. First Thought\n(Initial friction noticed)"] --> T2["2. Passive Looking\n(Tolerating workarounds)"]
    T2 --> T3["3. Active Looking\n(Trigger event forces search)"]
    T3 --> T4["4. Deciding\n(Evaluating trade-offs & anxieties)"]
    T4 --> T5["5. Consuming & Satisfaction\n(Did the new workflow solve the job?)"]
```

---

## 3. Four Forces of Progress (Push, Pull, Anxiety, Habit)

A user will only adopt a new workflow when the **Forces Driving Switch** outweigh the **Forces Blocking Switch**:

$$(\text{Push of Current Pain} + \text{Pull of New Solution}) > (\text{Anxiety of New Solution} + \text{Inertia of Existing Habit})$$

| Force | Direction | Discovery Diagnostic Question | Product / Engineering Design Lever |
| :--- | :--- | :--- | :--- |
| **Push** (Current Struggle) | Drives change | *"What broke the camel's back and made your old spreadsheet/process unacceptable?"* | Highlight exact error reduction and time saved on the highest-pain step. |
| **Pull** (New Outcome) | Drives change | *"What could your team do on Friday afternoon if this took 5 minutes instead of 4 hours?"* | Design an immediate "Aha!" moment within the first 60 seconds of use. |
| **Anxiety** (Fear of New) | Blocks change | *"What makes you nervous about switching to an automated sync?"* | Add dry-run previews, undo/rollback window, and explicit validation summaries. |
| **Habit** (Allegiance to Current) | Blocks change | *"What do you still love about your current Excel macro or manual checklist?"* | Support keyboard shortcuts, familiar CSV column headers, or one-click import. |

---

## 4. Teresa Torres Opportunity Solution Tree (OST)

An **Opportunity Solution Tree** prevents teams from falling in love with their first solution idea. Rules for building a valid OST:

1. **Root Node = Single Measurable Outcome**: Derived from business/product strategy (e.g., *Increase 7-day field technician checklist completion rate from 68% to 92%*).
2. **Opportunity Nodes = Customer Needs, Pain Points, or Desires**: Written in the customer's voice—**never** disguised solutions (*"I can't tell which photos failed to upload when I'm offline"*, NOT *"Add an upload retry button"*).
3. **Solution Nodes = At Least 3 Distinct Alternatives** per target opportunity.
4. **Assumption Tests = Fast Experiments** attached to the winning solution candidates.

```mermaid
flowchart TD
    Root["Outcome: Increase 7-day mobile inspection completion from 68% to 92%"]
    Root --> Opp1["Opportunity 1: 'My app freezes and loses form inputs when cell signal drops in basements'"]
    Root --> Opp2["Opportunity 2: 'Entering 40 serial numbers by typing on a phone keyboard takes 20 minutes'"]
    Opp1 --> Sol1A["Solution 1A: Local Drift (SQLite) offline-first outbox queue in Flutter"]
    Opp1 --> Sol1B["Solution 1B: Auto-save draft to SharedPreferences every field blur + manual sync button"]
    Opp2 --> Sol2A["Solution 2A: Native camera barcode/QR scanner in Flutter"]
    Opp2 --> Sol2B["Solution 2B: Pre-populate expected asset serial numbers from customer site history in Django API"]
    Sol1A --> Exp1A["Experiment 1A: 4-hour Flutter offline airplane-mode spike with 50MB photo payload"]
    Sol2A --> Exp2A["Experiment 2A: Test camera barcode scan speed on 10 dusty/scratched HVAC labels"]
```

---

## 5. The Mom Test: Customer Interview Script & Question Bank

Rob Fitzpatrick's **Mom Test** establishes three iron rules for customer interviews:
1. **Talk about their life and actual past workflows, NOT your feature idea.**
2. **Ask about specifics in the past ("the last time X happened"), NOT generics or future hypotheticals ("would you ever...").**
3. **Talk less and listen for emotion, workarounds, and money/time already spent.**

### Bad (Biased) vs. Good (Mom Test) Questions

| Anti-Pattern Question (Never Ask) | Why It Fails | Mom Test Replacement (Always Ask) |
| :--- | :--- | :--- |
| *"Would you use an AI-powered anomaly detector on your invoices?"* | Invites polite flattery; costs the user nothing to say "Yes, sounds cool!" | *"Walk me through the last time a billing error slipped past review. How did you catch it, and what happened next?"* |
| *"How much time do you usually spend on scheduling?"* | Users guess idealized averages and rationalize their habits. | *"Pull up your calendar from yesterday or last Tuesday—how many times did you have to reschedule a job, and what caused each one?"* |
| *"How much would you pay for automated compliance reports?"* | Hypothetical pricing without commitment is meaningless. | *"What tools or contractors are you currently paying for to handle compliance today? Who holds the budget for that?"* |

### Copy-Ready 25-Minute Discovery Interview Script

1. **Context & Role Warm-up (3 mins)**
   - *"Tell me briefly about your role and what a typical week looks like when things are going smoothly vs. when everything is on fire."*
2. **Anchoring in a Specific Recent Episode (8 mins)**
   - *"Think back to the very last time you had to `[perform core JTBD]`. When was that? Can you walk me through step-by-step what you opened first, who you talked to, and where the data lived?"*
3. **Probing Friction & Workarounds (7 mins)**
   - *"What was the most frustrating or error-prone part of that specific run?"*
   - *"Have you built any custom spreadsheets, scripts, or checklists to work around that? Can you show me (with sensitive data blurred)?"*
4. **Quantifying Cost & Urgency (4 mins)**
   - *"When that step goes wrong or takes too long, what is the ripple effect on the rest of your team or customers?"*
   - *"Have you tried solving this with another tool in the past 6 months? Why did you stop using it?"*
5. **Commitment & Referral Close (3 mins)**
   - *"If we prototype a workflow that eliminates `[specific friction they mentioned]`, can we put a 20-minute usability session on your calendar next Thursday using a real sample file?"*
   - *"Who else on your team deals with the downstream side of this problem that I should speak with?"*

---

## 6. Stakeholder & SME Gap Questionnaires (`to-questionnaire` Pattern)

Sometimes a frontier decision during `/agile:discover` or `/agile:prd` cannot be answered by the user or the codebase because the knowledge lives in **someone else's head** (e.g., a Tax Compliance Officer, Partner API Owner, or Regional Ops Lead).

When this happens, **grill the send, not the subject**, and generate an async discovery questionnaire file (`to-questionnaire-<slug>.md`):

1. **Step 1 — Who is it going to?**: Ask in one exchange the recipient's role, domain expertise, and relationship to the team (fixes tone and required context).
2. **Step 2 — What do you need back?**: Ask the specific decisions or facts the user cannot resolve alone to unblock the PRD frontier.
3. **Step 3 — Write `scrumban-docs/prd/to-questionnaire-<slug>.md`**: Order questions most-important-first (since async recipients may only give one pass), keep each question focused on a single idea with a `>` answer stub, and add a one-line `_Why this matters:_` note where a question could invite a throwaway answer:

```markdown
# Multi-Currency Reconciliation Tax & FX Rules Questionnaire

**Purpose:** Lock P0 calculation and audit rules for `PRD-2026-014` before Sprint Planning.
**From:** Product & Engineering, **To:** `@vp-finance-compliance`, **How your answers will be used:** Direct input into Section 3 (Scope) and Section 5 (Django/Audit Touchpoints) of the Lean PRD.

## Context
We are automating Friday multi-currency order reconciliation so Finance Admins can generate ERP-ready CSV exports in under 12 minutes instead of 4.5 hours.

## How to answer
Please fill in the `>` stubs below by **Thursday 5 PM** (~10 mins). Partial answers or "I don't know" are helpful—flag anything uncertain rather than skipping.

## FX Rate & Cutoff Rules

### Which FX rate timestamp must govern an order refunded in a different week than its capture date?
_Why this matters: Decides whether our Django ledger snapshots the ECB rate at capture time only, or stores separate capture and refund FX rates._

>

## Anything else?
Anything we didn't ask about audit compliance or regional tax rounding that we should know?

>
```

---

## 7. Assumption Mapping & Rapid Experiment Selection

Before committing full-stack engineering sprints, list every assumption required for a solution to succeed and map it by **Impact if Wrong (1–5)** and **Uncertainty (1–5)**:

| Assumption Statement | Risk Type | Impact (1–5) | Uncertainty (1–5) | Score | Selected Validation Experiment & Success Threshold |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Technicians have enough free local storage on company phones to cache 200MB of offline photos. | Feasibility | 5 | 4 | **20** | Query MDM device telemetry across 500 active phones; pass if $\ge 98\%$ have $>2\text{ GB}$ free storage. |
| Finance admins trust automated FX conversion enough to export without checking every row. | Value / Anxiety | 5 | 4 | **20** | Interactive Figma prototype with 5 admins; pass if $\ge 4/5$ complete export once "FX Rate Source + Timestamp" tooltip is shown. |
| Users will discover the bulk reconciliation action inside the Orders overflow menu. | Usability | 3 | 4 | **12** | 5-second first-click test or Painted-Door button in Angular; pass if $\ge 70\%$ find it within 10 seconds. |

---

## 8. Synthesizing Discovery Notes into Opportunity Snapshots

After every interview, immediately log a structured **Opportunity Snapshot** so insights feed directly into the Lean PRD:

```markdown
### Opportunity Snapshot: [Short Descriptive Title]
- **Participant / Segment**: [Anonymized ID, Role, Tenant Size, Date]
- **JTBD Trigger**: [Exact event that started the workflow]
- **Verbatim Quote**: "[Exact customer words capturing the struggle]"
- **Observed Workaround**: [What they actually did in Excel / Slack / legacy UI]
- **Quantified Pain**: [Time spent, error frequency, financial/SLA impact]
- **Target Opportunity Node on OST**: [Link to OST branch]
```

### Worked Example: Completed Opportunity Snapshot

```markdown
### Opportunity Snapshot: Basement Signal Loss Destroys 40-Minute HVAC Inspection Forms
- **Participant / Segment**: `P-07` — Senior HVAC Field Technician, Mid-Market Commercial Contractor (45 techs), 2026-10-18
- **JTBD Trigger**: Completing mandatory 28-point commercial boiler safety checklist inside a sub-basement mechanical room with 0 bars of LTE/5G.
- **Verbatim Quote**: "When I walk up the stairs and my phone switches from dead zone to 1 bar of cell service, the web wrapper reloads the page and wipes out every serial number and photo caption I typed for the last 40 minutes."
- **Observed Workaround**: Technician takes photos with the native iOS camera app, writes serial numbers on a cardboard notepad with a Sharpie, and spends 50 minutes sitting in the van after 5 PM typing everything into the app before driving home.
- **Quantified Pain**:
  - 45–60 minutes of unpaid/overtime evening data entry per technician per day.
  - 32% of inspections submitted >24 hours late, delaying customer invoicing by 3.2 days on average.
- **Four Forces Breakdown**:
  - **Push**: Fury over lost work and unpaid evening van admin time.
  - **Pull**: Instant signed PDF certificate generated on-site before walking out the door.
  - **Anxiety**: "What if offline mode says 'Saved' on my phone, but silently fails to upload before my tablet battery dies?"
  - **Habit**: Taking backup photos in the native iOS Camera Roll "just in case."
- **Target Opportunity Node on OST**: `OST-Node-1.1` (Reliable offline form persistence & transparent sync outbox status in Flutter).
```

### Experiment Selection Matrix (Matching Risk to Minimum Viable Proof)

| Experiment Type | Setup Time | Sample Size | Best Used To Validate... | Pass / Fail Decision Rule |
| :--- | :---: | :---: | :--- | :--- |
| **Mom Test Past-Behavior Interview** | 1–2 days | 6–8 users | Problem frequency, emotional intensity, and existing workarounds | $\ge 5/8$ participants demonstrate an active workaround or cost spent in the last 30 days. |
| **Interactive Figma / Storybook Walkthrough** | 1–2 days | 5 users | Usability risk & workflow comprehension | $\ge 4/5$ complete core task without facilitator hints in $< 3\text{ minutes}$. |
| **Painted-Door / Fake-Door CTA** | 4 hours | 200+ sessions | Demand / Value risk inside existing Angular/Flutter UI | Click-through rate on new action button $\ge 8\%$ of eligible active persona sessions. |
| **Concierge / Wizard-of-Oz MVP** | 2–3 days | 3–5 tenants | Outcome value before building backend automation | Customers manually submit inputs and actively use the generated output for 2 consecutive weeks. |
| **Timeboxed Architecture / Data Spike** | 4–8 hours | Benchmark dataset | Feasibility, latency, offline storage, or legacy data integrity | p95 execution meets target SLA on $2\times$ peak production dataset size. |

