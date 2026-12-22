# Quantitative & Qualitative Backlog Prioritization Frameworks

## Table of Contents
1. [Selecting the Right Prioritization Framework](#1-selecting-the-right-prioritization-framework)
2. [RICE Scoring Framework (Reach, Impact, Confidence, Effort)](#2-rice-scoring-framework-reach-impact-confidence-effort)
3. [WSJF & Cost of Delay (Weighted Shortest Job First)](#3-wsjf--cost-of-delay-weighted-shortest-job-first)
4. [MoSCoW Scope Commitment Rules (With Capacity Guardrails)](#4-moscow-scope-commitment-rules-with-capacity-guardrails)
5. [The Kano Model: Basic Expectations, Performance, and Delighters](#5-the-kano-model-basic-expectations-performance-and-delighters)
6. [Handling Technical Debt, Security Fixes, and Bugs in One Unified Backlog](#6-handling-technical-debt-security-fixes-and-bugs-in-one-unified-backlog)

---

## 1. Selecting the Right Prioritization Framework

Do not use the same prioritization lens for every planning altitude. Match the framework to the decision horizon:

| Planning Horizon | Recommended Framework | Why It Fits |
| :--- | :--- | :--- |
| **Quarterly Roadmap / Epic Selection** | **RICE** + **Kano Model** | Balances broad customer reach and evidence confidence against person-weeks of investment. |
| **Sprint-by-Sprint Sequencing / Continuous Flow** | **WSJF (Cost of Delay $\div$ Job Size)** | Maximizes economic value delivered per unit of time by surfacing high-urgency, small-duration stories first. |
| **Fixed-Date Release / Regulatory Deadline** | **MoSCoW** (with 60% Must-Have cap) | Forces explicit agreement on what drops first if schedule risk materializes. |

```mermaid
flowchart LR
    Pool["Unranked Backlog Candidates\n(Features, Tech Debt, Security, Bugs)"] --> Gate{"Planning Altitude?"}
    Gate -- "Quarterly Epics" --> RICE["RICE Scoring\n(Reach * Impact * Confidence) / Effort"]
    Gate -- "Next 1-3 Sprints" --> WSJF["WSJF Sequencing\nCost of Delay / Job Duration"]
    Gate -- "Fixed Release Cutline" --> MoSCoW["MoSCoW Allocation\n<=60% Must, 20% Should, 20% Could"]
```

---

## 2. RICE Scoring Framework (Reach, Impact, Confidence, Effort)

Developed by Intercom, **RICE** prevents pet projects with low reach or speculative evidence from dominating the roadmap:

$$\text{RICE Score} = \frac{\text{Reach} \times \text{Impact} \times \text{Confidence}}{\text{Effort}}$$

### Strict Scoring Calibration Rubrics

| Factor | Unit / Scale | Calibration Rule (Anti-Gaming Guardrail) |
| :--- | :--- | :--- |
| **Reach ($R$)** | Concrete users or tenants per quarter | Pull from production database/analytics (e.g., `620 active multi-currency tenants`), never a percentage. |
| **Impact ($I$)** | Discrete multiplier:<br>`3.0` = Massive<br>`2.0` = High<br>`1.0` = Medium<br>`0.5` = Low<br>`0.25` = Minimal | Tied directly to the primary outcome metric in the PRD. Requires Tech Lead + PM agreement to assign `2.0` or `3.0`. |
| **Confidence ($C$)** | Percentage (`0.50`, `0.80`, `1.00`) | - **`1.00` (100%)**: Backed by production telemetry + usability prototype + engineering spike.<br>- **`0.80` (80%)**: Backed by $\ge 5$ Mom Test customer interviews + rough sizing.<br>- **`0.50` (50%)**: Internal hypothesis or single stakeholder request. (**Hard cap at 0.50 without user evidence**). |
| **Effort ($E$)** | Person-Weeks (Full-Stack) | Sum of Django + Angular + Flutter + QA engineering weeks. Minimum floor is `0.5` person-weeks. |

### Worked RICE Prioritization Table

| Initiative ID & Title | Reach (Tenants/Qtr) | Impact (`0.25–3.0`) | Confidence (`0.5–1.0`) | Effort (Person-Weeks) | RICE Score | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :-: |
| **`INIT-01`**: Async Multi-Currency CSV Export | 480 | 2.0 | 1.00 | 1.5 | **640.0** | **1** |
| **`INIT-02`**: Flutter Offline Inspection Outbox | 310 | 3.0 | 0.80 | 2.0 | **372.0** | **2** |
| **`INIT-03`**: Custom Invoice PDF Logo & Color Theme | 850 | 0.5 | 0.80 | 2.5 | **136.0** | **3** |
| **`INIT-04`**: AI Voice-to-Filter Search Bar | 900 | 1.0 | 0.50 | 5.0 | **90.0** | **4** |

---

## 3. WSJF & Cost of Delay (Weighted Shortest Job First)

Derived from Donald Reinertsen's flow economics, **WSJF** proves mathematically that when jobs vary in both value and duration, sequencing by **Cost of Delay divided by Job Size** minimizes total delay cost across the portfolio:

$$\text{Cost of Delay (CoD)} = \text{User/Business Value} + \text{Time Criticality} + \text{Risk Reduction / Opportunity Enablement}$$

$$\text{WSJF} = \frac{\text{Cost of Delay (CoD)}}{\text{Job Size (Story Points or Ideal Days)}}$$

### Step-by-Step WSJF Estimation Procedure
1. List all candidate stories/features in a table.
2. Score **one column at a time** vertically using modified Fibonacci (`1, 2, 3, 5, 8, 13, 20`).
3. Every column MUST contain at least one `1` (the baseline reference item for that dimension).
4. Sum the three numerator columns to compute **Cost of Delay**, then divide by **Job Size**.

### Worked WSJF Backlog Sequencing Table

| Story ID & Summary | User / Business Value (`1–20`) | Time Criticality (`1–20`) | Risk Reduction / Opp. Enablement (`1–20`) | **Cost of Delay (CoD)** | Job Size (`1–20`) | **WSJF Score** | Pull Order |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| **`STORY-208`**: Tenant Webhook Secret Rotation + IDOR Fix | 5 | 8 | 13 | **26** | 2 | **13.00** | **#1** |
| **`STORY-104`**: Async Multi-Currency CSV Export (P0) | 13 | 8 | 5 | **26** | 3 | **8.67** | **#2** |
| **`STORY-401`**: Flutter HVAC Checklist Walking Skeleton | 8 | 5 | 8 | **21** | 3 | **7.00** | **#3** |
| **`STORY-312`**: Composite Postgres Index on `OrderLineItem` | 2 | 5 | 13 | **20** | 3 | **6.67** | **#4** |
| **`STORY-109`**: Saved Filter Presets in Angular Table | 5 | 2 | 1 | **8** | 3 | **2.67** | **#5** |
| **`STORY-501`**: Full NetSuite ERP Two-Way OAuth Sync | 13 | 3 | 3 | **19** | 13 | **1.46** | **#6** |

> **Key Insight**: Even though `STORY-501` (NetSuite Sync) has high User Value (`13`), its large Job Size (`13`) yields a WSJF of `1.46`. Delivering `STORY-208`, `STORY-104`, `STORY-401`, and `STORY-312` first captures **93 points of Cost of Delay** in just **11 units of effort** before touching the 13-point monolith.

---

## 4. MoSCoW Scope Commitment Rules (With Capacity Guardrails)

MoSCoW (`Must Have`, `Should Have`, `Could Have`, `Won't Have This Time`) fails when stakeholders mark 95% of items as `Must Have`. Enforce the **60 / 20 / 20 Effort Allocation Rule**:

| MoSCoW Bucket | Definition & Litmus Test | Max Effort Allocation |
| :--- | :--- | :---: |
| **M — Must Have** | Non-negotiable launch blockers. If even one `Must Have` is missing, the release is illegal, unsafe, or fails the core JTBD. | **$\le 60\%$ of capacity** |
| **S — Should Have** | Important capabilities with high value, but the release can still ship with a documented temporary workaround if delayed. | **$\approx 20\%$ of capacity** |
| **C — Could Have** | Desirable UX polish or convenience enhancements that serve as the **contingency buffer** if `Must Haves` hit unexpected complexity. | **$\approx 20\%$ of capacity** |
| **W — Won't Have (This Time)** | Explicitly excluded from the current release window to protect focus. Logged in the PRD Non-Goals table. | **0% (Deferred)** |

---

## 5. The Kano Model: Basic Expectations, Performance, and Delighters

Classify features into four Kano categories by asking paired **Functional** (*"How do you feel if this feature is present?"*) and **Dysfunctional** (*"How do you feel if this feature is absent?"*) questions:

| Kano Category | User Reaction Curve | Full-Stack Engineering Examples | Investment Strategy |
| :--- | :--- | :--- | :--- |
| **Must-Be (Threshold / Basic)** | Users take it for granted when present, but are furious when broken or missing. | Zero cross-tenant data leaks, accurate tax math, sub-second login, offline form draft preservation. | Build to reliability standard (`P0`), then stop over-investing in fancy UI. |
| **One-Dimensional (Performance)** | Satisfaction scales linearly with speed, capacity, or accuracy. | Export throughput (50k rows in $<4\text{s}$), Flutter cold-start time, search filter accuracy. | Compete aggressively here using WSJF. |
| **Attractive (Delighters / Exciters)** | Unexpected conveniences that create word-of-mouth enthusiasm without penalty if absent. | One-click camera barcode scan auto-filling HVAC part numbers; smart anomaly badge on duplicate invoices. | Sprinkle 1 high-ROI low-effort Delighter per release after Must-Be & Performance items pass DoD. |
| **Indifferent** | Users do not care whether it exists or not. | Animated 3D charts on accounting ledgers; custom sound effects on button clicks. | Ruthlessly eliminate from the backlog. |

---

## 6. Handling Technical Debt, Security Fixes, and Bugs in One Unified Backlog

Never maintain a hidden "shadow engineering backlog" separate from the product backlog. Use **WSJF's Risk Reduction / Opportunity Enablement** column plus explicit **Capacity Allocation Guardrails** (detailed further in `scrum-sprint-lifecycle`):

1. **Security Vulnerabilities (CVSS $\ge 7.0$ / OWASP High)**: Automatically score `20` on Time Criticality and `20` on Risk Reduction in WSJF, placing them at the top of the pull queue.
2. **Performance & Database Tech Debt**: Frame in terms of **Risk Reduction** (e.g., *"Prevents Friday 502 outage when tenant order volume crosses 25k rows"* $\rightarrow$ `Risk Reduction = 13`).
3. **Architectural Enablers**: Score on **Opportunity Enablement** (how many downstream product stories are unlocked or made $3\times$ faster by completing this enabler first).

---

## 7. Worked Kano Survey & Feature Classification Matrix

To prevent engineering teams from over-investing in Indifferent features while neglecting Must-Be reliability, run a paired **Kano Questionnaire** across 10–20 target users:

- **Functional Question**: *"If the app automatically saves your inspection checklist offline when cellular signal drops, how do you feel?"*
- **Dysfunctional Question**: *"If the app does NOT save your inspection checklist offline when cellular signal drops, how do you feel?"*

*(Answer Choices: `1. I like it`, `2. I expect it`, `3. I am neutral`, `4. I can tolerate it`, `5. I dislike it`)*

### Kano Evaluation Lookup Table

| Functional $\downarrow$ \ Dysfunctional $\rightarrow$ | 1. Like | 2. Expect | 3. Neutral | 4. Tolerate | 5. Dislike |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. I like it** | Questionable (`Q`) | **Attractive (`A`)** | **Attractive (`A`)** | **Attractive (`A`)** | **One-Dimensional (`O`)** |
| **2. I expect it** | Reverse (`R`) | Indifferent (`I`) | Indifferent (`I`) | Indifferent (`I`) | **Must-Be (`M`)** |
| **3. I am neutral** | Reverse (`R`) | Indifferent (`I`) | Indifferent (`I`) | Indifferent (`I`) | **Must-Be (`M`)** |
| **4. I can tolerate it** | Reverse (`R`) | Indifferent (`I`) | Indifferent (`I`) | Indifferent (`I`) | **Must-Be (`M`)** |
| **5. I dislike it** | Reverse (`R`) | Reverse (`R`) | Reverse (`R`) | Reverse (`R`) | Questionable (`Q`) |

---

## 8. Copy-Ready Backlog Prioritization Decision Record Template

Whenever re-ranking a release or sprint backlog, output this transparent prioritization ledger so stakeholders see the exact math behind the cutline:

```markdown
## Backlog Prioritization Ledger — [Release / Sprint Name]
- **Prioritization Method**: `WSJF (Cost of Delay / Job Size)` + `MoSCoW 60/20/20 Guardrail`
- **Available Sprint / Release Capacity**: `35 Story Points`
  - **Must Have Cap (<= 60%)**: `21 pts`
  - **Should Have Cap (20%)**: `7 pts`
  - **Could Have Buffer (20%)**: `7 pts`

| Rank | ID | Story / Enabler Title | CoS / Type | User Value | Time Crit. | Risk / Opp. | CoD | Size | WSJF | MoSCoW Cutline |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| 1 | `STORY-208` | Webhook Secret Rotation + IDOR Fix | Security | 5 | 8 | 13 | 26 | 2 | **13.00** | **MUST** (Cum: 2/35) |
| 2 | `STORY-104` | Async Multi-Currency CSV Export | Feature | 13 | 8 | 5 | 26 | 3 | **8.67** | **MUST** (Cum: 5/35) |
| 3 | `STORY-401` | Flutter HVAC Checklist Skeleton | Feature | 8 | 5 | 8 | 21 | 3 | **7.00** | **MUST** (Cum: 8/35) |
| 4 | `STORY-312` | Composite Index on OrderLineItem | Tech Debt | 2 | 5 | 13 | 20 | 3 | **6.67** | **MUST** (Cum: 11/35) |
| 5 | `STORY-109` | Saved Filter Presets in Angular | Feature | 5 | 2 | 1 | 8 | 3 | **2.67** | **COULD** (Buffer) |
```

### Anti-Gaming Audit Checklist for Prioritization Sessions
- [ ] **Reference Baseline Anchor Verified**: Every WSJF column (`User Value`, `Time Criticality`, `Risk Reduction`, `Job Size`) contains at least one item scored as `1`.
- [ ] **Evidence-Based Confidence Applied**: Any RICE item lacking direct customer discovery interviews or production telemetry has `Confidence <= 0.50`.
- [ ] **Full-Stack Effort Counted**: `Effort` / `Job Size` includes Django backend, Angular web, Flutter mobile, automated tests, and security/DoD verification—never backend coding time alone.
- [ ] **Must-Have Cap Respected**: Total `Must Have` commitments do not exceed `60%` of net capacity.


