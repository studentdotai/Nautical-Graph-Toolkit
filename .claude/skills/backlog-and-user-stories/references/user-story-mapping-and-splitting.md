# 2D User Story Mapping & Vertical Story-Splitting Patterns

## Table of Contents
1. [Jeff Patton's 2D User Story Mapping Architecture](#1-jeff-pattons-2d-user-story-mapping-architecture)
2. [Walking Skeleton vs. MVP vs. Release Slices](#2-walking-skeleton-vs-mvp-vs-release-slices)
3. [Why Horizontal Slicing Fails vs. Vertical Cake Slicing](#3-why-horizontal-slicing-fails-vs-vertical-cake-slicing)
4. [The 9 Humanizing Work Story-Splitting Patterns (With Full-Stack Examples)](#4-the-9-humanizing-work-story-splitting-patterns-with-full-stack-examples)
5. [Story Splitting Decision Tree](#5-story-splitting-decision-tree)
6. [Worked Example: Decomposing a Field Service Inspection Epic](#6-worked-example-decomposing-a-field-service-inspection-epic)

---

## 1. Jeff Patton's 2D User Story Mapping Architecture

A traditional flat backlog strips away workflow sequence and makes it impossible to spot missing steps or over-engineered features. A **2D User Story Map** arranges work along two axes:

- **Horizontal Axis (User Journey Narrative — Left to Right)**:
  - **Backbone Activities**: Coarse-grained user goals ordered chronologically (`Arrange -> Inspect -> Sign Off -> Invoice`).
  - **Walking Tasks (Steps)**: Specific user steps beneath each activity.
- **Vertical Axis (Priority & Sophistication — Top to Bottom)**:
  - Stories higher on the board are mandatory to test the architecture and solve the core job; stories lower on the board add polish, scale, and secondary edge cases.

```mermaid
flowchart TD
    subgraph Backbone ["Horizontal Axis: Chronological User Journey (Backbone)"]
        direction LR
        A1["Activity 1: Prepare Site Visit"] --> A2["Activity 2: Execute Inspection"] --> A3["Activity 3: Capture Sign-Off"] --> A4["Activity 4: Sync & Certify"]
    end

    subgraph Slice0 ["Release Slice 0: Walking Skeleton (End-to-End Connectivity in 1 Sprint)"]
        S0_1["View assigned job details in Flutter"] --- S0_2["Check pass/fail on 5 static items"] --- S0_3["Type customer name confirmation"] --- S0_4["POST JSON to Django & view in Angular"]
    end

    subgraph Slice1 ["Release Slice 1: P0 Field MVP (Launch-Ready Value)"]
        S1_1["Cache job + site history in local Drift DB"] --- S1_2["Attach compressed photos + barcode scan"] --- S1_3["On-glass finger signature capture"] --- S1_4["Offline outbox auto-sync + PDF certificate"]
    end

    Backbone --> Slice0 --> Slice1
```

---

## 2. Walking Skeleton vs. MVP vs. Release Slices

| Slice Tier | Primary Objective | Scope Rule across Django / Angular / Flutter |
| :--- | :--- | :--- |
| **Walking Skeleton (Slice 0)** | De-risk integration, authentication, deployment pipelines, and data flow across all layers as early as Day 3–5 of Sprint 1. | Touch Django model + API, Angular web view, and Flutter mobile screen with the **simplest possible hardcoded/happy-path rule**. Not shipped to external users, or behind a feature flag. |
| **MVP / P0 Slice (Slice 1)** | Deliver the minimum end-to-end functionality required for early adopters to achieve the JTBD outcome safely. | Includes RBAC security, tenant isolation, primary error recovery, and baseline performance guardrails. |
| **Fast-Follow Slices (Slice 2+)** | Expand reach, automate manual workarounds, and add power-user ergonomics based on telemetry from Slice 1. | Each slice remains independently deployable and measurable. |

---

## 3. Why Horizontal Slicing Fails vs. Vertical Cake Slicing

A multi-layered application (PostgreSQL $\rightarrow$ Django ORM/Service $\rightarrow$ DRF/Ninja API $\rightarrow$ Angular Signal Store / Flutter Riverpod $\rightarrow$ UI Component) resembles a multi-layer cake.

| Dimension | Horizontal Slicing (Anti-Pattern) | Vertical Slicing (Mandatory Standard) |
| :--- | :--- | :--- |
| **Ticket Breakdown** | - `TICKET-1`: Create Django models & migrations<br>- `TICKET-2`: Build DRF serializer & viewset<br>- `TICKET-3`: Build Angular service & component | - `STORY-1`: Create & view basic single-item inspection (DB + API + UI)<br>- `STORY-2`: Add photo attachment upload (DB + S3 + API + UI)<br>- `STORY-3`: Add offline queue sync (Drift + API idempotency + UI banner) |
| **Sprint Review Result if 1 Ticket Slips** | **0% usable software.** Backend waits on frontend; integration contract mismatches discovered on the last day of the sprint. | **66% working, shippable software.** Stakeholders can test and use `STORY-1` and `STORY-2` immediately in staging/production. |
| **Bottleneck Impact** | Specializes queues and creates handoff blockers. | Enables swarming and immediate end-to-end automated testing. |

---

## 4. The 9 Humanizing Work Story-Splitting Patterns (With Full-Stack Examples)

When a story is too large to fit into **1–3 days of engineering work**, walk down these 9 patterns in order:

### Pattern 1: Workflow Steps
If a user story describes a multi-stage process from beginning to end, split it into thin end-to-end steps—often starting with the **first step and last step** (skipping middle enrichment steps initially).
- **Oversized Story**: *"As a Tenant Admin, I want to upload a CSV of 500 employees, map custom columns, preview validation warnings, and send invite emails."*
- **Vertical Split**:
  1. Upload CSV following a fixed canonical template and create `User` records immediately.
  2. Add pre-commit validation preview screen showing row-level errors before insert.
  3. Add interactive drag-and-drop column header mapper for non-standard CSVs.
  4. Trigger async Celery welcome emails with rate-limited batching.

### Pattern 2: Business Rule Variations
When a single action behaves differently depending on domain rules, split by rule family.
- **Oversized Story**: *"As a Checkout Customer, I want promotional discounts applied to my cart."*
- **Vertical Split**:
  1. Apply flat percentage-off coupon code (`SAVE10`) to entire cart subtotal.
  2. Enforce minimum order value and expiration date window on coupons.
  3. Support category-specific and "Buy 2 Get 1 Free" line-item rules.

### Pattern 3: Major Effort vs. Minor Effort
Often supporting the first integration takes 80% of the plumbing, while adding the 2nd and 3rd takes 20%.
- **Oversized Story**: *"As a User, I want to sign in with Google, Microsoft Entra ID, or Apple SSO."*
- **Vertical Split**:
  1. Implement OIDC authentication flow + account linking in Django/Angular/Flutter for **Google Workspace**.
  2. Add **Microsoft Entra ID** provider configuration.
  3. Add **Sign in with Apple** for iOS App Store parity.

### Pattern 4: Simple / Complex
Find the simplest core version of the story that works without optional parameters, then add complexity in follow-up stories.
- **Oversized Story**: *"As a Dispatcher, I want to search technicians by skill certification, real-time GPS distance, shift availability, and overtime cap."*
- **Vertical Split**:
  1. Filter technicians by required skill certification and active shift status.
  2. Rank matching technicians by PostGIS distance from job site.
  3. Exclude or badge technicians approaching weekly 40-hour overtime threshold.

### Pattern 5: Variations in Data
Split by the complexity or structure of data inputs/outputs.
- **Oversized Story**: *"As a Clinician, I want to export patient encounter summaries in PDF, HL7 FHIR JSON, and CSV."*
- **Vertical Split**:
  1. Export structured FHIR R4 JSON bundle.
  2. Generate downloadable printable PDF summary via WeasyPrint.
  3. Export tabular cohort summary CSV.

### Pattern 6: Data Entry / UI Methods
Build the story with the simplest standard HTML/Flutter input control first; split out rich interactive UI widgets into a second story.
- **Oversized Story**: *"As a Project Manager, I want to reschedule task dependencies on an interactive Gantt timeline with drag-and-drop and auto-cascade."*
- **Vertical Split**:
  1. Edit task start/due dates and predecessor ID via standard Angular modal form with backend cascade calculation.
  2. Add interactive drag-and-drop timeline bar resizing on the Gantt canvas.

### Pattern 7: Defer System Qualities (Performance, Scale, Offline)
Deliver correctness at small scale first, then layer on caching, streaming, or offline sync.
- **Oversized Story**: *"As a Field Tech, I want to complete multi-room inspections with full offline sync and conflict resolution."*
- **Vertical Split**:
  1. Complete and submit inspection while online against Django API.
  2. Cache assigned inspections locally in Flutter Drift SQLite for offline read/edit and auto-submit when connectivity returns.
  3. Add field-level conflict resolution UI when two technicians edit the same asset offline.

### Pattern 8: Operations (CRUD / Lifecycle)
Never accept the word **"Manage"** in a user story title. Split `Manage X` into distinct lifecycle operations:
1. **Create + Read** (View list & create new item)
2. **Update** (Edit existing item)
3. **Archive / Soft-Delete** (Deactivate with confirmation & audit log)

### Pattern 9: Break Out a Timeboxed Spike
Only when the team cannot estimate a story after trying Patterns 1–8 due to an unknown technical constraint:
- Create a **Timeboxed Spike (max 4–8 hours)** with a binary question and expected output artifact (e.g., benchmark report or proof-of-concept PR), followed by the estimated implementation story.

---

## 5. Story Splitting Decision Tree

```mermaid
flowchart TD
    Start["Story > 3 Dev-Days (or > 5 Points)?"] --> Q1{"Does it describe 'Manage X'?"}
    Q1 -- Yes --> P8["Split by Pattern 8: Operations (Create/Read vs Update vs Archive)"]
    Q1 -- No --> Q2{"Does it span multiple workflow stages?"}
    Q2 -- Yes --> P1["Split by Pattern 1: Workflow Steps (Thin end-to-end flow first)"]
    Q2 -- No --> Q3{"Are there multiple business rules or data types?"}
    Q3 -- Yes --> P25["Split by Pattern 2 (Business Rules) or Pattern 5 (Data Variations)"]
    Q3 -- No --> Q4{"Is a rich UI or high-scale NFR driving the size?"}
    Q4 -- Yes --> P67["Split by Pattern 6 (Simple UI first) or Pattern 7 (Scale/Offline second)"]
    Q4 -- No --> P9["Pattern 9: Timebox a 4-hour Technical Spike to remove uncertainty"]
```

---

## 6. Worked Example: Decomposing a Field Service Inspection Epic

| Original Epic | Bad Horizontal Split (Rejected) | Good Vertical Split (Approved) |
| :--- | :--- | :--- |
| **EPIC-40**: Digital HVAC Inspection & Customer Sign-Off | - `T-1`: Create `Inspection` & `ChecklistItem` Django models<br>- `T-2`: Build DRF `/inspections/` endpoints<br>- `T-3`: Build Flutter checklist screen<br>- `T-4`: Build Angular supervisor dashboard | - **`STORY-401` (Walking Skeleton)**: Tech submits pass/fail on a 5-item HVAC checklist online in Flutter; Supervisor sees status in Angular.<br>- **`STORY-402` (Data Variation)**: Tech attaches up to 5 compressed site photos per failed checklist item (Flutter camera $\rightarrow$ Django S3 presigned upload $\rightarrow$ Angular viewer).<br>- **`STORY-403` (Workflow Step)**: Customer signs on-glass in Flutter to lock inspection and generate immutable PDF certificate.<br>- **`STORY-404` (System Quality)**: Offline outbox queue in Flutter Drift SQLite syncs completed inspections automatically when cellular signal returns. |
