# Daily Scrum, Burndown Drift Diagnosis, Sprint Review & Blameless Retrospectives

## Table of Contents
1. [Walk-the-Board Daily Scrum Protocol (Right-to-Left)](#1-walk-the-board-daily-scrum-protocol-right-to-left)
2. [Automated Daily Scrum Synthesis from Git & Ticket State](#2-automated-daily-scrum-synthesis-from-git--ticket-state)
3. [Diagnosing Sprint Burndown & Burnup Drift Patterns](#3-diagnosing-sprint-burndown--burnup-drift-patterns)
4. [High-Signal Sprint Review Agenda & Stakeholder Demo Script](#4-high-signal-sprint-review-agenda--stakeholder-demo-script)
5. [Blameless Sprint Retrospective Formats & Action Item Governance](#5-blameless-sprint-retrospective-formats--action-item-governance)

---

## 1. Walk-the-Board Daily Scrum Protocol (Right-to-Left)

The traditional three-question round-robin (*"What did I do yesterday? What will I do today? Any blockers?"*) degenerates into individual status theatre where engineers tune out until their turn and nobody notices that 6 PRs have been sitting unreviewed for 3 days.

**Always Walk the Board Right-to-Left** (closest to `Done` first), focusing strictly on advancing the **Sprint Goal**:

```mermaid
flowchart RL
    C1["1. QA / Staging Verification\n'What needs a 10-min check to reach Done today?'"] --> C2["2. In Code Review (PR Open)\n'Which PRs have been waiting >4h and who will review right after standup?'"]
    C2 --> C3["3. In Progress (Active Coding)\n'Is any active story aging >2 days or blocked on an API/UX question?'"]
    C3 --> C4["4. Ready (Sprint Backlog)\n'Only pull new work after 1-3 are unblocked and WIP is below cap!'"]
```

### Daily Scrum Facilitation Rules (15-Minute Timebox)
1. **Read the Sprint Goal First (30 seconds)**: Anchor the team on the single outcome and days remaining (e.g., *"Day 6 of 10: We have 4 days left to deliver async multi-currency CSV export"*).
2. **Inspect Aging & Blocked Items First**: Highlight any subtask or PR sitting in the same column for $> 24\text{ hours}$.
3. **Park Deep Technical Debates ("16th-Minute Huddle")**: Whenever two engineers start debugging a Django query or Angular hydration bug during standup, call **"Park it for the 16th minute"** so only the relevant subset stays after the 15-minute mark.

---

## 2. Automated Daily Scrum Synthesis from Git & Ticket State

When an AI agent or Tech Lead synthesizes a Daily Scrum summary from repository activity (`git log --since="24 hours ago"`, open PRs, CI status, and ticket movement), use this high-signal structure:

```markdown
## Daily Scrum Flow Brief — Sprint [N] (Day [D] of [Total])
**Sprint Goal**: [Outcome statement] | **Goal Confidence**: `On Track` | `At Risk` | `Off Track`

### 1. Right-to-Left Board Flow Snapshot
- **Completed Since Yesterday (`Done`)**:
  - `[STORY-208]` Webhook Secret Rotation merged & verified in staging (`PR #412`).
- **Awaiting Review / QA Bottlenecks (`Review / Testing`)**:
  - `[STORY-104 / SUB-2]` Django Celery S3 export endpoint (`PR #418`, open 18h — **Needs reviewer: `@eng1`**).
- **Active Work in Progress (`In Progress`)**:
  - `[STORY-104 / SUB-3]` Angular polling toast (`@eng3`, Day 2 of 2, on track).
  - `[STORY-401 / SUB-1]` Flutter HVAC checklist screen (`@eng5`, Day 1 of 2, on track).

### 2. Impediments & 16th-Minute Huddles
- **[BLOCKER]** `[STORY-105]` blocked on staging S3 bucket CORS policy for presigned downloads -> **Action**: `@eng1` + `@devops` pairing at 09:45 right after standup.
```

---

## 3. Diagnosing Sprint Burndown & Burnup Drift Patterns

Inspect the Sprint Burndown (remaining effort) and Burnup (completed value vs. total scope line) at Day 3, Day 5, and Day 8:

| Burndown Pattern | Visual Shape | Root Cause | Concrete Intervention |
| :--- | :--- | :--- | :--- |
| **1. Ideal Stair-Step** | Steady diagonal steps down starting Day 2–3 | Stories are small ($\le 3$ pts) and team swarms to finish items continuously. | Maintain rhythm; pull 1 stretch item only on Day 8–9 if capacity remains. |
| **2. The Flatline + Day 9 Cliff** | Horizontal line Days 1–8, vertical drop on Day 9–10 | Every engineer started a separate 5–8 pt story on Day 1; PRs pile up unmerged until the final 24 hours. | Enforce strict WIP cap ($N_{\text{devs}} - 1$); require subtasks $\le 1\text{ day}$; forbid starting a 2nd story while a PR is unreviewed. |
| **3. The Ascending Mountain** | Line climbs higher mid-sprint than Day 1 start | Scope creep added mid-sprint, or under-refined stories exploded into unplanned subtasks after coding started. | Use a **Sprint Burnup Chart** to separate *completed velocity* from *scope changes*; enforce DoR Gate 4 & 7 before future sprints; swap out equal points when urgent work enters. |
| **4. Early Drop + Late Plateau** | Fast drop Days 1–4, then flatlines at 15% remaining | Easy tasks finished first while an architectural Elephant or flaky E2E test blocks the final P0 story. | Swarm the two most senior engineers onto the remaining blocker by Day 6; descope non-goal P1 polish early. |

---

## 4. High-Signal Sprint Review Agenda & Stakeholder Demo Script

The **Sprint Review** is a working collaborative inspection of the product increment with stakeholders—**not** a passive slide presentation or a ceremonial sign-off gate.

### 45-Minute Sprint Review Agenda (for a 2-Week Sprint)

| Time | Segment | Facilitator & Rules |
| :---: | :--- | :--- |
| **00–05m** | **Sprint Goal & Outcome Scorecard** | Product Owner states the Sprint Goal, whether it was achieved (`Met / Partially Met`), and explains any scope trade-offs made during the sprint. |
| **05–25m** | **Live Persona-Driven Product Demo** | Engineers demo **working software in staging/production** framed as user journeys (*"Watch how Alice, a Finance Admin at AcmeCorp, reconciles 10,000 orders in 8 seconds"*), never raw Postman calls unless it is a pure webhook/API product. |
| **25–35m** | **Telemetry & Previous Release Impact** | Inspect real adoption, latency, and error metrics from features shipped in Sprint $N-1$ and $N-2$ against PRD targets. |
| **35–45m** | **Backlog Adaptation & Next Sprint Preview** | Capture stakeholder feedback directly as candidate opportunities/stories, re-rank WSJF priorities if market context shifted, and preview the proposed Sprint $N+1$ Goal. |

---

## 5. Blameless Sprint Retrospective Formats & Action Item Governance

Every Sprint Retrospective operates under Norm Kerth's **Prime Directive** and modern **Blameless Post-Mortem** principles:
> *"When a failure, bug, or sprint miss occurs, never ask **'Who made the mistake?'** Always ask **'Which system, guardrail, DoR/DoD check, or automated test allowed this mistake to happen—and how do we upgrade the system?'**"*

### Rotating Retrospective Formats (Avoid Retro Fatigue)

Rotate formats every 2–3 sprints so the team surfaces different dimensions of friction:

| Format Name | Best Used When... | Prompt Quadrants |
| :--- | :--- | :--- |
| **1. Start / Stop / Continue** | Fast, action-focused baseline sprint | - **Start**: New practice to experiment with next sprint<br>- **Stop**: Friction/ceremony wasting time without value<br>- **Continue**: Recent habit that worked well |
| **2. 4 Ls (Liked, Learned, Lacked, Longed For)** | After a complex architectural or discovery-heavy sprint | Captures both technical learnings and missing tooling/documentation. |
| **3. Sailboat (Wind, Anchor, Iceberg, Island)** | Mid-quarter check-in or ahead of a major launch | - **Island**: Release Goal<br>- **Wind**: What accelerated us<br>- **Anchors**: What slowed cycle time<br>- **Icebergs**: Upcoming Tigers/Elephants |
| **4. 5 Whys Root-Cause Retro** | After a production incident, missed Sprint Goal, or escaped P0 bug | Trace the timeline from symptom $\rightarrow$ proximate cause $\rightarrow$ missing CI/DoR/DoD guardrail. |

### The Iron Law of Retrospective Action Items

A retrospective that generates 8 vague wishes changes nothing. Enforce the **Max 2 Owned Experiments Rule**:

1. Dot-vote to select the **top 1 or 2 root causes** from the retro board.
2. Write each action item as a **Falsifiable Hypothesis & Concrete Task**:
   $$\text{If we } [\text{concrete change in workflow/CI/DoR}], \text{ then } [\text{measurable metric}] \text{ will improve from } [X] \text{ to } [Y] \text{ within } [1\text{–}2\text{ sprints}].$$
3. Assign a **single named owner** (never *"The Team"*), create a tracked ticket (`RETRO-NN`), and place it at the top of the **Sprint $N+1$ Backlog** inside the 20% Tech Debt / Process Improvement allocation.

| Bad Retro Action Item (Rejected) | Good Retro Action Item (Approved & Tracked) |
| :--- | :--- |
| "Team should review PRs faster and write better tests." | **`[RETRO-24]`** (`@eng2`, Due Sprint 25 Day 2): Configure GitHub CODEOWNERS + Slack webhook reminder at 13:00 daily for any PR open $> 4\text{ hours}$ to reduce median PR pickup time from `19h` to `< 4h`. |

---

## 6. Worked 5-Whys Blameless Post-Mortem Template (For Escaped Defects or Missed Goals)

When a P0/P1 production defect escapes or a Sprint Goal fails, run this structured **15-minute 5-Whys Trace** inside the Sprint Retrospective:

```markdown
### Blameless 5-Whys Root-Cause Analysis — [Incident / Sprint Miss Title]
- **Date & Sprint**: Sprint 24 (`2026-10-30`)
- **Observable Impact**: Flutter field technicians on app version `v2.4.1` experienced a blank crash screen when opening jobs with `status="ON_HOLD_PARTS"`.
- **5-Whys Causal Chain**:
  1. **Why did the Flutter screen crash?** Because `JobStatus.fromJson()` threw an unhandled `ArgumentError` on unknown enum value `"ON_HOLD_PARTS"`.
  2. **Why did the backend return `"ON_HOLD_PARTS"` to `v2.4.1` clients?** Because `STORY-112` added `"ON_HOLD_PARTS"` to the Django `JobStatus` TextChoices enum and returned it immediately in `/api/v1/jobs/`.
  3. **Why wasn't the Flutter deserialization crash caught before release?** Because `freezed`/`json_serializable` in the Flutter DTO lacked an `@JsonEnum(alwaysCreate: true)` + `unknownEnumValue: JobStatus.unknown` fallback.
  4. **Why did Code Review and CI allow an enum without `unknownEnumValue`?** Because our Flutter linter rules and DoD checklist did not verify backward-compatible enum fallbacks on API response models.
  5. **Why was cross-version API compatibility missing from our workflow?** Because our Three Amigos DoR contract check only looked at the *latest* Flutter branch (`v2.5.0-dev`), not the `N-1` deployed App Store binary (`v2.4.1`).
- **Systemic Preventive Action (`[RETRO-25]`)**:
  - **Owner**: `@eng5` (Flutter Lead) + `@eng1` (Django Lead) | **Due**: Sprint 25 Day 3
  - **Action**: Add a custom `custom_lint` rule + unit test asserting every API response enum in `packages/api_client/` declares `unknownEnumValue`, and add "N-1 Mobile Client Compatibility" to DoR Gate 4.
```

---

## 7. Copy-Ready Sprint Review & Retrospective Summary Artifact

Publish this single-page summary at the close of every Sprint so stakeholders and team members have an auditable record of outcomes, metrics, and continuous improvement:

```markdown
# Sprint [N] Closure Report — [Team / Product Name]

## 1. Sprint Goal Outcome
- **Committed Sprint Goal**: [Exact Sprint Goal statement]
- **Final Status**: `ACHIEVED` | `PARTIALLY ACHIEVED` | `MISSED`
- **Outcome Telemetry Snapshot**:
  - Primary Leading Metric: `[Metric Name]` moved from `[Baseline]` to `[Current]` (Target: `[Target]`)
  - Guardrail Health: p95 Latency = `290ms` (< `400ms` cap) | Error Rate = `0.04%` (< `0.5%` cap)

## 2. Velocity & Predictability Scorecard
- **Planned Capacity**: `31.5 Net Days` | **Committed Points**: `35 pts` (`8 stories`)
- **Completed (`100% DoD Done`)**: `35 pts` (`8 stories`) — **Say/Do Ratio**: `100%`
- **Carryover / Incomplete**: `0 pts`

## 3. Retrospective Experiments for Sprint [N+1]
| Ticket ID | Hypothesis & Concrete System Change | Owner | Verification Metric |
| :--- | :--- | :--- | :--- |
| `RETRO-24` | Adding a 13:00 daily Slack PR digest + WIP cap of 3 on `Code Review` will cut median PR wait time from `19h` to `< 4h`. | `@eng2` | GitHub PR cycle time p50 |
| `RETRO-25` | Enforcing `unknownEnumValue` in Flutter DTO lints will eliminate mobile enum deserialization crashes (`0` crashes in Sentry). | `@eng5` | Sentry mobile crash count |
```

### Retrospective Psychological Safety Checklist
- [ ] **Prime Directive Read Aloud**: Facilitator opens by reminding the team that the investigation targets *systemic process, tooling, and DoR/DoD gaps*—never individual blame.
- [ ] **Silent Individual Writing First**: Team members write sticky notes silently for 4 minutes before any group discussion to prevent anchoring by senior voices.
- [ ] **Previous Sprint Retro Actions Audited First**: Spend the first 3 minutes checking whether Sprint $N-1$'s `RETRO` tickets were completed and whether their target metric improved.
- [ ] **Max 2 Action Items Selected**: Dot-vote and convert the top 1–2 items into concrete `RETRO-NN` backlog tickets with a single named owner and a Sprint $N+1$ due date.


