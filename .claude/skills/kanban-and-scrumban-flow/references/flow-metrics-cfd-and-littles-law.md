# Flow Metrics, Little's Law, CFD Diagnostics & Monte Carlo Forecasting

## Table of Contents
1. [The 5 Core Kanban Flow Metrics & Formulas](#1-the-5-core-kanban-flow-metrics--formulas)
2. [Little's Law: Mathematical Proof, Assumptions & Practical Levers](#2-littles-law-mathematical-proof-assumptions--practical-levers)
3. [Flow Efficiency Calculation & Value Stream Mapping](#3-flow-efficiency-calculation--value-stream-mapping)
4. [Cumulative Flow Diagram (CFD) Anatomy & Bottleneck Diagnosis](#4-cumulative-flow-diagram-cfd-anatomy--bottleneck-diagnosis)
5. [Cycle Time Scatterplots & Service Level Expectations (SLEs)](#5-cycle-time-scatterplots--service-level-expectations-sles)
6. [Probabilistic Delivery Forecasting with Monte Carlo Simulation](#6-probabilistic-delivery-forecasting-with-monte-carlo-simulation)

---

## 1. The 5 Core Kanban Flow Metrics & Formulas

Kanban replaces subjective story-point guessing with empirical time and rate measurements:

| Metric | Symbol | Exact Formula / Boundary Definition | Operational Purpose |
| :--- | :---: | :--- | :--- |
| **1. Cycle Time** | $CT$ | $T_{\text{Production Done}} - T_{\text{Dev Doing Start}} + 1\text{ day}$ | Measures internal engineering execution speed from commitment to live delivery. |
| **2. Lead Time (Customer)** | $LT$ | $T_{\text{Production Done}} - T_{\text{Ready Queue Entry}} + 1\text{ day}$ | Measures total responsiveness experienced by stakeholders from request commitment to delivery. |
| **3. Work In Progress** | $\text{WIP}$ | Count of all active items between `Dev: Doing` and `Verification: Done` | Primary control lever governing Cycle Time and multitasking overhead. |
| **4. Throughput** | $TH$ | $\frac{\text{Count of Items Reaching Done}}{\text{Elapsed Time Window (Days or Weeks)}}$ | Empirical delivery rate used for Monte Carlo release forecasting. |
| **5. Work Item Age** | $\text{Age}$ | $T_{\text{Today}} - T_{\text{Dev Doing Start}} + 1\text{ day}$ (for still-open items) | Real-time leading indicator used in Daily Standup to rescue aging tickets before they breach SLE. |

---

## 2. Little's Law: Mathematical Proof, Assumptions & Practical Levers

Originally proved by John D.C. Little (1961) in queuing theory and adapted to software flow by Donald Reinertsen and Daniel Vacanti:

$$\text{Average Cycle Time } (\overline{CT}) = \frac{\text{Average Work In Progress } (\overline{\text{WIP}})}{\text{Average Throughput } (\overline{TH})}$$

### Worked Example: Cutting Cycle Time by Controlling WIP

Suppose a full-stack team completes an average of **$\overline{TH} = 2.0\text{ stories/day}$** (`10 stories/week`), but allows engineers to keep **$\overline{\text{WIP}} = 16\text{ stories}$** open across `Dev`, `Review`, and `QA`:

$$\overline{CT}_{\text{before}} = \frac{16\text{ stories}}{2.0\text{ stories/day}} = \mathbf{8.0\text{ business days}}$$

If the team enforces per-column WIP limits that cap average active WIP at **$\overline{\text{WIP}} = 6\text{ stories}$** (without reducing throughput—in fact, throughput usually rises due to lower context switching):

$$\overline{CT}_{\text{after}} = \frac{6\text{ stories}}{2.0\text{ stories/day}} = \mathbf{3.0\text{ business days}} \quad (\mathbf{-62.5\%\text{ faster delivery}})$$

### The 5 Conservation Assumptions Required for Little's Law Validity
Little's Law holds strictly only when the system is stable:
1. **Average Arrival Rate $=$ Average Departure Rate (Throughput)** over the measurement window.
2. **Every item that enters the system eventually exits as `Done`** (no silent abandonment inside `In Progress`—cancelled items must be explicitly removed).
3. **WIP is neither growing nor shrinking unboundedly** over the window.
4. **Average Work Item Age is neither growing nor shrinking** (no forgotten "zombie cards" sitting in a corner for 60 days).
5. **Consistent Units**: If $CT$ is measured in **days** and $\text{WIP}$ in **stories**, then $TH$ MUST be measured in **stories per day**.

---

## 3. Flow Efficiency Calculation & Value Stream Mapping

Most teams try to speed up delivery by telling engineers to "code faster" (increasing touch speed), ignoring that tickets spend **70%–85% of their total Cycle Time waiting untouched in queues**.

$$\text{Flow Efficiency } (FE) = \frac{\sum T_{\text{Active Touch (Doing)}}}{\sum T_{\text{Active Touch (Doing)}} + \sum T_{\text{Queue Wait (Buffer / Blocked)}}} \times 100\%$$

### Worked Ticket Value Stream Audit (`STORY-104`)

| Stage | Sub-Column Type | Elapsed Hours | Classification |
| :--- | :--- | :---: | :--- |
| `Dev: Doing` (Django + Angular coding) | Active Touch | `14h` | **Value-Add Touch** |
| `Dev: Done` (Waiting for peer PR pickup) | Buffer Queue | `22h` | **Wait Waste** |
| `Code Review: Doing` (PR inspection + fixes) | Active Touch | `3h` | **Value-Add Touch** |
| `Code Review: Done` (Waiting for staging deploy batch) | Buffer Queue | `9h` | **Wait Waste** |
| `Verification: Doing` (E2E & exploratory check) | Active Touch | `3h` | **Value-Add Touch** |
| **Total Across Lifecycle** | — | **`51h` Total** (`20h` Touch / `31h` Wait) | **$\text{Flow Efficiency} = \frac{20}{51} = \mathbf{39.2\%}$** |

> **Benchmark**:
> - **$< 15\%$**: Severe handoff silos, excessive WIP, or slow PR/QA queues.
> - **$25\%\text{–}40\%$**: Healthy agile flow.
> - **$> 45\%$**: Elite continuous flow with automated CI/CD and immediate swarming.

---

## 4. Cumulative Flow Diagram (CFD) Anatomy & Bottleneck Diagnosis

A **Cumulative Flow Diagram (CFD)** plots cumulative item counts over time across stacked colored bands corresponding to each board column from top (`Ready`) to bottom (`Done`).

```
Cumulative
  Items ^
     50 |                  /  [Band 1: Ready Queue]
     40 |             /   /   [Band 2: Development]   <-- Vertical height = Current WIP
     30 |        /   /   /    [Band 3: Code Review]   <-- Horizontal width = Avg Cycle Time
     20 |   /   /   /   /     [Band 4: Verification]
     10 |  /   /   /   /      [Band 5: Done]          <-- Slope of bottom line = Throughput
      0 +------------------------------------------> Time (Days)
```

### Reading the 3 Geometry Properties of Any CFD
1. **Vertical Distance Between Any Two Lines at Day $t$** $=$ Exact **Work In Progress ($\text{WIP}$)** inside those stages on Day $t$.
2. **Horizontal Distance Between the Top Entry Line and Bottom Exit Line** $=$ Approximate **Average Cycle Time ($\overline{CT}$)** for items finishing on that date.
3. **Slope of the Bottom (`Done`) Line** ($\Delta \text{Items} / \Delta \text{Days}$) $=$ **Average Throughput ($\overline{TH}$)**.

### Diagnostic Table: 5 Classic CFD Pathologies

| Pathology Name | What You See on the CFD | Root Cause | Concrete Action |
| :--- | :--- | :--- | :--- |
| **1. The Alligator Jaw** | Top line (`Dev Entry`) climbs at $45^\circ$ while bottom line (`Done`) climbs at $15^\circ$; middle bands balloon vertically. | Team is starting work much faster than it finishes; WIP caps are missing or violated. | Freeze new starts immediately; lower `Dev` WIP limit; swarm on `Review` and `Verification`. |
| **2. The Bulging Middle Band** | One specific band (e.g., `Code Review`) widens while the band below it (`Verification`) thins out to near zero. | Upstream stage is starving downstream because `Code Review` is a bottleneck. | Institute a 2-hour PR review SLA and have developers clear `Code Review` before morning coding. |
| **3. S-Curve / Staircases on `Done`** | `Done` line is completely flat for 8–9 days, then jumps up in a vertical cliff every second Friday. | Team is batching merges, QA testing, or deployments at the end of the sprint. | Deploy every merged PR to staging automatically and verify stories daily as they finish. |
| **4. Flatlining Band (Zero Slope)** | Both top and bottom lines go completely horizontal for 2+ days. | Systemic blocker (e.g., CI pipeline broken, staging DB corrupted, or team pulled into unrecorded crisis). | Trigger immediate Swarm/Expedite on CI/staging infrastructure. |
| **5. Downward Dip in a Band** | A cumulative line suddenly drops downward. | Cards were moved backward across columns or deleted instead of being flagged blocked in place. | Never move cards backward on the board; keep them in the current column with a **Blocked/Rework** badge so CFD math stays monotonic. |

---

## 5. Cycle Time Scatterplots & Service Level Expectations (SLEs)

Plot every completed ticket with **Completion Date on the X-axis** and **Cycle Time (Days) on the Y-axis**, then draw horizontal percentile lines:

- **50th Percentile (Median)**: Half of all tickets finish faster than this line (e.g., `2.5 days`).
- **85th Percentile (Standard SLE Target)**: 85 out of 100 tickets finish at or below this line (e.g., `5.0 days`). Use this for **all customer and sprint predictability commitments**.
- **95th Percentile (High-Safety Boundary)**: Used for **Fixed Delivery Date** regulatory commitments (e.g., `8.0 days`).

---

## 6. Probabilistic Delivery Forecasting with Monte Carlo Simulation

Never forecast a multi-week epic by dividing `Total Story Points / Single Average Velocity` (the **"Flaw of Averages"** gives at best a 50% coin-flip chance of hitting the date). Instead, run a **Throughput-Based Monte Carlo Simulation**:

### How Throughput Monte Carlo Works ("When Will All 32 Stories Finish?")
1. Take the team's historical daily or weekly **Throughput array** over the last 6–10 weeks:
   $$\text{Weekly Throughput History} = [7, 9, 6, 8, 10, 5, 8, 9]\text{ stories/week}$$
2. For each simulation trial ($k = 1 \dots 10,000$):
   - Randomly sample weekly throughput values with replacement until cumulative completed stories $\ge 32$ (plus an explicit split/scope-growth multiplier, e.g., $1.15\times \rightarrow 37\text{ stories}$).
   - Record how many weeks Trial $k$ required.
3. Sort all $10,000$ trial durations and read the percentile distribution:

| Confidence Percentile | Simulated Completion Duration (`37` Adjusted Stories) | Target Calendar Date | Recommended Stakeholder Usage |
| :---: | :---: | :---: | :--- |
| **50% (Coin Flip)** | $4.5\text{ weeks}$ | `Nov 28` | Internal stretch target only—**never promise externally**. |
| **85% (Standard SLE)** | **$5.5\text{ weeks}$** | **`Dec 05`** | **Standard roadmap & stakeholder commitment date.** |
| **95% (High-Safety)** | **$6.5\text{ weeks}$** | **`Dec 12`** | **External contract / marketing launch / Fixed Date commitment.** |

### Copy-Ready Python Snippet for Throughput Monte Carlo Forecasting

Run this zero-dependency Python snippet whenever stakeholders ask *"When will this backlog of $N$ stories finish?"* or *"How many stories can we finish in the next $W$ weeks?"*:

```python
import random
from statistics import median


def forecast_delivery(
    weekly_throughput_history: list[int],
    remaining_stories: int,
    scope_growth_factor: float = 1.15,
    trials: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Run a Throughput Monte Carlo simulation for backlog completion."""
    rng = random.Random(seed)
    target_items = round(remaining_stories * scope_growth_factor)
    weeks_needed: list[float] = []

    for _ in range(trials):
        completed = 0
        weeks = 0.0
        while completed < target_items:
            sample = rng.choice(weekly_throughput_history)
            if sample <= 0:
                weeks += 1.0
                continue
            if completed + sample >= target_items:
                weeks += (target_items - completed) / sample
                completed = target_items
            else:
                completed += sample
                weeks += 1.0
        weeks_needed.append(weeks)

    weeks_needed.sort()
    return {
        "target_adjusted_stories": float(target_items),
        "p50_weeks": round(median(weeks_needed), 2),
        "p85_weeks": round(weeks_needed[int(0.85 * trials)], 2),
        "p95_weeks": round(weeks_needed[int(0.95 * trials)], 2),
    }


if __name__ == "__main__":
    history = [7, 9, 6, 8, 10, 5, 8, 9]
    print(forecast_delivery(history, remaining_stories=32))
```

---

## 7. Work Item Age Escalation Matrix (Real-Time Standup Control)

Because **Cycle Time** is a lagging metric (known only after a ticket reaches `Done`), use **Work Item Age** as your daily leading control chart during the Right-to-Left board walk:

| Work Item Age vs. 85th-Percentile SLE (`5.0 Days`) | Traffic Light Zone | Mandatory Daily Standup Intervention |
| :--- | :---: | :--- |
| **$\text{Age} \le 2.5\text{ Days}$ ($\le 50\%$ SLE)** | **Green Zone** | Normal flow; no intervention required. |
| **$2.5\text{ Days} < \text{Age} \le 3.5\text{ Days}$ ($50\%\text{–}70\%$ SLE)** | **Amber Zone** | Inspect first in standup; prioritize PR review and remove any minor handoff waits today. |
| **$3.5\text{ Days} < \text{Age} \le 5.0\text{ Days}$ ($70\%\text{–}100\%$ SLE)** | **Red Zone** | Immediate **Swarm / Pairing**: assign a second engineer to help finish remaining subtasks or split non-critical scope into a follow-up card. |
| **$\text{Age} > 5.0\text{ Days}$ ($> 100\%$ SLE Breached)** | **Critical Breach** | Escalate to Tech Lead & PO; log root cause for the bi-weekly Flow Retrospective so the systemic bottleneck is fixed. |

