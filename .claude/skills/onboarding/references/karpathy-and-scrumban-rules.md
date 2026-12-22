# Karpathy Behavioral Guardrails & Spec-Driven Scrumban Workflow

## Table of Contents
1. [Andrej Karpathy's 4 Coding Laws (Reducing LLM Coding Mistakes)](#1-andrej-karpathys-4-coding-laws-reducing-llm-coding-mistakes)
2. [Operational Principles for Multi-Harness Coding Agents](#2-operational-principles-for-multi-harness-coding-agents)
3. [Replacing Legacy `todo/` & `tasks/` with `agile-scrum-kanban` + `MemSearch`](#3-replacing-legacy-todo--tasks-with-agile-scrum-kanban--memsearch)
4. [The 4-Stage Task Execution Lifecycle (`Recall -> Plan -> Execute -> Archive`)](#4-the-4-stage-task-execution-lifecycle-recall---plan---execute---archive)
5. [Baking `dev/rules/AGENTS.md`, `CODE_STANDARDS.md` & `WORKFLOW.md`](#5-baking-devrulesagentsmd-code_standardsmd--workflowmd)

---

## 1. Andrej Karpathy's 4 Coding Laws (Reducing LLM Coding Mistakes)

Every onboarded project embeds the four behavioral guardrails from `CLAUDE_Karpathy.md` directly into root `AGENTS.md` and `dev/rules/AGENTS.md`. These rules bias toward caution, architectural clarity, and surgical precision over speculative speed:

### Law 1: Think Before Coding
**Don't assume. Don't hide confusion. Surface tradeoffs.**
- State assumptions explicitly before implementing. If uncertain, ask.
- If multiple valid interpretations exist, present them concisely—never pick silently.
- If a simpler approach exists than what was asked, say so and push back constructively when warranted.
- If requirements or existing code behavior are unclear, stop, name what is confusing, and ask.

### Law 2: Simplicity First
**Minimum code that solves the problem. Nothing speculative.**
- Build zero features beyond what was requested.
- Create zero abstractions, base classes, or generic factories for single-use code.
- Add zero unrequested "flexibility" or "configurability" flags.
- Do not write defensive error handling for impossible internal scenarios.
- **Self-Check**: *"Would a senior staff engineer say this diff is overcomplicated?"* If yes, simplify before presenting.

### Law 3: Surgical Changes
**Touch only what you must. Clean up only your own mess.**
- When editing existing code, do not "improve" adjacent formatting, comments, or unrelated functions.
- Do not refactor working code that isn't part of the current task.
- Match existing repository style, naming, and import conventions even if you would design a greenfield repo differently.
- If you notice unrelated dead code, mention it to the user—do not delete it silently.
- When your changes create orphans (unused imports, variables, or helper functions created by your edit), remove them immediately.
- **The Traceability Test**: Every changed line in `git diff` must trace directly to the user's request or active story task.

### Law 4: Goal-Driven Execution
**Define success criteria. Loop until verified.**
- Transform imperative requests into verifiable goals:
  - *"Add validation"* $\rightarrow$ *"Write failing tests for invalid inputs, then implement validation until tests pass."*
  - *"Fix the bug"* $\rightarrow$ *"Write a test that reproduces the exact bug symptom, then fix the root cause until the test passes."*
  - *"Refactor X"* $\rightarrow$ *"Verify existing test suite passes before and after with zero behavioral regressions."*
- For multi-step tasks, state a concise verification plan:
  ```text
  1. [Step] -> verify: [deterministic check]
  2. [Step] -> verify: [deterministic check]
  3. [Step] -> verify: [deterministic check]
  ```

---

## 2. Operational Principles for Multi-Harness Coding Agents

Combine Karpathy's 4 laws with these repository-level operational rules inside `dev/rules/AGENTS.md`:

1. **Absolute Paths Only in Tool Calls & Runtime Scripts**: Agent shells in Claude Code, Antigravity, and JetBrains Air may reset the working directory between tool invocations. Always resolve paths from `Path(__file__).resolve().parent` in Python or pass explicit workspace-relative/absolute paths in commands.
2. **Real-Time Library Documentation Over Stale Training Data**: When working with pinned or rapidly evolving libraries (e.g., GDAL, GeoPandas, SQLAlchemy 2.0, Pydantic v2, Angular Signals, Riverpod), query Context7 MCP or installed domain skills before writing code.
3. **3-Layer Progressive Memory Recall (`L1 -> L2 -> L3`)**: Never dump raw `.jsonl` session transcripts into the main agent context. Query `memsearch search "<query>"` (L1 snippets), expand relevant chunks via `memsearch expand <chunk_hash>` (L2), and inspect raw transcripts (L3) only inside a forked subagent.
4. **File:Line Code Citations**: When referencing code in explanations or reviews, always cite `path/to/file.py:line_number` (or clickable markdown file links) for instant navigation.

---

## 3. Replacing Legacy `todo/` & `tasks/` with `agile-scrum-kanban` + Loosely Coupled Dual Memory

Do **not** create legacy `dev/todo/TODO.md`, `dev/tasks/TASK_INDEX.md`, or `dev/progress/DAILY_LOG.md` directories. Instead, planning, task tracking, and institutional memory are unified through the **`agile-scrum-kanban`** skills (`product-discovery-and-prd`, `backlog-and-user-stories`, `scrum-sprint-lifecycle`, `kanban-and-scrumban-flow`), **MemSearch** (100% local/offline technical & spec RAG), and optional out-of-band **Honcho** sync (strictly via Hooks, Cron, or User Request):

| Planning / Execution Need | Where It Lives in the Repository | Governing Skill & CLI | Memory Plane Routing (`MemSearch` vs. `Honcho`) |
| :--- | :--- | :--- | :--- |
| **Active Sprint / Iteration Goal & Milestones** | `.memsearch/PROJECT.md` & `scrumban-docs/specs/project-context.md` | `scrum-sprint-lifecycle` & `kanban-and-scrumban-flow` | **Plane 1 (`MemSearch`)**: Maintained locally by `project_review` and indexed for 100% offline startup recall. |
| **Product Requirements & Pre-Mortem Risks** | `scrumban-docs/specs/` (or linked PRD artifacts) | `product-discovery-and-prd` | **Plane 1 (`MemSearch`)** indexes technical touchpoints; **Plane 2 (`Honcho`)** receives JTBD & Non-Goal trade-offs on user request/hook. |
| **Active Story Task Checklist ($\le 1\text{-day}$ subtasks)** | `scrumban-docs/specs/changes/<story-id>/tasks.md` (alongside `proposal.md` YAML frontmatter, `design.md`, and 4-Q `specs/`) | `kanban-and-scrumban-flow` (`scrumban_spec.py propose` / `status`) | **Excluded from `MemSearch`** (read directly by path). **Plane 2 (`Honcho`)** receives distilled intent, CoS, Age, and `🔴 Rework` notes via out-of-band Hooks/Cron. |
| **Permanent Capability Specs & Guardrail Lessons** | `scrumban-docs/specs/capabilities/<domain>/spec.md` & `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` | `kanban-and-scrumban-flow` (`scrumban_spec.py archive`) | **Plane 1 (`MemSearch`)**: Canonical production truth & progressive-disclosure lessons indexed automatically for `<10ms` hybrid recall. |
| **Completed Story Audit Trail** | `scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/` & `.memsearch/.honcho-sync-state.json` | `kanban-and-scrumban-flow` (`sync_scrumban_honcho.py`) | **Excluded from `MemSearch`** (prevents stale RAG hits). **Plane 2 (`Honcho`)** receives completion milestone, Cycle Time, and 1-sentence `learn/` takeaway via Hooks/Cron. |
| **Durable Architectural Invariants & Runbooks** | `MEMORY.md`, `.memsearch/USER.md`, & `.memsearch/memory/YYYY-MM-DD.md` | `memory-systems-advisor` | **Plane 1 (`MemSearch`)**: Self-contained local/offline memory store. |

---

## 4. The 4-Stage Task Execution Lifecycle (`Recall -> Plan -> Execute -> Archive`)

Every onboarded project bakes this 4-stage operational workflow into `dev/rules/AGENTS.md` and `dev/rules/WORKFLOW.md`:

```text
+-----------------------------------------------------------------------------------+
| STAGE 1: RECALL (Before Starting Work — 100% Local / Offline Capable)             |
| • Read .memsearch/PROJECT.md & .memsearch/USER.md (local state & preferences)     |
| • Run `memsearch search "<topic>"` & check scrumban-docs/specs/capabilities/<domain>/      |
| • Run `python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py    |
|   status` to inspect active WIP, Work Item Age, and requirement collisions        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| STAGE 2: PLAN & PROPOSE (When Pulling or Starting a Feature/Story)                |
| • New initiative? Frame JTBD & Lean PRD via `product-discovery-and-prd`           |
| • Slice into INVEST stories & 4-Quadrant Gherkin ACs via `backlog-and-user-stories`|
| • Scaffold `scrumban-docs/specs/changes/<story-id>/` via `scrumban_spec.py propose`        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| STAGE 3: EXECUTE & VERIFY (During Coding)                                         |
| • Follow Karpathy's 4 Laws (Think First, Simplicity, Surgical Diffs, Goal Loop)   |
| • Execute sequential checkboxes (`- [ ] -> - [x]`) in `changes/<story-id>/tasks.md`|
| • Write failing tests first (`tdd-and-test-engineering`) & run fast unit suite    |
| • Run `scrumban_spec.py verify-gate <story-id>` + Advisor OWASP/Spec audit        |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| STAGE 4: ARCHIVE & LEARN (Upon Story Completion)                                  |
| • Run `scrumban_spec.py archive <story-id>` to merge `ADDED/MODIFIED/REMOVED`     |
|   deltas into `capabilities/<dom>/spec.md`, copy `learn/*.md`, move to `archive/`,|
|   and queue `.memsearch/.honcho-sync-state.json`                                  |
| • Re-index local truth: `memsearch index ./MEMORY.md ./.memsearch/memory          |
|   ./dev/rules ./scrumban-docs/specs/capabilities`                                          |
| • Out-of-Band Honcho Sync (Hook/Cron/Manual only, fail-open offline):             |
|   `python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py`|
+-----------------------------------------------------------------------------------+
```

---

## 5. Baking `dev/rules/AGENTS.md`, `CODE_STANDARDS.md` & `WORKFLOW.md`

When customizing `dev/rules/` for the target repository:
1. **`dev/rules/AGENTS.md`**:
   - Embeds Karpathy's 4 Coding Laws verbatim at the top.
   - Defines path handling (`pathlib.Path` absolute resolution), library verification rules, and the 4-Stage Task Execution Lifecycle above.
   - Lists the installed skills in `.agents/skills/` and `.claude/skills/` and when the agent must activate them.
2. **`dev/rules/CODE_STANDARDS.md`**:
   - Tailored to the detected languages (e.g., Python PEP 8 / Ruff, TypeScript / Angular Signals, Dart / Flutter, Rust, Go).
   - Specifies import grouping (`stdlib` $\rightarrow$ `third-party` $\rightarrow$ `local`), naming conventions, docstring format, specific exception handling, and OWASP security rules (never commit secrets, parameterize queries, enforce tenant isolation).
3. **`dev/rules/WORKFLOW.md`**:
   - Documents exact environment setup commands, the daily Scrumban + MemSearch routine, fast unit test vs. slow integration test commands, coverage reporting, linting/formatting commands, and git branching/PR conventions.
