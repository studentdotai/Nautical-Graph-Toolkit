# Root Entrypoints & Spec Context Templates (`CLAUDE.md`, `AGENTS.md`, `scrumban-docs/specs/project-context.md`)

Use these copy-ready blueprints when generating or refining the root instruction files and the Spec-Driven Scrumban charter during project onboarding. Keep root `CLAUDE.md` and `AGENTS.md` under 80 lines each.

---

## 1. Root `CLAUDE.md` Template (Anthropic Claude Code Entrypoint)

```markdown
# CLAUDE.md

Guidance for Claude Code when working with code in this repository.
**Complete baked project documentation lives in `/dev/rules/` and living specifications in `/scrumban-docs/specs/`.**

## Quick Reference

- **Project Knowledge (WHAT)**: `/dev/rules/CLAUDE.md` — Architecture layers, pinned dependencies, domain concepts
- **Agent Guidelines (HOW/WHEN)**: `/dev/rules/AGENTS.md` — Karpathy 4 coding laws, MemSearch recall, skill routing
- **Code Standards**: `/dev/rules/CODE_STANDARDS.md` — Conventions, typing, imports, error handling, security
- **Workflows & Tests**: `/dev/rules/WORKFLOW.md` — Setup, Scrumban + MemSearch execution cycle, test tiers
- **Living Specs & Active Tasks**: `/scrumban-docs/specs/project-context.md`, `/scrumban-docs/specs/capabilities/`, `/scrumban-docs/specs/changes/`
- **Memory & AST RepoMap**: `/MEMORY.md`, `/.memsearch/PROJECT.md`, `/.memsearch/memory/REPO_MAP.md`
- **Installed Skills**: `.claude/skills/` and `.agents/skills/`

## Essential Context

- **Project**: <Project Name & Version> — <1-sentence purpose from README.md>
- **Stack**: <Primary languages, frameworks, and runtime versions>
- **Critical Pinned Dependencies**: <Exact pinned packages or runtime constraints>
- **License**: <Project License>

## Behavioral Guardrails (Karpathy 4 Laws)

1. **Think Before Coding**: State assumptions explicitly. Surface tradeoffs. If uncertain, ask—never pick silently.
2. **Simplicity First**: Minimum code that solves the problem. Zero speculative abstractions or unrequested flexibility.
3. **Surgical Changes**: Touch only what you must. Clean up only your own orphans. Every diff line must trace to the request.
4. **Goal-Driven Execution**: Define verifiable success criteria (`Step -> verify: check`) and loop until verified.

## Quick Commands

```bash
# Environment / Dependency Setup
<install_command>

# Fast Unit Tests vs. Integration Tests
<unit_test_command>
<integration_test_command>

# Lint & Format
<lint_command>

# Refresh AST RepoMap & Local MemSearch Index (100% Offline Capable)
python .agents/skills/onboarding/scripts/onboard_project.py --target-root . --mode refresh-knowledge
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"

# Spec-Driven Scrumban Board Status & Out-of-Band Honcho Sync
python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status
COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual --session-id "$COLL"
```
```

---

## 2. Root `AGENTS.md` Template (Google Antigravity & JetBrains Air Entrypoint)

```markdown
# AGENTS.md

Standing operational instructions and behavioral guardrails for AI coding agents (Google Antigravity, JetBrains Air / Junie, Claude Code, OpenAI Codex) working in this repository.

## 1. Navigation & Knowledge Hierarchy

- **Project Architecture & Stack (`WHAT`)**: Read `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Detailed Operational Rules (`HOW/WHEN`)**: Read `/dev/rules/AGENTS.md`
- **Coding & Security Conventions**: Read `/dev/rules/CODE_STANDARDS.md`
- **Build, Test & Git Workflows**: Read `/dev/rules/WORKFLOW.md`
- **Planning & Active Story Tasks (`Scrumban`)**: Read `/scrumban-docs/specs/project-context.md`, `/.memsearch/PROJECT.md`, and `/scrumban-docs/specs/changes/`
- **Canonical Memory**: Read `/MEMORY.md` and query via `memsearch search "<query>" -c <collection>` (`configure_memory.py --collection` prints it)

## 2. Behavioral Guidelines (Karpathy 4 Laws)

1. **Think Before Coding**: Do not assume or hide confusion. State assumptions explicitly, present multiple interpretations when ambiguity exists, and push back if a simpler approach exists.
2. **Simplicity First**: Write the minimum code required to solve the stated problem. No speculative abstractions for single-use code, no unrequested configurability, and no impossible-scenario error handling.
3. **Surgical Changes**: Touch only the files and lines required by the task. Match existing style, do not refactor unrelated adjacent code, and clean up only imports/helpers orphaned by your own edits.
4. **Goal-Driven Execution**: Convert every task into verifiable goals (`Write reproducing test -> implement fix -> verify suite green`).

## 3. Task Execution Loop (`agile-scrum-kanban` + Loosely Coupled Dual Memory)

- **Do NOT create ad-hoc `todo/` or `tasks/` folders.** All planning and task execution flow through `/scrumban-docs/specs/` and `.memsearch/`:
  1. **Recall (Local / Offline)**: Check `/.memsearch/PROJECT.md` and `/.memsearch/USER.md`, inspect `/scrumban-docs/specs/capabilities/<domain>/spec.md` (`## Technical Guardrails & Lessons Learned`), and run `python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status`.
  2. **Propose / Plan**: Use `product-discovery-and-prd`, `backlog-and-user-stories`, and `scrumban_spec.py propose <story-id> --capability <domain>` to scaffold `/scrumban-docs/specs/changes/<story-id>/`.
  3. **Execute**: Implement sequential $\le 1\text{-day}$ tasks in `changes/<story-id>/tasks.md` using strict TDD (`tdd-and-test-engineering`) and verify exit gates via `scrumban_spec.py verify-gate <story-id>`.
  4. **Archive & Learn**: Run `scrumban_spec.py archive <story-id>` to merge `ADDED/MODIFIED/REMOVED` deltas + `learn/*.md` into `/scrumban-docs/specs/capabilities/<domain>/` and queue `.memsearch/.honcho-sync-state.json` for out-of-band Honcho sync (`sync_scrumban_honcho.py` via Hooks/Cron/User Request).
```

---

## 3. `scrumban-docs/specs/project-context.md` Template (Scrumban & Living Spec Charter)

```markdown
# Project Specification Context & Scrumban Flow Charter (`project-context.md`)

## 1. Project & Stack Summary
- **Project**: <Project Name>
- **Primary Stack**: <Detected Stack & Frameworks>
- **Architecture Reference**: See `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Code & Security Standards**: See `/dev/rules/CODE_STANDARDS.md`

## 2. Spec-Driven Kanban Delta Architecture & Loosely Coupled Memory
This repository uses the **`agile-scrum-kanban`** Living Specification Ledger paired with **MemSearch** (always-on local/offline RAG) and **Honcho** (out-of-band strategic/ToM sync via Hooks, Cron, or User Request):
- **`scrumban-docs/specs/capabilities/<domain>/spec.md`** *(Indexed by MemSearch)*: Permanent production truth, 4-Quadrant Gherkin scenarios, and the `## Technical Guardrails & Lessons Learned` index table (linking to deep notes in `learn/<issue>.md`).
- **`scrumban-docs/specs/changes/<story-id>/`** *(Excluded from MemSearch; read directly)*: Active Kanban card WIP sandbox (`proposal.md` with YAML state frontmatter, `design.md`, `tasks.md` with $\le 1\text{-day}$ checkboxes, and `ADDED/MODIFIED/REMOVED` delta `specs/`).
- **`scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/`** *(Excluded from MemSearch; queued for Honcho)*: Immutable historical archive of completed story sandboxes.

## 3. Team Kanban / Scrumban WIP Policy & CLI Commands
- **Active Iteration Goal**: Tracked in `/.memsearch/PROJECT.md`.
- **Board WIP Limits**:
  - `Ready Queue (Spec Sandbox Scaffolded)`: **Max 8 cards** (Replenishment trigger when `<= 3 cards`)
  - `1. Development Loop (Coding <-> Agent OWASP/Spec Audit + Done)`: **Max 5 cards**
  - `2. Human Code Review (Doing + Done | 🔴 Rework In-Place)`: **Max 3 cards**
  - `3. Verification / QA (Doing + Done)`: **Max 3 cards**
  - `Expedite Lane`: **Max 1 card across entire board**
- **Deterministic Spec & Memory CLI**:
  - `python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status | propose | verify-gate | archive`
  - `python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual | cron | hook-archive`
```
