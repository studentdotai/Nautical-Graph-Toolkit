# Project Specification Context & Scrumban Flow Charter (`project-context.md`)

## 1. Project & Stack Summary
- **Project**: Nautical Graph Toolkit (v0.1.0)
- **Primary Stack**: Python 3.10+ (Geospatial Python (GDAL/GeoPandas))
- **Architecture Reference**: See `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Code & Security Standards**: See `/dev/rules/CODE_STANDARDS.md`

### Active Stack Overlays (Modular DoR/DoD & Auditor Rules)
Load **only** the overlays below during PRD authoring, card scaffolding, and fresh-auditor reviews (add project-local overrides under `scrumban-docs/specs/stack-overlays/`):
- **Python & CLI**: `.agents/skills/secure-coding-python/references/scrumban-overlay.md`

## 2. Spec-Driven Kanban Delta Architecture & Loosely Coupled Memory
This repository uses the **`agile-scrum-kanban`** Living Specification Ledger paired with **MemSearch** (100% local/offline RAG) and **Honcho** (out-of-band strategic/ToM sync via Hooks, Cron, or User Request):
- **`scrumban-docs/specs/capabilities/<domain>/spec.md`** *(Indexed by MemSearch)*: Permanent production truth, 4-Quadrant Gherkin scenarios, and the `## Technical Guardrails & Lessons Learned` index table (linking to detailed notes in `learn/<issue>.md`).
- **`scrumban-docs/specs/changes/<story-id>/`** *(Excluded from MemSearch; read directly)*: Active Kanban card WIP sandbox (`proposal.md` with YAML state frontmatter, `design.md`, `tasks.md` with `<= 1-day` checkboxes, and `ADDED/MODIFIED/REMOVED` delta `specs/`).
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
