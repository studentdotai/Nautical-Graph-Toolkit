# Agent Operational Rules (`dev/rules/AGENTS.md`)

> **Project-local rules take precedence over this file:** `/dev/rules-local/AGENTS.md`

Guidelines for AI coding agent behavior, Karpathy guardrails, and Scrumban + MemSearch execution in **Nautical Graph Toolkit**.

## 1. Karpathy Behavioral Guidelines (Mandatory)

### 1.1 Think Before Coding
- **Don't assume. Don't hide confusion. Surface tradeoffs.**
- State assumptions explicitly before implementing. If uncertain, ask.
- If multiple interpretations exist, present them—never pick silently.
- If a simpler approach exists, say so and push back when warranted.

### 1.2 Simplicity First
- **Minimum code that solves the problem. Nothing speculative.**
- No features beyond what was asked.
- No abstractions for single-use code.
- No unrequested "flexibility" or "configurability".
- Ask yourself: *"Would a senior engineer say this is overcomplicated?"* If yes, simplify.

### 1.3 Surgical Changes
- **Touch only what you must. Clean up only your own mess.**
- Don't "improve" adjacent code, comments, or formatting.
- Match existing repository style even if you would design it differently.
- Remove imports/variables/functions that YOUR changes made unused, but do not delete pre-existing code unless asked.
- **Test**: Every changed line in `git diff` must trace directly to the user's request.

### 1.4 Goal-Driven Execution
- **Define success criteria. Loop until verified.**
- Transform tasks into verifiable goals (`Write reproducing test -> make it pass -> verify no regressions`).
- For multi-step tasks, state a brief `Step -> verify: check` plan.

## 2. Core Operational Principles

1. **Absolute Paths Only**: Agent tool sessions may reset working directories between calls. Always resolve paths from `Path(__file__).resolve()` in Python and pass explicit paths in tool calls.
2. **Verify Pinned Library APIs**: Consult Context7 MCP or installed domain skills before writing code against pinned dependencies (see `/dev/rules/CLAUDE.md`).
3. **3-Layer Progressive Recall (`L1 -> L2 -> L3`)**: Query `memsearch search` (L1) and `memsearch expand` (L2) before inspecting raw session transcripts (L3 inside forked subagents only).
4. **Code Citations**: Reference code locations using `file_path:line_number`.

## 3. Task Execution Lifecycle (`agile-scrum-kanban` + `MemSearch`)

We do **not** use legacy `dev/todo/` or `dev/tasks/` folders. All planning and execution flow through `/scrumban-docs/specs/` and `.memsearch/`:

1. **Before Implementation (`Recall`)**:
   - Read `/.memsearch/PROJECT.md` for the active Iteration/Sprint Goal and milestones.
   - Check `/scrumban-docs/specs/capabilities/<domain>/spec.md` (especially `## Technical Guardrails & Lessons Learned`).
   - Check `/scrumban-docs/specs/changes/<story-id>/tasks.md` for active story subtasks.
2. **During Implementation (`Apply & Verify`)**:
   - Follow installed skills in `.agents/skills/` and `.claude/skills/` (installed categories: `agent-engineering`, `agile-scrum-kanban`, `software-engineering`, `cybersecurity`).
   - Update tests alongside code (`tdd-and-test-engineering`) and run `pytest` frequently.
3. **After Completion (`Archive & Learn`)**:
   - Verify all tests (`pytest -v`) and linters (`ruff check`) pass.
   - Merge `ADDED/MODIFIED/REMOVED` spec deltas from `/scrumban-docs/specs/changes/<story-id>/specs/` into `/scrumban-docs/specs/capabilities/<domain>/spec.md`.
   - Record any new technical guardrails or bug lessons in `/scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` and `/MEMORY.md`.
   - Move `/scrumban-docs/specs/changes/<story-id>/` to `/scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/`.
