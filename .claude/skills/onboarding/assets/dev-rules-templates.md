# Deep Project Rules Templates (`dev/rules/*.md`)

Use these four structural templates when generating or refining `dev/rules/CLAUDE.md`, `dev/rules/AGENTS.md`, `dev/rules/CODE_STANDARDS.md`, and `dev/rules/WORKFLOW.md`. Always populate every section with concrete data extracted from `README.md`, manifest files, and `.memsearch/memory/REPO_MAP.md`.

---

## 1. `dev/rules/CLAUDE.md` Template (Baked Project Knowledge — `WHAT`)

```markdown
# Project Technical Guide (`dev/rules/CLAUDE.md`)

Comprehensive project-specific technical knowledge for AI coding agents working in **<Project Name>**.

## File Purpose & Navigation
This file defines **WHAT** this repository builds, its architecture layers, pinned dependencies, and domain invariants:
- **For behavioral guidelines and operational procedures (`HOW/WHEN`)**: See `/dev/rules/AGENTS.md`
- **For coding conventions and security standards**: See `/dev/rules/CODE_STANDARDS.md`
- **For build, test, and Scrumban task workflows**: See `/dev/rules/WORKFLOW.md`
- **For AST file-by-file symbol skeletons**: See `/.memsearch/memory/REPO_MAP.md`

## Project Identity
- **Product Name**: <Project Name>
- **Version**: <Version>
- **Purpose**: <Synthesized summary from README.md>
- **License**: <License>
- **Runtime & Language Requirements**: <Runtime constraints>

## Core Architecture
<Layer-by-layer breakdown synthesized from README.md and .memsearch/memory/REPO_MAP.md, listing each package directory and its primary classes/modules.>

## Key Dependencies & Versions
### Critical Pinned Constraints
<Exact version pins (==) and system/Conda requirements that must not be upgraded blindly.>

### Core Stack Libraries
<Grouped dependencies from pyproject.toml / package.json / pubspec.yaml / Cargo.toml.>

## Domain Knowledge & Invariants
<Domain-specific concepts, units, coordinate systems, multi-tenant scoping rules, or critical configuration flags.>

## Data Locations & File Patterns
- **Source Code Root**: `<source_dirs>`
- **Living Specifications & Active Story Sandboxes**: `scrumban-docs/specs/capabilities/`, `scrumban-docs/specs/changes/`
- **AST Structural Map**: `.memsearch/memory/REPO_MAP.md`
- **Test Suites**: `<test_dirs>`

## Testing Structure
- **Fast Unit Tests**: `<unit_test_dir_and_command>` (mocked external dependencies, fast execution)
- **Integration / E2E Tests**: `<integ_test_dir_and_command>` (full pipeline validation)

## Cross-References
- **Agent Operational Rules**: `/dev/rules/AGENTS.md`
- **Code Standards**: `/dev/rules/CODE_STANDARDS.md`
- **Development Workflow**: `/dev/rules/WORKFLOW.md`
- **Spec-Driven Scrumban Context**: `/scrumban-docs/specs/project-context.md`
- **Durable Memory**: `/MEMORY.md` and `/.memsearch/PROJECT.md`
```

---

## 2. `dev/rules/AGENTS.md` Template (Agent Operational Rules — `HOW/WHEN`)

```markdown
# Agent Operational Rules (`dev/rules/AGENTS.md`)

Behavioral guidelines, Karpathy coding guardrails, and collaboration workflows for AI agents in **<Project Name>**.

## 1. Karpathy Behavioral Guidelines (Mandatory)

### 1.1 Think Before Coding
- State assumptions explicitly before writing code. If uncertain, ask.
- If multiple interpretations exist, surface them—never pick silently.
- If a simpler approach exists, propose it and push back on unnecessary complexity.

### 1.2 Simplicity First
- Write the minimum code required to solve the stated problem.
- Zero speculative abstractions, unused base classes, or unrequested configurability.
- Ask: *"Would a senior engineer say this is overcomplicated?"* If yes, simplify.

### 1.3 Surgical Changes
- Touch only the files and lines required by the active request or story task.
- Do not reformat or refactor adjacent working code.
- Clean up only imports, variables, or helpers orphaned by your own changes.

### 1.4 Goal-Driven Execution
- Transform every task into a deterministic verification loop (`Write reproducing test -> implement -> verify`).
- State a brief `Step -> verify: check` plan before multi-step edits.

## 2. Core Operational Principles
1. **Absolute Paths Only**: Resolve paths from `Path(__file__).resolve()` in code and use explicit paths in tool calls.
2. **Documentation-First for Pinned Libraries**: Verify APIs for pinned dependencies before coding.
3. **3-Layer Progressive Memory Recall (`L1 -> L2 -> L3`)**: Query `memsearch search` (L1) and `memsearch expand` (L2) before reading raw transcripts (L3 in forked subagents only).
4. **Code Citations**: Reference code locations as `path/to/file:line_number`.

## 3. Task Execution Workflow (`agile-scrum-kanban` + `MemSearch`)
1. **Before Implementation**:
   - Read `/.memsearch/PROJECT.md` for the active Iteration/Sprint Goal.
   - Check `/scrumban-docs/specs/capabilities/<domain>/spec.md` (especially `## Technical Guardrails & Lessons Learned`).
   - Inspect `/scrumban-docs/specs/changes/<story-id>/tasks.md` for the active story checklist.
2. **During Implementation**:
   - Execute sequential $\le 1\text{-day}$ subtasks in `scrumban-docs/specs/changes/<story-id>/tasks.md`.
   - Write/update unit tests alongside code (`tdd-and-test-engineering`) and run fast unit tests frequently.
3. **After Completion**:
   - Verify all unit/integration tests and linters pass.
   - Merge `ADDED/MODIFIED/REMOVED` spec deltas into `/scrumban-docs/specs/capabilities/<domain>/spec.md`.
   - Record any new bug/rework guardrails in `/scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` and `/MEMORY.md`.
   - Move `/scrumban-docs/specs/changes/<story-id>/` to `/scrumban-docs/specs/archive/YYYY-MM-DD-<story-id>/`.
```

---

## 3. `dev/rules/CODE_STANDARDS.md` Template

```markdown
# Code Standards (`dev/rules/CODE_STANDARDS.md`)

Coding conventions, typing, error handling, and security standards for **<Project Name>**.

## 1. Import Organization & Formatting
- Group imports at the top of the file in standard order: (1) Standard library, (2) Third-party packages, (3) Local project imports, separated by a blank line.
- Avoid function-level imports unless required to break circular dependencies.

## 2. Naming & Typing Conventions
- **Modules & Files**: Follow existing repository conventions (`snake_case.py` for Python, `kebab-case.ts` for Angular/TS, `snake_case.dart` for Flutter/Dart).
- **Classes & Types**: `PascalCase`.
- **Functions, Methods & Variables**: `snake_case` (Python/Rust/Dart) or `camelCase` (TypeScript/JavaScript).
- **Constants**: `UPPER_SNAKE_CASE`.
- **Type Annotations**: Require explicit type hints on all public function signatures, return values, and DTOs.

## 3. Documentation & Comments
- Explain **WHY** (rationale, invariants, non-obvious tradeoffs), never **WHAT** obvious syntax does.
- Document public classes and functions with clear docstrings including arguments, return types, and raised exceptions.

## 4. Error Handling & Logging
- Raise specific, actionable exceptions (`ValueError`, `FileNotFoundError`, `ConnectionError`, domain exceptions) rather than bare `Exception`.
- Use structured module-level loggers (`logging.getLogger(__name__)`) instead of bare `print()` statements in library code.

## 5. Security Invariants
- Never hardcode credentials, API keys, or tokens; load from environment variables (`.env` gitignored).
- Parameterize all database queries (never interpolate raw SQL strings).
- Enforce authentication, RBAC, and tenant isolation on all data access paths.
```

---

## 4. `dev/rules/WORKFLOW.md` Template

```markdown
# Development Workflow (`dev/rules/WORKFLOW.md`)

Environment setup, Scrumban + MemSearch execution cycle, testing tiers, and git workflow for **<Project Name>**.

## 1. Environment Setup
```bash
<install_commands>
```

## 2. Daily Scrumban + Loosely Coupled Dual-Memory Execution Cycle
1. **Start of Session (`Recall` — 100% Local / Offline)**:
   - Inspect `/.memsearch/PROJECT.md` and `/.memsearch/USER.md` for current Iteration Goal and developer preferences.
   - Check active story sandboxes and WIP limits:
     ```bash
     python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status
     ```
   - Query `memsearch search "<feature or module>"` to recall architectural guardrails from `scrumban-docs/specs/capabilities/`.
2. **Starting a New Feature or Story (`Propose`)**:
   - Frame new initiatives with `product-discovery-and-prd` and slice into INVEST stories with `backlog-and-user-stories`.
   - Scaffold `/scrumban-docs/specs/changes/<story-id>/` (`proposal.md`, `design.md`, `tasks.md`, and 4-Quadrant Gherkin `specs/`):
     ```bash
     python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py propose <story-id> --capability <domain>
     ```
3. **Development & TDD Loop (`Apply & Verify`)**:
   - Implement sequential items in `/scrumban-docs/specs/changes/<story-id>/tasks.md`.
   - Run fast unit tests, linters, and spec gate checks after each subtask:
     ```bash
     <unit_test_command>
     <lint_command>
     python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py verify-gate <story-id>
     ```
4. **Completing & Archiving Work (`Archive & Learn` + Out-of-Band `Honcho` Sync)**:
   - Run the full verification suite (`<full_test_command>`).
   - Document any non-obvious pitfalls in `/scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` and `/MEMORY.md`.
   - Deterministically merge `ADDED/MODIFIED/REMOVED` requirements into `capabilities/<domain>/spec.md`, move the change folder to `archive/`, and queue `.memsearch/.honcho-sync-state.json`:
     ```bash
     python .agents/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py archive <story-id>
     ```
   - Refresh AST RepoMap and local MemSearch index (excluding `changes/` and `archive/`):
     ```bash
     python .agents/skills/onboarding/scripts/onboard_project.py --target-root . --mode refresh-knowledge
     COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch index ./MEMORY.md ./.memsearch/memory ./dev/rules ./dev/rules-local ./scrumban-docs/specs/capabilities -c "$COLL"
     ```
   - When triggered by a Hook, Cron, or explicit User Request, sync distilled WIP and archived outcomes to Honcho (fail-open offline):
     ```bash
     COLL="$(python .agents/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && python .agents/skills/kanban-and-scrumban-flow/scripts/sync_scrumban_honcho.py --trigger manual --session-id "$COLL"
     ```
```
