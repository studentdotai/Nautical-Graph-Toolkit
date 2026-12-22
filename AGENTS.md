# AGENTS.md

Standing operational instructions and behavioral guardrails for AI coding agents (Google Antigravity, JetBrains Air / Junie, Claude Code, OpenAI Codex) working in **Nautical Graph Toolkit**.

## 1. Navigation & Knowledge Hierarchy

- **Project Architecture & Stack (`WHAT`)**: Read `/dev/rules/CLAUDE.md` and `/.memsearch/memory/REPO_MAP.md`
- **Detailed Operational Rules (`HOW/WHEN`)**: Read `/dev/rules/AGENTS.md`
- **Coding & Security Conventions**: Read `/dev/rules/CODE_STANDARDS.md`
- **Build, Test & Scrumban Workflows**: Read `/dev/rules/WORKFLOW.md`
- **Living Specs & Active Story Tasks (`Scrumban`)**: Read `/scrumban-docs/specs/project-context.md`, `/.memsearch/PROJECT.md`, and `/scrumban-docs/specs/changes/`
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
  3. **Execute**: Implement sequential `<= 1-day` tasks in `changes/<story-id>/tasks.md` using strict TDD (`tdd-and-test-engineering`) and verify exit gates via `scrumban_spec.py verify-gate <story-id>`.
  4. **Archive & Learn**: Run `scrumban_spec.py archive <story-id>` to merge `ADDED/MODIFIED/REMOVED` deltas + `learn/*.md` into `/scrumban-docs/specs/capabilities/<domain>/` and queue `.memsearch/.honcho-sync-state.json` for out-of-band Honcho sync (`sync_scrumban_honcho.py` via Hooks/Cron/User Request).

<!-- agent-skills-vn:local-rules:start (managed by onboarding; edit dev/rules-local/ instead) -->
## Project-Local Rules (`/dev/rules-local/`)

Owned by this project; onboarding never edits them. Where they conflict with `/dev/rules/`, they win.
- `/dev/rules-local/AGENTS.md`: Agent Rules for Nautical Graph Toolkit
- `/dev/rules-local/CLAUDE.md`: Claude Code Project Guide
- `/dev/rules-local/CODE_STANDARDS.md`: Code Standards
- `/dev/rules-local/DOCUMENTATION.md`: Documentation Map & Management Guide
- `/dev/rules-local/NAMING_CONVENTION.md`: Naming Convention Guide - Vector Nautical & Nautical-Graph-Toolkit
- `/dev/rules-local/NOTEBOOK_STANDARDS.md`: Notebook Standards
- `/dev/rules-local/WORKFLOW.md`: Development Workflow
<!-- agent-skills-vn:local-rules:end -->
