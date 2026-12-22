# Getting Started with /dev

## 1. Environment

Follow `/dev/rules-local/WORKFLOW.md` (Conda + uv, GDAL 3.10.3, optional PostGIS), then check agent tooling:

```bash
python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --detect
```

If something is missing, ask Claude to run the `dev-env-setup` skill (wraps onboarding in `preserve` mode).

## 2. Your First Card

```
/scrumban:status                 # see the board
/scrumban:propose my-first-card  # scaffolds scrumban-docs/specs/changes/my-first-card/
/scrumban:dev my-first-card      # TDD implementation, audit gate, stops at human review
/scrumban:ship my-first-card     # after you approve: verify and archive into capabilities/
```

For larger initiatives start with `/agile:discover` -> `/agile:prd` -> `/agile:backlog` -> `/agile:stories`.

## 3. Daily Routine

- Start: `/scrumban:status`, read `.memsearch/PROJECT.md`, `memsearch search "<module>"`.
- Work: follow the card's `tasks.md`; run `pytest` and `ruff check` often.
- Finish: review, `/scrumban:ship` (records the changelog entry). Lessons go to `capabilities/<domain>/learn/` and `MEMORY.md`.

## 4. Directory Overview

| Path | Purpose |
|---|---|
| `dev/rules-local/` | Project-owned rules (win on conflict) |
| `dev/rules/` | Generated rules, refreshed by onboarding |
| `scrumban-docs/specs/` | Cards, living specs, archive, WIP caps |
| `.memsearch/`, `MEMORY.md` | Recall and durable memory |
| `.claude/skills/` | Project and Agent-Skills-VN skills (`notebook-convert` backs `/vn:nb-*`) |

## 5. Scenarios

- **New idea**: `/agile:discover`, or `/scrumban:propose <id>` if already small.
- **Blocked**: note it in the card, `/scrumban:status` shows aging; swarm via `/agile:standup`.
- **Rework after review**: `/scrumban:rework <id>`.
- **Find old work**: `memsearch search "<topic>"`, `scrumban-docs/specs/archive/`, `documentation/project/changelog.md`.
- **Notebook edits**: `/vn:nb-convert --source-dir documentation/notebooks --notebook-name "<pattern>"`, edit and test in `documentation/notebooks/dev/`, then `/vn:nb-sync --source-dir documentation/notebooks` (see `/dev/rules-local/NOTEBOOK_STANDARDS.md`).

## 6. Reading Order

1. `dev/rules/AGENTS.md`, `dev/rules/WORKFLOW.md`
2. `dev/rules-local/CLAUDE.md`, `AGENTS.md`, `CODE_STANDARDS.md`
3. `dev/QUICK_REFERENCE.md` as the cheat sheet
