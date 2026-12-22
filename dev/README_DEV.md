# /dev - Development Hub

Rules, notebook tooling and legacy templates for agentic development. Task planning moved to Scrumban; the old `todo/`, `tasks/` and `progress/` folders are retired.

## Directory Structure

```
/dev/
├── README_DEV.md          # This file
├── GETTING_STARTED.md     # Onboarding walkthrough
├── QUICK_REFERENCE.md     # One-page cheat sheet
├── MANIFEST.md            # File listing
├── rules/                 # Generated rules (refreshed by onboarding): AGENTS, CLAUDE, CODE_STANDARDS, WORKFLOW
├── rules-local/           # Project-owned rules (win on conflict): AGENTS, CLAUDE, CODE_STANDARDS,
│                          #   DOCUMENTATION, NAMING_CONVENTION, NOTEBOOK_STANDARDS, WORKFLOW

/scrumban-docs/specs/      # Task tracking (replaces dev/todo, dev/tasks, dev/progress)
├── changes/<story-id>/    # Active cards: proposal, tasks.md, spec deltas
├── capabilities/<domain>/ # Living specs + learn/ notes
├── archive/               # Shipped cards
├── project-context.md
└── scrumban.json          # WIP caps

/.memsearch/PROJECT.md     # Iteration goal, milestones
/MEMORY.md                 # Durable lessons
.claude/skills/            # Project + Agent-Skills-VN skills (notebook-convert backs /vn:nb-*)
```

## First-Time Setup

1. Environment: see `/dev/rules-local/WORKFLOW.md` (Conda + uv, GDAL 3.10.3).
2. Agent tooling: `python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --detect`, then `--mode preserve` if anything is missing. The `dev-env-setup` skill wraps this.

## Daily Workflow

| Step | Command |
|---|---|
| See the board | `/scrumban:status` |
| Create a card | `/scrumban:propose <id>` |
| Implement (TDD, audit gate) | `/scrumban:dev <id>` |
| Rework after review | `/scrumban:rework <id>` |
| Verify and archive | `/scrumban:ship <id>` |
| Rank backlog / plan sprint | `/agile:backlog`, `/agile:plan` |
| Changelog entry | automatic: `/scrumban:ship` writes the interim record; `sprint-close` generates `CHANGELOG.md` |
| Notebooks | `/vn:nb-list`, `/vn:nb-check`, `/vn:nb-convert`, `/vn:nb-sync`, `/vn:nb-cleanup`, always with `--source-dir documentation/notebooks` |

Full cycle and recall steps: `/dev/rules/WORKFLOW.md`.

## Where to Look

- What's next / active? `/scrumban:status`, `/.memsearch/PROJECT.md`
- Spec for a domain? `/scrumban-docs/specs/capabilities/<domain>/spec.md`
- Past decisions? `memsearch search "<topic>"` (see `/dev/rules/WORKFLOW.md`)
- Rules? `/dev/rules-local/` first, then `/dev/rules/`
