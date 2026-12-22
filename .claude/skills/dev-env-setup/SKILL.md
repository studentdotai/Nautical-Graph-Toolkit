---
name: dev-env-setup
description: Verify and initialize the project's agent development environment (Scrumban ledger, MemSearch, rules, skills) by wrapping the onboarding script. Use when a new developer joins, after cloning, when /scrumban commands or memsearch fail, or when asked to 'setup dev environment', 'initialize dev', or 'reset dev environment'.
allowed-tools: [Bash, Read, AskUserQuestion]
---

# Dev Environment Setup

Thin controller over `.claude/skills/onboarding/scripts/onboard_project.py`. The old personal-state setup (`dev/todo/`, `dev/tasks/`, `dev/progress/`, `/dev:session-*`) is retired; task tracking lives in `scrumban-docs/specs/`. Python/GDAL/PostGIS installation is out of scope: see `environment-setup`, `postgis-setup` and `/dev/rules-local/WORKFLOW.md`.

## Procedure

1. **Detect** (read-only):
   ```bash
   python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --detect
   python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --verify
   ```
2. **Choose a mode** from the result (ask the user before anything but `fresh` on a clean clone):

   | Situation | Mode | Effect |
   |---|---|---|
   | Nothing installed | `fresh` | Creates rules, ledger, memory, skills |
   | Existing setup, keep local work | `preserve` (default) | Adds what is missing, keeps `dev/rules-local/`, `MEMORY.md`, cards |
   | Rules/knowledge outdated | `refresh-knowledge` | Rebuilds REPO_MAP and generated rules only |
   | Broken, start over | `backup` | Archives current state, then fresh install |

3. **Preview, then apply**:
   ```bash
   python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --mode preserve --dry-run
   python .claude/skills/onboarding/scripts/onboard_project.py --target-root . --mode preserve
   ```
4. **Verify**:
   ```bash
   python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py status
   COLL="$(python .claude/skills/memory-systems-advisor/scripts/configure_memory.py --collection)" && memsearch search "S-57" -c "$COLL"
   ```
   Expect: board prints without errors, `scrumban-docs/specs/scrumban.json` exists, `dev/rules/` and `dev/rules-local/` present, memsearch returns results (or an empty index that `memsearch index` can fill).

## Troubleshooting

- **`scrumban_spec.py` not found**: skills not installed; run `preserve` mode.
- **memsearch collection missing**: rerun the index command in `CLAUDE.md` Quick Commands.
- **Legacy `dev/todo`, `dev/tasks`, `dev/progress` present**: personal and gitignored; migrate anything still wanted into cards with `/scrumban:propose`, then delete. Do not recreate them.
- **Rules overwritten fear**: onboarding never edits `dev/rules-local/`; generated `dev/rules/` is refreshed.

## Does Not

Install system packages, commit anything, or touch application code.

## Related

- `/scrumban:status`, `/scrumban:propose`, `/scrumban:dev`, `/scrumban:ship`
- `onboarding`, `kanban-and-scrumban-flow`, `memory-systems-advisor`, `environment-setup`, `notebook-convert` (`/vn:nb-*`)
- `/dev/README_DEV.md`, `/dev/GETTING_STARTED.md`, `/dev/QUICK_REFERENCE.md`
