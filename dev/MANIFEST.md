# /dev Manifest

## Active

| Path | Purpose |
|---|---|
| `README_DEV.md` | Hub overview and workflow table |
| `GETTING_STARTED.md` | Onboarding walkthrough |
| `QUICK_REFERENCE.md` | Command and location cheat sheet |
| `MANIFEST.md` | This file |
| `rules/AGENTS.md`, `CLAUDE.md`, `CODE_STANDARDS.md`, `WORKFLOW.md` | Generated rules (onboarding refreshes; do not hand-edit) |
| `rules/.agent-skills-vn-rules.json` | Onboarding manifest for generated rules |
| `rules-local/AGENTS.md`, `CLAUDE.md`, `CODE_STANDARDS.md`, `WORKFLOW.md` | Project-specific deltas; win on conflict |
| `rules-local/DOCUMENTATION.md`, `NAMING_CONVENTION.md`, `NOTEBOOK_STANDARDS.md` | Project-only standards |

Retired and removed: `dev/templates/`, `dev/scripts/migrate_dev_environment.sh`, and the `dev/todo/`, `dev/tasks/`, `dev/progress/` folders. Do not recreate them; task tracking lives in `/scrumban-docs/specs/`.

## Outside /dev

- `.claude/skills/` (project skills plus Agent-Skills-VN skills; `notebook-convert` backs the `vn` plugin's `/vn:nb-*` commands)
- `.claude/agents/docs7-agent.md`
