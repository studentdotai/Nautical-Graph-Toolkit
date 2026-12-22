# /dev Quick Reference

## Task Commands (Scrumban)

```
/scrumban:status            # Board, WIP vs caps, item age
/scrumban:propose <id>      # New card in scrumban-docs/specs/changes/<id>/
/scrumban:dev <id>          # Implement, audit, stop at human review
/scrumban:audit <id>        # Run audit gate only
/scrumban:rework <id>       # Send back from review, fix, return
/scrumban:ship <id>         # After approval: verify + archive into capabilities/
/scrumban:move <id> <col>   # Manual column move (WIP/gate checked)
/scrumban:forecast          # Monte Carlo delivery forecast
/agile:backlog              # Rank backlog (replaces old prioritize)
/agile:plan | standup | retro
```

## Notebook Commands

```
/vn:nb-list | nb-check | nb-convert | nb-sync | nb-cleanup   # vn plugin
# Always add: --source-dir documentation/notebooks  (default docs/notebooks/ is empty here)
/vn:nb-convert --source-dir documentation/notebooks --notebook-name "postgis"
/vn:nb-sync    --source-dir documentation/notebooks --notebook-name "postgis" --merge --merge-direction dev-to-source
```

## Where Things Live

| Need | Location |
|---|---|
| Active card + subtasks | `scrumban-docs/specs/changes/<id>/tasks.md` |
| Living spec / guardrails | `scrumban-docs/specs/capabilities/<domain>/spec.md` |
| Bug lessons | `scrumban-docs/specs/capabilities/<domain>/learn/<issue>.md` |
| Iteration goal | `.memsearch/PROJECT.md` |
| Durable memory | `MEMORY.md` |
| Code structure | `.memsearch/memory/REPO_MAP.md` |
| Rules | `dev/rules-local/` (wins), `dev/rules/` |

## Daily Loop

```
Start:  /scrumban:status  +  memsearch search "<module>"
Work:   /scrumban:dev <id>   (pytest, ruff check continuously)
Finish: human review -> /scrumban:ship <id>  (archive writes the interim changelog record; sprint-close builds CHANGELOG.md)
```

## Search

```bash
COLL="$(python .claude/skills/memory-systems-advisor/scripts/configure_memory.py --collection)"
memsearch search "<topic>" -c "$COLL"
ls .claude/skills/
```

## Common Mistakes

- Creating `dev/todo/`, `dev/tasks/` or `dev/progress/` files (retired).
- Editing `dev/rules/` for project policy: put it in `dev/rules-local/`.
- Skipping `/scrumban:ship`, so specs never merge into `capabilities/`.
