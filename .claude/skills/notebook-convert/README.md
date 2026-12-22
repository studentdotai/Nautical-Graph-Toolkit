# notebook-convert

Work on Jupyter notebooks in a git-ignored `dev/` sandbox, convert them to `.py` or `.md`, diff the sandbox against the source, and merge changes back with a backup.

This README is for people. Agents read [SKILL.md](SKILL.md).

## Quick start

In Claude Code, install the `vn` plugin once, then use the slash commands:

```text
/plugin marketplace add /path/to/agent-skills-vn
/plugin install vn@agent-skills-vn
```

```text
/vn:nb-list                                   # what notebooks exist
/vn:nb-check --notebook-name "postgis"        # preview (dry run)
/vn:nb-convert --notebook-name "postgis"      # copy into dev/
/vn:nb-sync --notebook-name "postgis"         # diff dev/ against source
/vn:nb-sync --notebook-name "postgis" --merge --merge-direction dev-to-source
/vn:nb-cleanup                                # delete dev/ when done
```

The commands preview before writing and ask before merging or deleting.

Without Claude Code, run the script directly from the project root (use `.agents/skills/...` if the skill was installed there):

```bash
python .claude/skills/notebook-convert/scripts/nb_convert.py --list
```

## Requirements

- Python 3.10 or newer. The standard library is enough.
- `jupyter nbconvert` is used when installed. Without it, the script uses a built-in converter.
- Add the sandbox folder to `.gitignore`:

  ```gitignore
  docs/notebooks/dev/
  ```

## Slash commands

| Command | Script call | Writes files? |
| --- | --- | --- |
| `/vn:nb-list` | `--list` | No |
| `/vn:nb-check` | `--check [--notebook-name P \| --all]` | No |
| `/vn:nb-convert` | `--notebook-name P \| --all [--to-python \| --to-markdown] [--strip-outputs]` | Yes, in `dev/` |
| `/vn:nb-sync` | `--sync [--merge --merge-direction D]` | Only with `--merge` |
| `/vn:nb-cleanup` | `--cleanup --yes` (after a `--check` preview) | Deletes `dev/` |

## Script options

| Flag | What it does |
| --- | --- |
| `--list` | List notebooks in the source folder |
| `--check` | Dry run. Works with convert, `--sync --merge` and `--cleanup` |
| `--notebook-name PATTERN` | Case-insensitive substring match, e.g. `"postgis"` matches `graph_PostGIS_v2.ipynb` |
| `--all` | Every notebook |
| `--to-python` | Write a percent-format `.py` (`# %%` cells) instead of `.ipynb` |
| `--to-markdown` | Write `.md` instead of `.ipynb` |
| `--strip-outputs` | Drop outputs and execution counts (`.md` and `.ipynb`) |
| `--sync` | Diff each `dev/` file against its source, converted to the same format |
| `--merge` | With `--sync`: merge files that differ |
| `--merge-direction` | `dev-to-source`, `source-to-dev` or `auto` (default; uses timestamps, refuses ties) |
| `--force-merge` | Merge even when `auto` cannot decide |
| `--no-backup` | Skip the source snapshot before a `dev-to-source` merge |
| `--max-diff-lines N` | Limit the diff preview (default 50) |
| `--cleanup` | Delete the `dev/` folder |
| `--yes`, `-y` | Skip confirmation prompts |
| `--json` | JSON output for `--list` and `--sync` |
| `--project-root`, `--source-dir`, `--dev-dir` | Override paths. Source defaults to `docs/notebooks/`, then `notebooks/`; dev defaults to `<source>/dev` |

In a shell with no terminal attached (an agent, CI), `--cleanup` and `--merge` exit with an error instead of prompting. Pass `--yes` once you have checked the preview.

## Folder layout

```text
docs/notebooks/
├── graph_PostGIS_v2.ipynb          # source, tracked in git
└── dev/                            # sandbox, git-ignored
    ├── README.md                   # created on first use
    ├── NB_CHANGELOG.md             # log of every conversion and merge
    ├── .backups/                   # source snapshots taken before dev-to-source merges
    │   └── graph_PostGIS_v2.bak.20261217_161827.ipynb
    ├── graph_PostGIS_v2.ipynb
    └── graph_PostGIS_v2.py
```

## Example output

List:

```text
Available notebooks in docs/notebooks:
  1. graph_PostGIS_v2.ipynb
  2. import_s57.ipynb

Total: 2 notebook(s)
```

Dry run. `[NEW]` means not in `dev/` yet; `[EXISTS]` means converting will overwrite the sandbox copy:

```text
[DRY-RUN] Would convert 1 notebook(s) as .ipynb:

  [NEW] graph_PostGIS_v2.ipynb -> dev/graph_PostGIS_v2.ipynb
```

Sync. The source is converted to the sandbox file's format before diffing:

```text
[SYNC] graph_PostGIS_v2.py
============================================================
  [DIFF] Files differ (9 diff lines)
  --- source/graph_PostGIS_v2.ipynb
  +++ dev/graph_PostGIS_v2.py
  @@ -5,5 +5,5 @@
   # %% (Cell 2)
  -backend = 'postgis'
  +backend = 'spatialite'
```

Merge:

```text
[MERGE] Direction mode: dev-to-source
  [BACKUP] Saved source snapshot to .backups/graph_PostGIS_v2.bak.20261217_161827.ipynb
  [OK] Merged dev/graph_PostGIS_v2.ipynb -> graph_PostGIS_v2.ipynb
  [INFO] Manual cell merge required for converted .py file:
         1. Review changes in dev/graph_PostGIS_v2.py
         2. Apply cell updates to graph_PostGIS_v2.ipynb
```

Status markers: `[OK]` done, `[DIFF]` files differ, `[SKIP]` nothing to merge, `[DRY-RUN]` preview only, `[BACKUP]` snapshot saved, `[WARN]` needs attention, `[ERR]` failed.

## Merging by format

| Sandbox file | dev-to-source | source-to-dev |
| --- | --- | --- |
| `.ipynb` | Copied over the source, after a backup | Copied from the source |
| `.py` / `.md` | Not automatic: apply the diff to the `.ipynb` cells by hand | Reconverted from the source |

## Typical session

1. `/vn:nb-list` and `/vn:nb-check --notebook-name "weighted"`.
2. `/vn:nb-convert --notebook-name "weighted"`.
3. Edit and run the copies in `docs/notebooks/dev/`.
4. `/vn:nb-sync --notebook-name "weighted"` to review the changes.
5. `/vn:nb-sync --notebook-name "weighted" --merge --merge-direction dev-to-source` to promote them, or `source-to-dev` to throw them away.
6. `/vn:nb-cleanup`.

## Caveats

- `--cleanup` deletes `dev/.backups/` too. Copy out any backup you want to keep first.
- `.ipynb` diffs compare the raw JSON, so notebooks saved on a single line show one large changed line.
- There is no conflict detection: if both the source and the sandbox changed, pick the direction yourself and check the diff.

## More detail

- [references/conversion-and-format-workflows.md](references/conversion-and-format-workflows.md): formats, output stripping, paths, converter fallbacks.
- [references/sync-diff-and-merge-safety.md](references/sync-diff-and-merge-safety.md): diffs, timestamp ties, restoring from backups, manual `.py`/`.md` merges.
