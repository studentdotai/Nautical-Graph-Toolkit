# Sync, Diff & Merge Safety (`notebook-convert`)

## Table of Contents
- [1. Conversion-Normalized Diff Architecture (`--sync`)](#1-conversion-normalized-diff-architecture---sync)
- [2. Bidirectional Merge Modes & Timestamp Resolution](#2-bidirectional-merge-modes--timestamp-resolution)
- [3. Format-Specific Merge Rules (`.ipynb` vs. `.py` / `.md`)](#3-format-specific-merge-rules-ipynb-vs-py--md)
- [4. Automatic Pre-Merge Backups (`dev/.backups/`)](#4-automatic-pre-merge-backups-devbackups)
- [5. Non-Interactive Agent Execution & Safety Gates](#5-non-interactive-agent-execution--safety-gates)
- [6. Audit Trail & Sandbox Cleanup (`NB_CHANGELOG.md` & `--cleanup`)](#6-audit-trail--sandbox-cleanup-nb_changelogmd----cleanup)

---

## 1. Conversion-Normalized Diff Architecture (`--sync`)

Directly diffing a modified `dev/notebook.py` or `dev/notebook.md` against a canonical `source/notebook.ipynb` is impossible with standard `git diff` because the formats differ. Similarly, diffing two `.ipynb` files directly often produces thousands of lines of irrelevant execution count and output noise.

When `--sync` runs, `scripts/nb_convert.py` executes a **Conversion-Normalized Comparison**:
1. Detects every active file format in `dev/` (`.ipynb`, `.py`, `.md`) for the target notebook stem.
2. Converts the canonical `source/<stem>.ipynb` into a temporary file of the **exact same format** (`strip_outputs=True`).
3. Computes a line-by-line unified diff (`difflib.unified_diff`) between `source/<stem>` (normalized) and `dev/<stem>`.
4. Cleans up the temporary file in a `finally` block so zero temp artifacts leak onto disk.

```bash
# Inspect normalized diffs for all active dev notebooks
python .agents/skills/notebook-convert/scripts/nb_convert.py --sync

# Filter sync diff to a specific pattern and limit preview to 30 lines
python .agents/skills/notebook-convert/scripts/nb_convert.py \
  --sync --notebook-name "weighted" --max-diff-lines 30

# Emit structured JSON sync status for automated agent checks
python .agents/skills/notebook-convert/scripts/nb_convert.py --sync --json
```

---

## 2. Bidirectional Merge Modes & Timestamp Resolution

When `--sync --merge` is invoked, `scripts/nb_convert.py` supports three `--merge-direction` modes:

| Merge Direction | Behavior | When to Use |
| :--- | :--- | :--- |
| `dev-to-source` | Applies validated `dev/<stem>.ipynb` changes back to canonical `source/<stem>.ipynb` (with automatic backup) | After testing and verifying notebook changes in the `dev/` sandbox |
| `source-to-dev` | Refreshes `dev/<stem>.*` from canonical `source/<stem>.ipynb` (reconverting `.py`/`.md` if needed) | When upstream git changes updated the canonical notebook and you want to reset your sandbox copy |
| `auto` (default) | Compares `st_mtime` of `source` vs. `dev`: chooses `dev-to-source` if `dev` is newer, or `source-to-dev` if `source` is newer | Interactive developer workflows where timestamps reliably reflect the latest edit |

> **Timestamp Tie Guardrail**: If `source` and `dev` have identical modification timestamps (`st_mtime`), `auto` mode refuses to guess and prompts you to specify `--merge-direction dev-to-source` or `--merge-direction source-to-dev` (or `--force-merge`).

---

## 3. Format-Specific Merge Rules (`.ipynb` vs. `.py` / `.md`)

Because `.py` and `.md` exports do not preserve cell-level UUIDs, kernel metadata, or complex widget state, automatic `dev-to-source` file replacement is restricted to `.ipynb` files:

| Sandbox File Format (`dev/`) | `dev-to-source` Merge Behavior | `source-to-dev` Refresh Behavior |
| :--- | :--- | :--- |
| **`.ipynb`** | **Automatic**: Creates backup in `dev/.backups/`, copies `dev/<stem>.ipynb` $\rightarrow$ `source/<stem>.ipynb`, logs to `NB_CHANGELOG.md` | **Automatic**: Copies `source/<stem>.ipynb` $\rightarrow$ `dev/<stem>.ipynb` |
| **`.py`** | **Guided Manual Port**: Displays unified code diff during `--sync` and instructs which cells changed so edits can be ported cleanly into `source/<stem>.ipynb` | **Automatic Reconversion**: Re-exports `source/<stem>.ipynb` $\rightarrow$ `dev/<stem>.py` |
| **`.md`** | **Guided Manual Port**: Displays unified Markdown diff during `--sync` for cell-level porting into `source/<stem>.ipynb` | **Automatic Reconversion**: Re-exports `source/<stem>.ipynb` $\rightarrow$ `dev/<stem>.md` |

---

## 4. Automatic Pre-Merge Backups (`dev/.backups/`)

Before any `dev-to-source` merge overwrites a canonical `.ipynb` notebook, `scripts/nb_convert.py` automatically snapshots the existing source notebook to:

```text
<dev-dir>/.backups/<notebook_stem>.bak.<YYYYMMDD_HHMMSS>.ipynb
```

- Enabled by default (`--backup`).
- Can be disabled explicitly with `--no-backup` if git working tree state is already committed and clean.

---

## 5. Non-Interactive Agent Execution & Safety Gates

AI agents execute commands in non-interactive subshells where blocking `input()` calls cause timeouts. Follow these rules when invoking `nb_convert.py` from an agent session:

1. **Always Preview First with `--check`**:
   - For conversions: `python scripts/nb_convert.py --check --notebook-name "<pattern>"`
   - For merges: `python scripts/nb_convert.py --sync --merge --merge-direction dev-to-source --check`
2. **Pass `--yes` (`-y`) When Executing Confirmed Merge or Cleanup Operations**:
   - `scripts/nb_convert.py` checks `sys.stdin.isatty()`. If invoked in a non-TTY subshell without `--yes`, destructive operations (`--cleanup`, `--sync --merge`) fail fast with exit code `1` and an actionable error message rather than hanging indefinitely.

---

## 6. Audit Trail & Sandbox Cleanup (`NB_CHANGELOG.md` & `--cleanup`)

Every non-dry-run conversion, refresh, and merge appends a timestamped record to `<dev-dir>/NB_CHANGELOG.md`:

```markdown
## 2026-11-04 15:02:11 - Copied to dev (.ipynb, stripped)
- graph_PostGIS_v2.ipynb

## 2026-11-04 15:18:44 - Merged dev to source
- graph_PostGIS_v2.ipynb
```

When the notebook iteration cycle is complete and changes are merged into the canonical source directory, remove the sandbox directory:

```bash
# Preview what cleanup will delete
python .agents/skills/notebook-convert/scripts/nb_convert.py --cleanup --check

# Execute cleanup non-interactively
python .agents/skills/notebook-convert/scripts/nb_convert.py --cleanup --yes
```
