# Release checklist: v0.1.6

Updated 2026-12-22 for the flow the maintainer chose: `dev` → `test` → `main`, each as a squash. It replaces the `--no-ff` merge in section 7 of `PRD-2026-001`. Done so far: steps 1 and 2, and a local `v0.1.6-rc1`. Nothing has been pushed.

```text
dev ──(exact copy as one commit)──> test ──(squash)──> main ──> new dev
 never pushed                        tags v0.1.6-rcN, pushed      tag v0.1.6
```

Rules for the whole release:

- **Never push `dev`** or a tag on it. Its history contains session logs and local paths.
- **A push is public at once**, also on `test`. It cannot reliably be taken back.
- **Stop rule**: if a check fails, there is no release tag. Fix it on `dev` and make the next candidate (step 5).

Run every command from the project folder in the `nautical` environment, unless a step says otherwise.

## 1. Prepare `dev` (done 2026-12-22)

- [x] **Free disk space**: 17 GB free
- [x] **Private files out of git.** They stay on the disk, but git no longer backs them up: copy them to a private place.
  - Session logs `.memsearch/memory/20*.md`, listed in `.gitignore`. `REPO_MAP.md` in the same folder stays in git
  - Five planning documents. All but one are listed only in `.git/info/exclude`, which is never published. A new clone does not have that list
- [x] **Local folder paths** (`/home/vikont`) stay in the archived cards: accepted by the maintainer
- [x] **Version** 0.1.6 in `setup.py`, `src/nautical_graph_toolkit/__init__.py`, `mkdocs.yml`, `README.md`, `contributing.md` and `roadmap.md`
- [ ] Copy the private files to a private place

## 2. Changelog (done 2026-12-22)

Written by hand from the card records, because `sprint-close` lists only card titles and files every fix under "Added".

- [x] Root `CHANGELOG.md`, copied from `documentation/project/changelog.md` with a new 0.1.6 section; the copy is in sync
- [x] Release notes: `scrumban-docs/specs/changelog/release-notes/0.1.6.md`
- [x] Card records moved from `interim/` to `released/0.1.6/`. `sprint-close` then has nothing to generate
- [ ] The maintainer has read the 0.1.6 section

## 3. Make the candidate

The local branch `test` starts at `main` (v0.1.5). Each candidate is one commit with exactly the files of `dev`. The commands do not switch branches or touch the working folder.

- [ ] Commit and tag, locally:

  ```bash
  git status --short                                   # no output, on dev
  git branch -f test "$(git commit-tree 'dev^{tree}' -p test -m 'Release candidate v0.1.6-rc1')"
  git tag -a v0.1.6-rc1 -m "Release candidate v0.1.6-rc1" test
  git diff --stat dev test --                           # no output: same files
  git log --oneline main..test                         # exactly one commit
  ```
- [ ] Last look at what becomes public. The private files must not be listed:

  ```bash
  git ls-tree -r --name-only v0.1.6-rc1 -- .memsearch dev docs scrumban-docs/prd GLOSSARY.md
  git grep -InE "[Ss]-?63" v0.1.6-rc1 -- . ':!*.html'   # only packaging safeguards, their review and this checklist
  ```
- [ ] Push. **This makes the candidate public.** `test` on GitHub still holds the v0.1.5 candidates, so the first push has to replace it. Their commits stay available through the tags `v0.1.5-rc0` to `v0.1.5-rc3`. The command stops if `test` on GitHub has changed since:

  ```bash
  git push --force-with-lease=test:8e1d2b12 origin test v0.1.6-rc1
  ```

## 4. Test the candidate

Run 4a and 4b one after the other: both use PostGIS, and 4a compares the working schemas before and after.

### 4a. Integration tests, on the main computer (about 37 minutes)

The test graphs need no rebuild as long as the second command shows only the version number in `__init__.py`: the other code has not changed since `STORY-108`.

```bash
git diff --stat dev v0.1.6-rc1 --                      # no output
git diff --stat 67dc26e9 v0.1.6-rc1 -- src scripts config tests/core_integ
python scripts/check_test_graphs.py prerequisites
mkdir -p output
set -o pipefail
pytest -m integration -p no:randomly --basetemp=output/pytest-tmp tests/core_integ 2>&1 | tee output/release-check.txt
```

- [x] 2026-12-22: 271 passed, 8 skipped, 2 xfailed in 36 minutes. Only text changed afterwards. Rule: no failures and no error about changed working schemas. Allowed: 2 `xfailed` (`STORY-116`) and 8 skips that do not apply to a variant. No skip names missing data or a missing database

### 4b. Fresh clone from GitHub, on every system

Commands for Linux and macOS. On Windows, use the Miniforge prompt and create the folders and the config file by hand.

```bash
git clone --branch v0.1.6-rc1 https://github.com/studentdotai/Nautical-Graph-Toolkit.git ngt-rc1
cd ngt-rc1
mamba env create -n nautical-rc1 -f environment.yml
mamba activate nautical-rc1
pip install uv
uv pip install --no-deps -r requirements.txt --dry-run
uv pip install --no-deps -r requirements.txt
uv pip install -e .
pytest
```

Then San Francisco to Los Angeles on GeoPackage, from the charts in the repository. No database is needed:

```bash
mkdir -p data/test_files/ENC_SET_TEST output/rc
bsdtar xf data/ENC_SF_LA_SET.7z --strip-components 1 -C data/test_files/ENC_SET_TEST
python scripts/import_s57.py --mode advanced --input-path data/test_files/ENC_SET_TEST --output-format gpkg --output-dir data --schema enc_west
OPTS="--skip-fine --skip-weighting --skip-pathfinding"
python scripts/maritime_graph_geopackage_workflow.py $OPTS --output-dir output/rc/geopackage
```

| System | Install | `pytest` | GeoPackage graph | PostGIS graph |
| :--- | :-: | :-: | :-: | :-: |
| Linux (main computer) | [x] | [x] | [x] | [x] |

2026-12-22, `v0.1.6-rc1`: 1,013 unit tests passed. GeoPackage San Francisco to Los Angeles: 371,849 nodes, 1,480,315 edges, 400.29 NM. PostGIS ran the full workflow from San Francisco Arrival to SF Pilot instead: 115,757 nodes, 63.79 NM. The maintainer decided to release with Linux tests only. Windows and macOS are tested with v0.1.6 and v0.1.7 after the next sprint; the release notes say so.

`v0.1.6-rc2` changes only documents: the tested systems and the log folder.

**PostGIS graph on the main computer**, in the clone. Test schemas keep `graph`, `grid` and `routes` untouched. `.env` contains the password: never commit it.

```bash
cp ../Nautical-Graph-Toolkit/.env .env                 # adjust the path
sed -E 's/^(  graph_schema:).*/\1 "v016_graph_test"/; s/^(  route_schema:).*/\1 "v016_routes_test"/; s/^(  grid_schema:).*/\1 "v016_grid_test"/' config/workflow_config.yml > output/rc/workflow_config.yml
diff config/workflow_config.yml output/rc/workflow_config.yml     # exactly the three schemas
set -o pipefail
python scripts/maritime_graph_postgis_workflow.py --config output/rc/workflow_config.yml $OPTS --output-dir output/rc/postgis 2>&1 | tee output/rc/postgis.log
grep -c "Database-side grid subgraph created" output/rc/postgis.log   # 1
grep -iE "fall(ing)? ?back" output/rc/postgis.log                     # no output
```

- [ ] Both graphs are created. For comparison, `STORY-101` on 2026-12-18, with another chart set: GeoPackage 371,849 nodes in 67 s, PostGIS 372,893 nodes in 142 s, base route about 400 NM. This does not weigh the graph or search the detailed route
- [ ] Clean up. Check the names first; `DROP SCHEMA` cannot be undone. In a database client:

  ```sql
  SELECT nspname FROM pg_namespace WHERE nspname LIKE 'v016\_%';
  DROP SCHEMA v016_graph_test, v016_grid_test, v016_routes_test CASCADE;
  ```

  Then `mamba activate nautical`, `mamba env remove -n nautical-rc1`, and delete the clone.

## 5. If something fails: next candidate

- [ ] Fix it on `dev` as a card, with the usual checks. Add the change to `CHANGELOG.md`, its copy and the release notes by hand, and move the card's record from `scrumban-docs/specs/changelog/interim/` to `released/0.1.6/`. Otherwise step 7 stops with `[GATE BLOCKED]`
- [ ] Make the candidate. For a third one, use `rc3`:

  ```bash
  git branch -f test "$(git commit-tree 'dev^{tree}' -p test -m 'Release candidate v0.1.6-rc2')"
  git tag -a v0.1.6-rc2 -m "Release candidate v0.1.6-rc2" test
  git diff --stat dev test --                           # no output
  git push origin test v0.1.6-rc2
  ```
- [ ] Repeat step 4. If only docs changed, `pytest` and a look at the files are enough

## 6. Release

Replace `rcN` with the candidate that passed.

- [ ] Correct the date in the changelog if needed, before the last candidate: files must not change after the test
- [ ] Squash into `main`:

  ```bash
  git status --short                                   # no output
  git switch main
  git merge --squash test
  git commit -m "Release v0.1.6: working environment, test safety net and defect fixes"
  git diff --stat v0.1.6-rcN main                      # no output: released = tested
  git log --oneline origin/main..main                  # exactly one commit
  git tag -a v0.1.6 -m "Release v0.1.6"
  ```
- [ ] Push:

  ```bash
  git push origin main v0.1.6
  ```
- [ ] GitHub release for `v0.1.6` in the browser (`gh` is not installed): paste the release notes and attach `output/release-check.txt`. It contains local paths and the name of the database; remove them first
- [ ] Optional: publish the documentation site (branch `gh-pages`)

## 7. Close the sprint and start the new `dev`

- [ ] Close the sprint, still with the old `dev`. It merges nothing and repeats the quality check:

  ```bash
  git switch dev
  python .claude/skills/kanban-and-scrumban-flow/scripts/scrumban_spec.py sprint-close --merge-mode pr --confirm-merged --keep-branch --release-version 0.1.6
  ```
- [ ] Keep the old `dev` under another name and create the new one from `main`:

  ```bash
  git branch -m dev archive/dev-v0.1.6
  git switch -c dev main
  git diff --stat archive/dev-v0.1.6 dev --            # no output
  ```
- [ ] Back up `archive/dev-v0.1.6` in a private place. It is the only copy of the detailed history. For example, with a new, empty path outside this disk:

  ```bash
  git bundle create /path/to/backup/ngt-dev-v0.1.6.bundle archive/dev-v0.1.6
  ```
- [ ] Never push `archive/dev-v0.1.6`, and do not use `git push --all`, `--mirror` or `--tags`
- [ ] Do not check out commits from before step 1 in this folder: they contain older copies of the private files, and git would overwrite the current ones without asking
- [ ] For the next release, start `test` again from `main`: `git branch -f test main`
- [ ] Sprint review, then `/agile:plan` for v0.1.7 (18 stories, 44 points)
