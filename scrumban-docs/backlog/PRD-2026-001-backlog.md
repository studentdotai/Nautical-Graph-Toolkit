# Ranked backlog: PRD-2026-001

Status: **v0.1.6 planned as `SPRINT-01`** (`scrumban-docs/sprints/SPRINT-01/plan.md`); v0.1.7 is ready for `/agile:plan`. PRD approved 2026-12-18. Story map: `PRD-2026-001-story-map.md`. The PRD and the glossary are kept locally, not in git.

Sources are in the Reference Tree unless marked new. Keep the Target Repo's `documentation/` paths when porting.

## Settled decisions (maintainer, 2026-12-18)

### 1. Temporary quality check

`checks_cmd` in `scrumban-docs/specs/scrumban.json` is now:

`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

- **Why**: the original `ruff check && pytest` could not pass for any card. `src`, `tests` and `scripts` have 1,880 ruff problems, almost all style, and plain `pytest` also collects 126 integration tests, some of which overwrite or drop PostGIS tables.
- **Today** it still fails, on 8 undefined names and 1 outdated test. STORY-101 fixes them.
- **Return to the standard workflow**: restore `ruff check && pytest` when `ruff check` reports no problems and STORY-102 has made plain `pytest` safe. The ruff cleanup is not in PRD 1 and needs its own story; do it after the ports, so that mass edits do not complicate them.

### 2. One addition to the PRD

STORY-204 stops the workflow with a clear message instead of `KeyError: 'combined_grid'` when no grid can be made. The Reference Tree does not do this. Approved as an addition to `REQ-08`.

### 3. Five stories added to the PRD scope (2026-12-20)

`SPIKE-108` found five defects that the port does not cover. The maintainer approved fixing them as an exception to the port-only scope: `STORY-110` in v0.1.6, pulled next, and `STORY-111` to `STORY-114` in v0.1.7.

### 4. Clearance comparison added to STORY-104 (2026-12-20)

Enrichment in memory compares text clearances alphabetically, so "10" is chosen over "9". This goes beyond `REQ-03` and also happens on pandas 2. The maintainer approved fixing it in `STORY-104`.

### 5. `STORY-115` added after the review of STORY-104 (2026-12-20)

`STORY-104` fixed text numbers only for enrichment in memory. The maintainer approved `STORY-115` in v0.1.7 for SQLite and PostGIS.

### 6. CSV number check added to STORY-107 (2026-12-20)

A custom classification CSV accepts `nan`, infinite and negative risk multipliers and buffers without an error; the Reference Tree does the same. The maintainer approved rejecting them in `STORY-107`.

### 7. `STORY-116` added during STORY-108 (2026-12-21)

The integration tests of `STORY-108` found that `WeightsOpen` on PostGIS returns a wrong summary. The maintainer decided on a separate story. Its place in v0.1.7 and its scores are a proposal to review.

### 8. `STORY-117` added after STORY-109 (2026-12-22)

The audit of `STORY-109` found weight calculations that no unit test checks. The maintainer approved a story for v0.1.7. Its place and its scores are a proposal to review.

## Release Sprint v0.1.6

| Pull | Story | Value | Urgency | Risk reduction | Cost of delay | Points | WSJF | Needs |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:--|
| 1 | `STORY-101` Create graphs on a fresh install | 20 | 20 | 13 | 53 | 3 | 17.7 | none |
| 2 | `STORY-102` Run the tests without touching PostGIS | 5 | 13 | 20 | 38 | 5 | 7.6 | 101 |
| 3 | `SPIKE-108` Generate matching test graphs | — | — | — | — | 2 | — | 101, 102 |
| 4 | `STORY-110` Weigh a graph without closing other database sessions | 5 | 8 | 8 | 21 | 1 | 21.0 | none |
| 5 | `STORY-104` Keep chart attributes correct on pandas 3 | 8 | 5 | 5 | 18 | 2 | 9.0 | 102 |
| 6 | `STORY-107` Classify every chart layer correctly | 8 | 3 | 3 | 14 | 2 | 7.0 | 102 |
| 7 | `STORY-103` Verify upgrades against real chart data | 3 | 5 | 13 | 21 | 5 | 4.2 | 102 |
| 8 | `STORY-105` Respect one-way edges when searching for a route | 13 | 5 | 8 | 26 | 3 | 8.7 | 103 |
| 9 | `STORY-106` Export a detailed route to GeoPackage | 8 | 3 | 2 | 13 | 2 | 6.5 | 103 |
| 10 | `STORY-108` Check a release against real PostGIS | 3 | 8 | 13 | 24 | 5 | 4.8 | 101, 102, `SPIKE-108` |
| 11 | `STORY-109` Find the failing weight step quickly | 1 | 1 | 3 | 5 | 2 | 2.5 | 102 |

Total: **32 points**, 11 items (10 stories and 1 spike). `SPIKE-108` was added during sprint planning and is not WSJF-scored; it is pulled early because `STORY-108` cannot start without it.

## Release Sprint v0.1.7

| Pull | Story | Value | Urgency | Risk reduction | Cost of delay | Points | WSJF | Needs |
|:-:|:--|:-:|:-:|:-:|:-:|:-:|:-:|:--|
| 1 | `STORY-112` Trust the result of `compare_graphs.py` | 2 | 3 | 5 | 10 | 1 | 10.0 | none |
| 2 | `STORY-113` Find both ends of every edge in a weighted PostGIS graph | 5 | 2 | 3 | 10 | 1 | 10.0 | none |
| 3 | `STORY-204` Create a PostGIS grid when layers are missing | 13 | 5 | 8 | 26 | 3 | 8.7 | v0.1.6 |
| 4 | `STORY-201` Update charts from a list of files | 5 | 5 | 13 | 23 | 3 | 7.7 | v0.1.6 |
| 5 | `STORY-203` Create a grid from any GeoPackage chart set | 8 | 5 | 5 | 18 | 3 | 6.0 | 204 |
| 6 | `STORY-114` Get the same source details from both backends | 2 | 1 | 3 | 6 | 1 | 6.0 | none |
| 7 | `STORY-116` Get a correct summary from `WeightsOpen` on PostGIS | 2 | 1 | 3 | 6 | 1 | 6.0 | none |
| 8 | `STORY-115` Compare chart numbers the same way on every backend | 5 | 1 | 5 | 11 | 2 | 5.5 | none |
| 9 | `STORY-117` Notice when a weight calculation breaks | 2 | 1 | 8 | 11 | 2 | 5.5 | none |
| 10 | `STORY-202` Keep every feature when charts update | 8 | 3 | 5 | 16 | 3 | 5.3 | 201 |
| 11 | `STORY-205` See how a GeoPackage graph was made | 8 | 3 | 5 | 16 | 3 | 5.3 | 109 |
| 12 | `STORY-111` Get one regular grid from a large PostGIS graph | 8 | 3 | 5 | 16 | 3 | 5.3 | `SPIKE-108` |
| 13 | `STORY-209` Keep the port list in PostGIS | 5 | 2 | 8 | 15 | 3 | 5.0 | v0.1.6 |
| 14 | `STORY-206` See how a PostGIS graph was made | 5 | 2 | 3 | 10 | 2 | 5.0 | 205 |
| 15 | `STORY-207` Open and save RTZ routes | 13 | 3 | 8 | 24 | 5 | 4.8 | v0.1.6 |
| 16 | `STORY-208` See a route as a table and a corridor | 5 | 1 | 1 | 7 | 2 | 3.5 | 207 |
| 17 | `STORY-210` Keep routes in PostGIS | 5 | 2 | 2 | 9 | 3 | 3.0 | 207, 209 |
| 18 | `STORY-211` Check chart depths along a route | 5 | 1 | 1 | 7 | 3 | 2.3 | 208, 209 |

Total: **44 points**, 18 stories.

**How the ranking works**: WSJF = (value + urgency + risk reduction) / points, scored 1 to 20 relative to the other stories. The scores are estimates to review. Stories are pulled by WSJF unless a dependency requires another order: STORY-103 comes before 105 and 106, and 201 before 202. STORY-209 goes before 206 only because their scores tie and more stories need it.

## Test evidence

Measured 2026-12-18 by running the Reference Tree's unit tests against the Target Repo's current code:

| Release | Unit tests | Pass today | Need a fix or feature |
|:--|:-:|:-:|:-:|
| v0.1.6 | 762 | 742 | 20 |
| v0.1.7 | 288 | not counted | features missing |

The total of 1,050 excludes tests that are not part of these releases.

## Where each scenario comes from

- **ported test**: the behaviour and a test exist in the Reference Tree.
- **test to add**: we write the test. If the ported code fails it, stop and decide: fix it or correct the scenario.
- **new behaviour**: not in the Reference Tree; approved by the maintainer.

Scenarios of `STORY-110` to `STORY-117` have no label: all are new behaviour, approved on 2026-12-20 (`STORY-116`: proposed on 2026-12-21; `STORY-117`: only new tests, proposed on 2026-12-22).

## Rules for every story

- Tests are ported first. Where they already pass, say so in the card; where they should fail, show the failure before the fix.
- Behaviour changes get a changelog line.
- No encrypted chart data, permits or credentials.
- Stories marked `security` need human approval; the board does not allow agent approval for them.
- Releases are not stories. Release candidate, Integration Tier run, tag and `sprint-close` follow section 7 of the PRD.

## Requirement coverage

| Requirement | Stories |
|:--|:--|
| `REQ-01` | STORY-101 |
| `REQ-02` | STORY-101 |
| `REQ-03` | STORY-104, STORY-115 (decision 5) |
| `REQ-04` | STORY-102, STORY-103, SPIKE-108, STORY-108 |
| `REQ-05` | STORY-105, STORY-106, STORY-107 |
| `REQ-06` | STORY-109 |
| `REQ-07` | STORY-201, STORY-202 |
| `REQ-08` | STORY-203, STORY-204 |
| `REQ-09` | STORY-205, STORY-206 |
| `REQ-10` | STORY-207, STORY-208, STORY-210, STORY-211 |
| `REQ-11` | STORY-209 |
| `REQ-12` | STORY-204, STORY-206, STORY-209, STORY-210, STORY-211 |
| None (decisions 3, 7 and 8) | STORY-110, STORY-111, STORY-112, STORY-113, STORY-114, STORY-116, STORY-117 |

# Stories

## v0.1.6

### STORY-101: Create graphs on a fresh install

As a **Route Planner** (runs the graph workflow), I want to install the toolkit from the guide and create a base graph, so that incompatible library versions never stop my workflow.

- **Requirement**: REQ-01, REQ-02 | **Points**: 3 | **Needs**: none | **Surfaces**: environment, tests
- **Scope**: `requirements.in` (`sqlalchemy>=2.0.42,<2.1`), recompiled `requirements.txt`, `environment.yml` (`pandas>=2.3,<4`), install guide. New tests, not from the Reference Tree. Also makes the quality gate pass: fix the 8 serious lint errors, and correct the outdated value in `test_simplify_appears_in_sql` (STORY-102 later replaces that test).
- **Tests**: 2 new tests; existing 348 stay green

```gherkin
# test to add
Scenario: 1. Works
  Given a new environment built from the install guide
  When the San Francisco to Los Angeles base graph is created on PostGIS and on GeoPackage
  Then both finish, and the PostGIS run builds the graph in the database without falling back to memory

# test to add
Scenario: 2. Limits and errors
  Given SQLAlchemy 2.0.41 with pandas 3.1
  When the Unit Tier runs
  Then it fails and names the package, the installed version and the required version

# test to add
Scenario: 3. Safety and trust
  Given an environment with no database credentials
  When the two new tests run
  Then they use only in-memory SQLite and open no network connection

# test to add
Scenario: 4. Quality and states
  Given the recompiled requirements
  When the Unit Tier runs before and after
  Then no previously passing test changes result, and version changes are listed in the card
```

### STORY-102: Run the tests without touching PostGIS

As a **Maintainer**, I want to have plain `pytest` run only the fast tests, so that I can check every change without overwriting database tables.

- **Requirement**: REQ-04 | **Points**: 5 | **Needs**: 101 | **Surfaces**: tests, database safety
- **Scope**: `pytest.ini`, `tests/conftest.py`, `_pg_safety.py`, `_test_config.py`, `core/conftest.py`, `utils/conftest.py`, `config/test_config.yml`, and `pytest-randomly`, `pytest-xdist`, `pytest-cov` in `requirements.in` (the ported `pytest.ini` does not start without `pytest-cov`, which the Reference Tree never declared). Rename `core__real_data` to `core_integ`, delete empty `tests/test.py`, update the 3 doc mentions.
- **Tests**: 102 updated core tests, plus `test_pg_safety`, `test_bearing`, `test_buffer_zones`, `test_s57_classifier`, `test_s57_utils*`, `test_logging_utils`

```gherkin
# ported test
Scenario: 1. Works
  Given the renamed test folders
  When plain `pytest` runs with the ported `pytest.ini` and no overrides
  Then only Unit Tier tests run and all pass

# ported test
Scenario: 2. Limits and errors
  Given the Integration Tier is requested and PostGIS or test data is missing
  When the tests are collected
  Then they skip and say what is missing

# ported test
Scenario: 3. Safety and trust
  Given a schema that the tests did not create, or whose name does not end in `_test`
  When test cleanup runs
  Then the schema is never dropped

# test to add
Scenario: 4. Quality and states
  Given 16 CPU cores
  When the Unit Tier runs with `-n auto` in random order
  Then it passes in about 45 seconds or less
```

### SPIKE-108: Generate matching test graphs

As a **Maintainer**, I want to know how to build the same small test graph in PostGIS and GeoPackage, so that STORY-108 can run its tests without undocumented steps.

- **Requirement**: REQ-04 | **Points**: 2 | **Needs**: 101, 102 | **Surfaces**: tests, database
- **Question to answer**: which commands create `fine_graph_test_graph.gpkg`, its PostGIS counterpart and the `compare_graphs/*` files that the Integration Tier expects?
- **Start from**: in the Reference Tree, `scripts/compare_graphs.py`, `scripts/graph_alignment_test.py`, `scripts/maritime_weights_workflow.py` and `config/test_config.yml`; in the Target Repo, `documentation/user-guides/workflow-weights-guide.md`.
- **Output**: a tested recipe (commands, input charts, settings, run time, file sizes), recorded in the card. STORY-108 moves it into `tests/TESTS_GUIDE.md`. No production code changes; any defect found becomes its own story.
- **Tests**: none ported; the recipe is checked by running it

```gherkin
# test to add
Scenario: 1. Works
  Given PostGIS and the ENC sets in `data/test_files/`
  When I follow the recipe
  Then both backends hold the same small graph, with matching node and edge counts

# test to add
Scenario: 2. Limits and errors
  Given an input chart set or a script the recipe needs is missing
  When the recipe's prerequisites are checked
  Then the recipe says what is missing and where to get it

# test to add
Scenario: 3. Safety and trust
  Given the working schemas `enc_west` and `graph`
  When the recipe runs
  Then it writes only to schemas whose names end in `_test`, and `enc_west` and `graph` are unchanged

# test to add
Scenario: 4. Quality and states
  Given the recipe has already been run
  When it is run again from the start
  Then it finishes without manual cleanup and gives the same counts
```

### STORY-110: Weigh a graph without closing other database sessions

As a **Route Planner**, I want the weights workflow to leave other database sessions alone, so that starting it never stops somebody's running query or import.

- **Requirement**: none (addition, decision 3) | **Points**: 1 | **Needs**: none | **Surfaces**: backend, database
- **Problem**: `scripts/maritime_weights_workflow.py:408` calls `terminate_all_backends()` at every start with PostGIS. It closes every session in the database that is not idle. In `SPIKE-108`, two runs started together and one closed the other. The Reference Tree needs the same check before this file is ported. The health check on the next lines always looks at the schema `graph` (`:411`) instead of the configured one; correct that too.

```gherkin
Scenario: 1. Works
  Given another session is running a query in the same database
  When the weights workflow starts
  Then that query finishes normally

Scenario: 2. Limits and errors
  Given a stale session holds a lock on the graph tables
  When the workflow starts
  Then it names the session and stops, and closes sessions only if the user asked for it with an option

Scenario: 3. Safety and trust
  Given a database shared with other users
  When the workflow runs with its default options
  Then it closes no session

Scenario: 4. Quality and states
  Given two weights workflows for different graphs
  When they run at the same time
  Then both finish
```

### STORY-104: Keep chart attributes correct on pandas 3

As a **Route Planner** (runs the graph workflow), I want to have text attributes converted the same way on pandas 2 and 3, so that list and clearance values are never silently left as text.

- **Requirement**: REQ-03 | **Points**: 2 | **Needs**: 102 | **Surfaces**: data
- **Scope**: `s57_data.py:3127`, `weights.py:1084` and `:1220`: accept `str` as well as `object`.
- **Tests**: `test_s57_logic` (44; 1 fails today), plus a new test for `weights.py`

```gherkin
# ported test
Scenario: 1. Works
  Given a list attribute read as JSON text with missing values
  When a layer is loaded on pandas 3
  Then values become lists and missing values become empty lists

# test to add
Scenario: 2. Limits and errors
  Given a clearance stored as text, including one that is not a number
  When edges are enriched
  Then numbers are converted and the invalid value becomes missing

# test to add
Scenario: 3. Safety and trust
  Given an attribute containing malformed JSON
  When the layer is loaded
  Then it is treated as plain text, never executed, and loading continues

# test to add
Scenario: 4. Quality and states
  Given the same cells in SpatiaLite, GeoPackage and PostGIS
  When list attributes are loaded
  Then all three return the same types
```

### STORY-107: Classify every chart layer correctly

As a **Route Planner** (runs the graph workflow), I want to have every default layer classification found, so that bridges and locks are treated as the hazards they are.

- **Requirement**: REQ-05 | **Points**: 2 | **Needs**: 102 | **Surfaces**: routing, data
- **Scope**: `s57_classification.py` (upper-case keys), `misc_utils.py` (point check).
- **Tests**: `test_s57_classifier_extra`, `test_misc_utils` (10 fail today)

```gherkin
# ported test
Scenario: 1. Works
  Given the layers BRGARE, LOKARE, PRTARE and BUNSTA
  When they are classified
  Then each returns its defined class, and BRGARE is impassable

# ported test
Scenario: 2. Limits and errors
  Given a table without point geometry
  When it is converted to a plain table
  Then geometry is dropped without an error

# ported test
Scenario: 3. Safety and trust
  Given a classification CSV with an invalid class or number
  When it is loaded
  Then the bad entry does not corrupt the default classes

# test to add
Scenario: 4. Quality and states
  Given the same weighted graph before and after
  When weights are compared
  Then changes occur only where these layers are present, and are listed under Fixed
```

### STORY-103: Verify upgrades against real chart data

As a **Upgrader** (changes GDAL, Python or library versions), I want to compare results with recorded real chart data, so that I notice when a library upgrade changes the output.

- **Requirement**: REQ-04 | **Points**: 5 | **Needs**: 102 | **Surfaces**: tests, packaging
- **Scope**: `tests/data/snapshots/` (11 MB), `_snapshots.py`, `scripts/make_snapshots.py`, `.gitignore`, `MANIFEST.in`, NOAA section of `THIRD_PARTY_LICENSES.md`.
- **Tests**: `test_enc_factory_snapshot` and `test_weight_calculator_snapshot` (41), `test_s57_gdal_contract` (34), `test_geometry_utils_snapshot`

```gherkin
# ported test
Scenario: 1. Works
  Given the committed snapshots
  When the snapshot tests run on the current code
  Then they pass without PostGIS

# ported test
Scenario: 2. Limits and errors
  Given a snapshot file whose hash differs from `manifest.json`
  When the snapshots load
  Then the test fails and names the file

# test to add
Scenario: 3. Safety and trust
  Given a source distribution
  When it is built
  Then it contains the NOAA fixtures and their licence note, and no encrypted chart data, permits or credentials

# test to add
Scenario: 4. Quality and states
  Given at least one expected value calculated independently of the Reference Tree
  When the tests run
  Then the code matches it, so a copied bug cannot pass unnoticed
```

### STORY-105: Respect one-way edges when searching for a route

As a **Route Planner** (runs the graph workflow), I want to have the first search pass follow edge direction, so that my route does not run against traffic lanes.

- **Requirement**: REQ-05 | **Points**: 3 | **Needs**: 103 | **Surfaces**: routing
- **Scope**: `pathfinding_lite.py`, `_build_rx_graph`.
- **Tests**: `test_pathfinding_snapshot`, `test_forced_route_and_mask_snapshot` (71; 2 fail today)

```gherkin
# ported test
Scenario: 1. Works
  Given a directed graph whose direct edge is one-way against me
  When a maritime route is calculated
  Then the route uses only permitted directions

# ported test
Scenario: 2. Limits and errors
  Given no permitted path exists
  When a route is calculated
  Then no route is returned instead of one against traffic

# test to add
Scenario: 3. Safety and trust
  Given an undirected graph
  When a route is calculated
  Then the result is the same as before the change

# test to add
Scenario: 4. Quality and states
  Given the Golden Gate graph
  When routes before and after the fix are compared
  Then every difference is explained in the card and listed under Fixed
```

### STORY-106: Export a detailed route to GeoPackage

As a **Route Planner** (runs the graph workflow), I want to export route segments to GeoPackage, so that I can inspect my route in QGIS.

- **Requirement**: REQ-05 | **Points**: 2 | **Needs**: 103 | **Surfaces**: files
- **Scope**: `pathfinding_lite.py`: detailed route export, debug export.
- **Tests**: `test_route_io_snapshot`, `test_export_debug_gpkg_snapshot` (51; 7 fail today)

```gherkin
# ported test
Scenario: 1. Works
  Given a calculated route
  When it is exported to GeoPackage
  Then the file contains readable edge and route layers

# ported test
Scenario: 2. Limits and errors
  Given an unsupported format
  When export is requested
  Then it returns failure, names the supported formats and writes nothing

# ported test
Scenario: 3. Safety and trust
  Given an output path that already holds a debug export
  When a debug export runs again
  Then only that file is replaced and no old layers remain

# ported test
Scenario: 4. Quality and states
  Given edge attributes that are lists or dictionaries
  When the route is exported
  Then they are stored as JSON text and no attribute is lost
```

### STORY-108: Check a release against real PostGIS

As a **Maintainer**, I want to run one documented command against PostGIS and real charts, so that I know a release works before I tag it.

- **Requirement**: REQ-04 | **Points**: 5 | **Needs**: 101, 102, SPIKE-108 | **Surfaces**: tests, database
- **Scope**: `tests/core_integ/` except `test_base_grid_cross_backend`, `data_checks.py`, `tests/TESTS_GUIDE.md`. Document how scripts generate `fine_graph_test_graph.gpkg` and `compare_graphs/*`.
- **Start from** (`SPIKE-108`): the tested recipe in `scrumban-docs/specs/archive/2026-12-20-SPIKE-108/` (`recipe.md` and `recipe/`). Move it into the project and `tests/TESTS_GUIDE.md`, and set `graph_schema` in `config/test_config.yml` to `ngt_source_graph_test`.
- **Known from `SPIKE-108`**:
  - The buffer tests have the schema name `graph` fixed in their SQL. When that query fails they leave PostGIS out and still pass. The Reference Tree versions use the configured schema, but they also ignore a failed query. Fail or skip when PostGIS is configured but the query fails.
  - The two backends agree on 99.8% of the weighted edges. 154 of 97,032 differ at the borders of the coastal zones; 106 of them are in the 12 NM zone in GeoPackage and in no zone in PostGIS. Choose a tolerance or find the cause. `ft_sounding_point` differs on 16 edges: two have 3.0 m and 2.7 m, and on 14 only one backend has a depth, which a tolerance does not cover. Bearings differ by up to 1 degree.
  - `source_id` and `target_id` are empty on all reverse edges in PostGIS (`STORY-113`). `wt_static_sources` is filled only in GeoPackage (`STORY-114`).
  - `check_recipe.py` has no automated tests yet. Add them when it moves into the project.
  - The recipe stops if tests left their own schemas behind. Make it ignore schemas with the comment `ngt-pytest`.
  - `check_recipe.py results` ends with a Python error when `data/enc_west.gpkg` is missing. Show a clear message instead.
  - Keep the names in the `compare` section of `config/test_config.yml`; the Reference Tree's file has other names. Also set `grid_schema` to `ngt_source_grid_test`, so that the safety rules protect it. `ngt_source_routes_test` is protected only by its comment; add it to the protected names.
  - Until `STORY-110` is done, the weights workflow closes all other active sessions, so nothing else may use the database while the recipe runs. Afterwards, remove this warning and the session check from the recipe.
- **Known from `STORY-102`**:
  - Three Reference Tree modules use `require_tag=False`, which no longer exists. `S57Advanced(overwrite=True)` recreates the schema and loses the tag. Create the schema with `pg_test_schema` and convert with `overwrite=False`.
  - If one schema cannot be dropped, the other schemas of that fixture stay until the next run.
  - Two separate integration runs at the same time would use the same schema names.
  - With `--keep-test-schemas`, a later test that uses the same base name replaces the kept schema.
- **Tests**: Integration Tier

```gherkin
# ported test
Scenario: 1. Works
  Given PostGIS, the ENC sets in `data/test_files/` and the generated graphs
  When the documented integration command runs
  Then all tests pass and the result can be attached to the release

# test to add
Scenario: 2. Limits and errors
  Given the generated GeoPackages do not exist
  When I follow the recipe in `TESTS_GUIDE.md`
  Then they are created without undocumented steps

# test to add
Scenario: 3. Safety and trust
  Given the working schema `enc_west` and the recipe schema `ngt_source_graph_test`
  When the Integration Tier runs
  Then their tables are unchanged afterwards

# test to add
Scenario: 4. Quality and states
  Given a run is interrupted
  When the tier runs again
  Then leftover test schemas do not make it fail
```

### STORY-109: Find the failing weight step quickly

As a **Maintainer**, I want to have weight tests grouped by step, so that a failure points to the step that broke.

- **Requirement**: REQ-06 | **Points**: 2 | **Needs**: 102 | **Surfaces**: tests
- **Scope**: `tests/core/weights/` replaces `tests/core/test_weights.py`, without `test_graph_metadata_hooks` (STORY-205).
- **Tests**: 150 tests, all pass today

```gherkin
# ported test
Scenario: 1. Works
  Given the new test package
  When the Unit Tier runs
  Then all 150 tests pass

# test to add
Scenario: 2. Limits and errors
  Given the old file is about to be deleted
  When its tests are mapped to the new package
  Then every covered behaviour has a counterpart, and the mapping is in the card

# test to add
Scenario: 3. Safety and trust
  Given the new weight tests
  When they run without credentials
  Then they open no database connection

# test to add
Scenario: 4. Quality and states
  Given one weight step is deliberately broken
  When the tests run
  Then the failing file name identifies that step
```

## v0.1.7

### STORY-112: Trust the result of `compare_graphs.py`

As a **Maintainer**, I want `compare_graphs.py` to fail only when two graphs really differ, so that I can use its exit code.

- **Requirement**: none (addition, decision 3) | **Points**: 1 | **Needs**: none | **Surfaces**: scripts
- **Problem**: the schema check expects the columns `hazard_score` and `preference_score` (`scripts/compare_graphs.py:78`). They are written only when `smooth_weights` is on, which is off by default (`graph_config.yml:100`), so the script reports failure for every graph with default settings. Keep the check for graphs with smooth weights. It also says that `source_id` and `target_id` are identical when PostGIS has no value in half of the rows (`:358`), and it compares only missing values in the `_sources` columns, so other differences there go unnoticed (`:614`).

```gherkin
Scenario: 1. Works
  Given two matching graphs with default weights, without the two score columns
  When they are compared
  Then every check passes and the exit code is 0

Scenario: 2. Limits and errors
  Given one graph lacks a column that the weights step writes
  When they are compared
  Then the schema check names the column and the exit code is 1

Scenario: 2a. Smooth weights
  Given two graphs with smooth weights, one of them without `hazard_score`
  When they are compared
  Then the schema check names the column and the exit code is 1

Scenario: 2b. Missing values
  Given one graph has no value where the other has one
  When they are compared
  Then the difference is reported, not called identical

Scenario: 2c. Source details
  Given two graphs that name different layers in `wt_static_sources`
  When they are compared
  Then the number of different edges is reported

Scenario: 3. Safety and trust
  N/A - the script only reads graphs

Scenario: 4. Quality and states
  Given graphs made with `weights` and with `weights_open`
  When each pair is compared
  Then both give the same verdict for the same content
```

### STORY-113: Find both ends of every edge in a weighted PostGIS graph

As a **Route Planner**, I want every edge of a directed PostGIS graph to name its start and end node, so that queries by node number also find the reverse edges.

- **Requirement**: none (addition, decision 3) | **Points**: 1 | **Needs**: none | **Surfaces**: backend, database
- **Problem**: `convert_to_directed_postgis` (`graph.py:3022` and `:3039`) adds the reverse edges without `source_id` and `target_id`. In the graph of `SPIKE-108` they are empty on 48,516 of 97,032 edges. GeoPackage fills them.

```gherkin
Scenario: 1. Works
  Given an undirected graph in PostGIS
  When it is converted to a directed graph
  Then every reverse edge has the swapped `source_id` and `target_id` of its forward edge

Scenario: 2. Limits and errors
  Given an undirected graph without these two columns
  When it is converted
  Then the conversion still works

Scenario: 3. Safety and trust
  Given the undirected source graph
  When it is converted
  Then the source tables are unchanged

Scenario: 4. Quality and states
  Given the same graph in GeoPackage and PostGIS
  When both are converted
  Then `source_id` and `target_id` match on all edges
```

### STORY-204: Create a PostGIS grid when layers are missing

As a **Route Planner** (runs the graph workflow), I want to get a grid, or a clear reason, when a chart layer is missing, so that I do not get a `KeyError: 'combined_grid'`.

- **Requirement**: REQ-08, REQ-12 | **Points**: 3 | **Needs**: v0.1.6 | **Surfaces**: routing, database, security
- **Scope**: `s57_data.py`: PostGIS `create_s57_grid`, `select_main_grid_bands`. **New behaviour, not in the Reference Tree**: the workflow stops with a clear message when no grid can be made.
- **Tests**: PostGIS grid tests; new test for the empty result

```gherkin
# test to add
Scenario: 1. Works
  Given `tsslpt` does not exist in the schema
  When a base grid is created
  Then the grid is created from the other layers with a warning

# new behaviour, approved
Scenario: 2. Limits and errors
  Given the main layer is missing or has no data in the area
  When the workflow runs
  Then it stops with a message naming the layer and area, not a `KeyError`

# test to add
Scenario: 3. Safety and trust
  Given a schema or layer name in the configuration that contains SQL
  When a grid is requested
  Then the injected SQL does not run

# test to add
Scenario: 4. Quality and states
  Given the `enc_west` SF to LA area
  When grids before and after are compared
  Then the area difference is recorded, and small islands of a small dataset are kept
```

### STORY-201: Update charts from a list of files

As a **Route Planner** (runs the graph workflow), I want to update a database from an explicit list of cells, so that I can load only the charts I need, including from memory.

- **Requirement**: REQ-07 | **Points**: 3 | **Needs**: v0.1.6 | **Surfaces**: data, files
- **Scope**: `s57_data.py`: `to_s57_paths`, `s57_files=`, `update_from_files`, `save_report=`, cache key fix.
- **Tests**: `test_s57_explicit_files` (7)

```gherkin
# ported test
Scenario: 1. Works
  Given base cells with updates, on disk or in GDAL memory
  When they are converted from an explicit list
  Then the result equals converting their folder

# test to add
Scenario: 2. Limits and errors
  Given an empty file list
  When an update is requested
  Then a warning is logged and the database is unchanged

# test to add
Scenario: 3. Safety and trust
  Given GDAL memory paths
  When they are processed
  Then no chart data is written to the local disk and no report file is created when reports are off

# ported test
Scenario: 4. Quality and states
  Given the existing folder update
  When it runs
  Then its result and report are unchanged
```

### STORY-203: Create a grid from any GeoPackage chart set

As a **Route Planner** (runs the graph workflow), I want to create a grid when some usage bands or layers are missing, so that small harbour chart sets work too.

- **Requirement**: REQ-08 | **Points**: 3 | **Needs**: 204 | **Surfaces**: routing
- **Scope**: `s57_data.py`: `_build_in_memory_grid` shared by GeoPackage and SpatiaLite, `_polygonal_union`.
- **Tests**: `test_base_grid_usage_bands` (28), `test_base_grid_cross_backend`

```gherkin
# ported test
Scenario: 1. Works
  Given charts of usage band 5 only
  When a base grid is created
  Then band 5 is used and a navigable grid is returned

# ported test
Scenario: 2. Limits and errors
  Given optional layers are missing, empty or have no polygons
  When a grid is created
  Then it succeeds and a warning lists skipped and available layers

# ported test
Scenario: 3. Safety and trust
  Given invalid chart polygons
  When a grid is created
  Then they are repaired or skipped without stopping the run

# test to add
Scenario: 4. Quality and states
  Given SF to LA data
  When the grid area is compared before and after
  Then differences are explained in the card
```

### STORY-114: Get the same source details from both backends

As a **Maintainer**, I want the option for source details to work the same in both backends, so that weighted graphs can be compared and contain only what was asked for.

- **Requirement**: none (addition, decision 3) | **Points**: 1 | **Needs**: none | **Surfaces**: backend
- **Problem**: `include_sources` is off by default, and the weights workflow does not set it. PostGIS then names no layers in `wt_static_sources` (`weights.py:7653`). The GeoPackage `mem` mode always creates the column (`weights.py:5145`) and fills it without checking the option (`weight_calculator.py:643`). In the `weights` graphs of `SPIKE-108`, 23,718 of 97,032 edges name layers in GeoPackage and none in PostGIS.
- **Take care**: `WeightsOpen` builds its layer columns from this data (`weights.py:8445`), so it must still be collected there. GeoPackage graphs will no longer name their source layers by default: check the exports in `weight_optimization.py:265` and `:354` and the weight update at `:845`, which skip edges without this column, and add a changelog line.

```gherkin
Scenario: 1. Works
  Given the same graph in GeoPackage and PostGIS
  When static weights are applied with `include_sources` on
  Then `wt_static_sources` names the same layers for each edge

Scenario: 2. Limits and errors
  Given `include_sources` is off
  When static weights are applied
  Then no edge names a layer, in either backend

Scenario: 3. Safety and trust
  N/A - no new input, access or stored personal data

Scenario: 4. Quality and states
  Given `WeightsOpen` with `include_sources` off
  When static weights are applied
  Then its layer columns and all weights are the same as before
```

### STORY-115: Compare chart numbers the same way on every backend

As a **Route Planner** (runs the graph workflow), I want to have numbers stored as text handled the same way in memory, SQLite and PostGIS, so that a clearance or depth is never wrong or lost because of the backend I chose.

- **Requirement**: REQ-03 (addition, decision 5) | **Points**: 2 | **Needs**: none | **Surfaces**: backend, database, data
- **Problem**: `STORY-104` fixed enrichment in memory only.
  - SQLite compares several text attributes of one feature before converting them, so "10" is chosen over "9" (`weights.py:2855`). Text that is not a number, or is empty, becomes 0 (`:2863`).
  - The SQLite depth step also compares raw values (`:2384`), and `float()` should raise an error for text that is not a number (`:2387`; found by reading the code).
  - PostGIS rejects text for a `DOUBLE PRECISION` column. From the code, the error is only logged and the layer is skipped, so its values are missing from the graph.
  - In memory, "-inf" is read as a number and wins the minimum (`_text_to_numbers`, `:1045`).
- **Rule for every backend**: convert each attribute before comparing it. Text that is not a finite number, such as "unknown", "4.5 m", "-inf" or an empty value, becomes missing.
- **Evidence**: the SQLite expressions and the PostGIS error were reproduced with small queries, not a full enrichment run. All local GeoPackage files and PostGIS tables store these attributes as numbers, so no current graph is known to be affected.
- **Tests**: the same cases on all three backends; the PostGIS test uses `pg_test_schema`

```gherkin
Scenario: 1. Works
  Given a bridge with `verclr` "10" and `vercsa` "9" stored as text
  When the edges are enriched in memory, in SQLite and in PostGIS
  Then the edge gets the number 9 on all three

Scenario: 2. Limits and errors
  Given clearances and depths stored as "unknown", "4.5 m", "-inf" or empty text
  When the edges are enriched on each backend
  Then each becomes missing, never 0, and valid values of other features on the edge are still used

Scenario: 3. Safety and trust
  Given a text attribute that contains SQL
  When the edges are enriched on SQLite and PostGIS
  Then it is treated as a value that is not a number, and is never executed

Scenario: 4. Quality and states
  Given a chart set whose attributes are already stored as numbers
  When the same graph is enriched before and after the change
  Then every enriched value is the same
```

### STORY-116: Get a correct summary from `WeightsOpen` on PostGIS

As a **Route Planner** (runs the graph workflow), I want the summary of the dynamic weights to be correct on every backend, so that I can see how many edges my ship cannot use.

- **Requirement**: none (addition, decision 7) | **Points**: 1 | **Needs**: none | **Surfaces**: backend, database
- **Problem**: `WeightsOpen.calculate_dynamic_weights_postgis` counts every edge with a `blocking_factor` above 1 as blocked. `Weights` and the GeoPackage version count from the blocking threshold. With the test graph this gives 4,434 blocked edges instead of 3,908. The summary also has no `max_penalty` and no `edges_directional`.
- **Not affected**: the edges. In `STORY-108`, their factors and final weights match the GeoPackage version within the 2% that the tests allow.
- **Tests**: remove the mark `WRONG_SUMMARY` in `tests/core_integ/test_dynamic_weights_cross_backend.py`. Its two tests fail when the defect is fixed and the mark is still there.

```gherkin
Scenario: 1. Works
  Given the same weighted graph in GeoPackage and PostGIS
  When `WeightsOpen` calculates the dynamic weights
  Then both summaries have the same fields, and the counts differ by 2% at most

Scenario: 2. Limits and errors
  Given an edge with a blocking factor above 1 but below the blocking threshold
  When the summary is made
  Then the edge is not counted as blocked

Scenario: 3. Safety and trust
  N/A - no new input, access or stored personal data

Scenario: 4. Quality and states
  Given the same graph and ship
  When the dynamic weights are calculated before and after the change
  Then every edge has the same factors and final weight
```

### STORY-117: Notice when a weight calculation breaks

As a **Maintainer**, I want the unit tests to fail when a weight calculation or its configuration stops working, so that a change cannot silently alter routes.

- **Requirement**: none (addition, decision 8) | **Points**: 2 | **Needs**: none | **Surfaces**: tests
- **Problem**: these are missing tests, not known defects. On 2026-12-22 each calculation below was broken on purpose in the in-memory version, one at a time. All 311 unit tests related to weights still passed.

| Area | Not checked |
| :--- | :--- |
| Dynamic weights, step mode | Effect of static penalties, static bonuses and the deep-water bonus on the factors |
| Dynamic weights, smooth mode | Effect of the hazard score, including static penalties |
| Static weights | `exp` mode multiplies penalties instead of using the highest |
| Configuration | `max_penalty`, `ukc_restricted_penalty`, `aggr_mode`, and that `static_layers` is used instead of the built-in list |

- **Already checked**: static bonuses in smooth mode, and the choice of the lowest depth.
- **Scope**: tests in `tests/core/weights/`, with expected values calculated by hand. The SQL and PostGIS versions are not part of it; the integration tests compare them with each other.
- **To check**: in smooth mode, the penalty for unknown depth is applied after the limit `max_penalty`; in step mode the limit is applied again afterwards. Such edges are blocked anyway. Decide whether this is intended before a test fixes it.
- **If a test fails on today's code**: stop and decide whether the code or the expected value is wrong. A defect gets its own story.

```gherkin
Scenario: 1. Works
  Given edges with a known static penalty, static bonus or depth
  When the dynamic weights are calculated in step mode and in smooth mode
  Then the factors equal the values calculated by hand

Scenario: 2. Limits and errors
  Given a configuration with other values for `max_penalty`, `ukc_restricted_penalty`, `aggr_mode` or `static_layers`
  When the weights are calculated
  Then the result follows the configuration, not the built-in values

Scenario: 3. Safety and trust
  N/A - only tests with made-up data; no database, no new input

Scenario: 4. Quality and states
  Given one calculation from the table is deliberately broken
  When the unit tests run
  Then a test in the file for that step fails
```

### STORY-202: Keep every feature when charts update

As a **Route Planner** (runs the graph workflow), I want to have updates add missing layers and remove withdrawn charts, so that my database matches the current chart set.

- **Requirement**: REQ-07 | **Points**: 3 | **Needs**: 201 | **Surfaces**: data, database
- **Scope**: `s57_data.py`: `_ensure_dest_layer`, `delete_encs`.
- **Tests**: Update tests in `core_integ`; new unit tests where none exist

```gherkin
# ported test
Scenario: 1. Works
  Given an update with an object class not yet in the database
  When it is applied
  Then the layer is created and its features are stored

# test to add
Scenario: 2. Limits and errors
  Given a chart name that is not in the database
  When deletion is requested
  Then nothing is deleted and no error is raised

# test to add
Scenario: 3. Safety and trust
  Given a chart name containing quotes or SQL
  When deletion is requested
  Then it is treated as a plain name and no other chart is affected

# test to add
Scenario: 4. Quality and states
  Given GeoPackage, SpatiaLite and PostGIS
  When one chart is deleted
  Then only its features and version record are removed on each
```

### STORY-205: See how a GeoPackage graph was made

As a **Route Planner** (runs the graph workflow), I want to read the vessel, settings and versions stored with a graph, so that I can trust and reproduce its weights.

- **Requirement**: REQ-09 | **Points**: 3 | **Needs**: 109 | **Surfaces**: data
- **Scope**: `graph_metadata.py`, `weights.py` hooks, `WeightCalculator.get_settings`, `graph.py` load.
- **Tests**: `test_graph_metadata` (27), `test_graph_metadata_hooks` (21)

```gherkin
# ported test
Scenario: 1. Works
  Given a GeoPackage graph that went through all weight steps
  When it is loaded
  Then its metadata shows each step's vessel, settings and software versions

# ported test
Scenario: 2. Limits and errors
  Given a graph made before v0.1.7
  When it is loaded
  Then its metadata is empty and loading succeeds

# ported test
Scenario: 3. Safety and trust
  Given database credentials and full file paths were used
  When metadata is written
  Then it contains no credentials and only file names, not paths

# ported test
Scenario: 4. Quality and states
  Given metadata cannot be written
  When a weight step finishes
  Then the weights are kept and a warning is logged
```

### STORY-111: Get one regular grid from a large PostGIS graph

As a **Route Planner**, I want a large graph made in PostGIS to have the same regular grid as a small one, so that routes do not depend on the backend or on how the area was split.

- **Requirement**: none (addition, decision 3) | **Points**: 3 | **Needs**: `SPIKE-108` | **Surfaces**: backend, database
- **Problem**: above 50,000 possible points, `_create_grid_graph_subdivided` (`s57_data.py`) splits the area into regions, and each region starts its own grid. In the San Francisco to Los Angeles graph, 312,005 of 372,893 nodes are off the common grid, with four different row positions and four different column positions. GeoPackage makes one grid.

```gherkin
Scenario: 1. Works
  Given an area with more than 50,000 possible points
  When the base graph is created in PostGIS
  Then all nodes lie on one grid, as in GeoPackage

Scenario: 2. Limits and errors
  Given the same area just below and just above the limit
  When both graphs are created
  Then their nodes are the same

Scenario: 3. Safety and trust
  Given the chart schema
  When a large graph is created
  Then the chart schema is unchanged

Scenario: 4. Quality and states
  Given the San Francisco to Los Angeles area
  When the graph is created with the fix
  Then it takes no more than 10% longer than before
```

### STORY-209: Keep the port list in PostGIS

As a **Route Planner** (runs the graph workflow), I want to save and load ports in PostGIS, so that database tools can use the same port list.

- **Requirement**: REQ-11, REQ-12 | **Points**: 3 | **Needs**: v0.1.6 | **Surfaces**: database, security
- **Scope**: `port_utils.py`, `port_schema` in `workflow_config.yml`, `port_utils.ipynb`. Not the mock rows in `custom_ports.csv`.
- **Tests**: `test_port_utils` (23), `test_port_postgis_roundtrip`

```gherkin
# ported test
Scenario: 1. Works
  Given the World Port Index and custom ports
  When they are saved and loaded
  Then names, positions and count are the same

# ported test
Scenario: 2. Limits and errors
  Given an empty, too long or invalid schema name
  When saving is requested
  Then it is rejected before connecting

# ported test
Scenario: 3. Safety and trust
  Given a schema name containing SQL
  When saving is requested
  Then it is rejected and no statement runs

# ported test
Scenario: 4. Quality and states
  Given the database fails while saving
  When the error occurs
  Then it is logged and raised to the caller, never hidden
```

### STORY-206: See how a PostGIS graph was made

As a **Route Planner** (runs the graph workflow), I want to read the same metadata for a PostGIS graph, so that both backends are equally traceable.

- **Requirement**: REQ-09, REQ-12 | **Points**: 2 | **Needs**: 205 | **Surfaces**: database, security
- **Scope**: `graph_metadata.py`: PostGIS read and write. Confirm or fix the table name at line 228.
- **Tests**: PostGIS cases of the metadata tests; new Integration Tier check

```gherkin
# test to add
Scenario: 1. Works
  Given a weighted PostGIS graph
  When its metadata is read
  Then it has the same entries as the GeoPackage version

# ported test
Scenario: 2. Limits and errors
  Given a graph without a metadata table
  When metadata is read
  Then the result is empty, not an error

# ported test
Scenario: 3. Safety and trust
  Given a graph or schema name containing quotes or SQL
  When metadata is read or written
  Then the name is rejected before any query runs

# ported test
Scenario: 4. Quality and states
  Given a step is run twice
  When metadata is read
  Then it shows only the latest run of that step
```

### STORY-207: Open and save RTZ routes

As a **Route Planner** (runs the graph workflow), I want to read and write RTZ 1.0 and 1.2 routes, so that I can exchange routes with ship navigation systems.

- **Requirement**: REQ-10 | **Points**: 5 | **Needs**: v0.1.6 | **Surfaces**: files, security
- **Scope**: `rtz_schema.py`, `route_utils.py` (read, write, list, `RTZ` class), `data/RTZ_*`, `tests/data/rtz/`, `documentation/api/index.md`. Declare `defusedxml` in `requirements.in`.
- **Tests**: `test_rtz_schema` (31), `test_route_utils_gaps` (47), read/write part of `test_route_utils` (58)

```gherkin
# ported test
Scenario: 1. Works
  Given the sample RTZ 1.0 and 1.2 files
  When each is read, saved and read again
  Then waypoints, legs, schedules and extensions are the same

# ported test
Scenario: 2. Limits and errors
  Given a file that is not valid RTZ or has an impossible position
  When it is read
  Then it is rejected with a message naming the problem

# test to add
Scenario: 3. Safety and trust
  Given an RTZ file with an entity expansion or external entity attack
  When it is read
  Then it is refused, using the declared `defusedxml` dependency

# ported test
Scenario: 4. Quality and states
  Given a folder with one damaged file
  When routes are listed
  Then valid routes are listed and the damaged file is reported
```

### STORY-208: See a route as a table and a corridor

As a **Route Planner** (runs the graph workflow), I want to view waypoints as a table and the cross-track corridor as an area, so that I can check the route and its safety limits.

- **Requirement**: REQ-10 | **Points**: 2 | **Needs**: 207 | **Surfaces**: data
- **Scope**: `route_utils.py`: `route_to_dataframe`, `format_dm_coordinate`, `route_to_xtd_corridor`.
- **Tests**: Remaining part of `test_route_utils`

```gherkin
# ported test
Scenario: 1. Works
  Given a route with different port and starboard limits
  When the corridor is created
  Then its width on each side matches each leg

# ported test
Scenario: 2. Limits and errors
  Given a route without limits, or with duplicate waypoints
  When the corridor is requested
  Then it returns none or a valid shape, never an invalid one

# test to add
Scenario: 3. Safety and trust
  Given text from an imported route file
  When the table is created
  Then it is kept as plain text and not interpreted

# ported test
Scenario: 4. Quality and states
  Given a position at the edge of a degree
  When it is shown in degrees and minutes
  Then it never shows 60 minutes
```

### STORY-210: Keep routes in PostGIS

As a **Route Planner** (runs the graph workflow), I want to save, list and load routes in PostGIS, so that I can keep route revisions in one place.

- **Requirement**: REQ-10, REQ-12 | **Points**: 3 | **Needs**: 207, 209 | **Surfaces**: database, security
- **Scope**: `route_utils.py`: save, load and list in PostGIS; `route_utils.ipynb`.
- **Tests**: Save, load and list parts of `test_route_postgis` (46 in total with STORY-211), `test_route_postgis_roundtrip`

```gherkin
# ported test
Scenario: 1. Works
  Given an RTZ route
  When it is saved and loaded
  Then waypoints and legs equal the original, and vendor extensions are removed unless I ask to keep them

# ported test
Scenario: 2. Limits and errors
  Given a route that was already saved
  When a changed version is saved
  Then a new revision is kept and the earlier one is still available

# ported test
Scenario: 3. Safety and trust
  Given route names and table names containing SQL
  When they are saved
  Then table names are rejected and route names are stored as plain text

# ported test
Scenario: 4. Quality and states
  Given no routes are stored
  When routes are listed
  Then an empty list is returned
```

### STORY-211: Check chart depths along a route

As a **Route Planner** (runs the graph workflow), I want to get charted depths for waypoints, legs and the corridor, so that I can spot shallow water before sailing.

- **Requirement**: REQ-10, REQ-12 | **Points**: 3 | **Needs**: 208, 209 | **Surfaces**: database, security
- **Scope**: `route_utils.py`: `lookup_port_at` and the three depth queries.
- **Tests**: Port lookup and depth parts of `test_route_postgis`

```gherkin
# ported test
Scenario: 1. Works
  Given a route crossing known depth areas
  When depths are requested
  Then each leg returns the shallowest depth from the most detailed chart available

# ported test
Scenario: 2. Limits and errors
  Given a leg with no chart coverage
  When depths are requested
  Then depth is shown as unknown, never as zero or safe

# test to add
Scenario: 3. Safety and trust
  Given a chart schema name containing SQL
  When depths are requested
  Then it is rejected before any query runs

# ported test
Scenario: 4. Quality and states
  Given a depth layer is missing
  When depths are requested
  Then it is skipped and the other depth layers are used
```
