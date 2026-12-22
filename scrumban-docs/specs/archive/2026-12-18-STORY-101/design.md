# Technical Design: [STORY-101]

## 1. Interface Contract (locked before parallel work starts)

No public function, CLI flag or file format changes.

| File | Change |
| :--- | :--- |
| `requirements.in` | `sqlalchemy>=2.0.42,<2.1` |
| `requirements.txt` | Recompiled with `uv pip compile requirements.in -o requirements.txt`, without `--upgrade`, so that only SQLAlchemy changes |
| `environment.yml` | `pandas>=2.3,<4` |
| `install.md` | Verification step that runs `pytest tests/core/test_environment_versions.py`; note on why the two layers must match |
| `graph.py` | `EdgeCleaner` uses the existing `PerformanceMetrics`, which has the `start_timer` and `end_timer` methods it calls |
| `weights.py` | Raises `sqlite3.OperationalError`, matching the exception type used in the rest of the module |
| `geometry_utils.py`, `port_utils.py` | `ENCDataFactory` and `Engine` imported under `TYPE_CHECKING`, which avoids a circular import; `BaseGeometry` imported normally |

**Version check (test code only).** A helper in `test_environment_versions.py` takes pandas' declared requirements and the installed versions, and returns a list of problems. It reads the requirements from package metadata, including the `postgresql` and `sql-other` extras, so it follows pandas when pandas is upgraded. It covers everything pandas always requires (today NumPy and python-dateutil, plus tzdata on some platforms) and the two optional packages this project needs, SQLAlchemy and psycopg2 (installed as `psycopg2-binary`). The test file does not import pandas, NumPy or SQLAlchemy at the top, so a missing package is reported instead of stopping the file. Message format:

`SQLAlchemy 2.0.41 is installed, but pandas 3.1.2 requires >=2.0.42`

**Engine check.** Writes and reads a small table through `create_engine("sqlite://")` with `pd.read_sql`.

## 2. Data, Security & Failure Notes

- **PostGIS workflow writes by default.** With `config/workflow_config.yml` it replaces `base_graph` in the `graph` schema and writes to `grid` and `routes`. The acceptance run uses its own config file in `output/` (git-ignored) with the schemas `story101_graph_test`, `story101_grid_test` and `story101_routes_test`. `enc_west` is only read. Before running, check that these three schemas do not exist yet; afterwards, drop only these three.
- **Unchanged data is proven, not assumed.** Record table names and row counts in `graph`, `grid`, `routes` and `enc_west` before and after. Compare the size and hash of `data/enc_west.gpkg` too.
- **No silent fallback.** PostGIS graph creation falls back to memory on any error and only logs a warning. The acceptance run must therefore check the log: it contains `Database-side grid subgraph created` and does not contain `Falling back to memory-based`.
- **Environments.** The acceptance run uses a new environment, `nautical-story101`. The install guide names `nautical`, so pass `-n nautical-story101` and change nothing else. SQLAlchemy 2.0.41 is tested from a separate folder placed on `PYTHONPATH`. `nautical` is never modified.
- **Plain `pytest` is not safe yet** (STORY-102). Run only `tests/core` and `tests/utils`.
- **Credentials.** The new tests read no `.env` and open no network connection. No credentials go into the card, the logs attached to it or the config.

## 3. Verification Command

`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's `checks_cmd`. The acceptance run is manual; its results are recorded in this file under "Evidence".

Workflow commands, both with `--skip-fine --skip-weighting --skip-pathfinding` and a separate `--output-dir`:
- `python scripts/maritime_graph_postgis_workflow.py --config output/story101/workflow_config.yml`
- `python scripts/maritime_graph_geopackage_workflow.py --config output/story101/workflow_config.yml`

## 4. Evidence

Measured 2026-12-18.

**Failure shown on SQLAlchemy 2.0.41 with pandas 3.1.2** (separate folder on `PYTHONPATH`): 2 failed, 9 passed.
- `AttributeError: 'Engine' object has no attribute 'cursor'`
- `SQLAlchemy 2.0.41 is installed, but pandas 3.1.2 requires >=2.0.42`

On 2.0.42, the lowest version allowed, and on 2.0.59, all unit tests pass.

**Crashes shown before the fix**: `NameError: name 'PerformanceTracker' is not defined`, and `NameError: name 'OperationalError' is not defined`.

**Changed pins**: only `sqlalchemy` 2.0.41 -> 2.0.59.

**Quality check**: no lint errors; 362 tests pass in `nautical`: the 349 existing tests (348 passed before, 1 corrected) and 13 new ones. The fresh environment was tested before audit round 1, with 359 tests, all passing; round 2 added 3 tests and changed no library code or version pin.

**Fresh environment** `nautical-story101`, built by the install guide: Python 3.11.18, GDAL 3.10.3, pandas 3.1.2, SQLAlchemy 2.0.59, NumPy 2.4.6, GeoPandas 1.2.1.

**San Francisco to Los Angeles base graph**, default settings (0.3 NM spacing, 54 charts):

| Backend | Nodes | Edges | Base route | Time |
| :--- | --: | --: | --: | --: |
| GeoPackage | 371,849 | 1,480,315 | 400.29 NM | 67 s |
| PostGIS | 372,893 | 1,489,904 | 400.52 NM | 142 s |

Both logs contain `Database-side grid subgraph created`, and neither contains a fallback message. The two graphs differ slightly (0.3% of nodes, 0.6% of edges). That is outside this card, but SPIKE-108 expects matching counts and must explain it.

**Working data**: 282 tables and sequences and `data/enc_west.gpkg` are identical before and after, comparing row counts, write counters, storage IDs and the file hash. The schemas `graph`, `grid` and `routes` did not exist before the run and still do not. The three test schemas and the environment were removed.

**Audit round 1**: both auditors asked for changes to the version check. A missing SQLAlchemy stopped the test file instead of being reported, and python-dateutil was not checked. Both are fixed, with tests that failed first.
