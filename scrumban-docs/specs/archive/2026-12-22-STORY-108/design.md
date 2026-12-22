# Technical Design: [STORY-108]

## 1. Interface Contract (locked before parallel work starts)

**Commands**

| Command | Purpose |
| :--- | :--- |
| `bash scripts/build_test_graphs.sh` | Create the test graphs. Needed once, and again after a change that affects graphs |
| `python scripts/check_test_graphs.py prerequisites`, `prepare` or `results` | The checks of the recipe. `sessions` is removed: since `STORY-110`, the weights workflow no longer closes other sessions |
| `pytest -m integration -p no:randomly --basetemp=output/pytest-tmp tests/core_integ` | The release check, one test at a time, as today. `TESTS_GUIDE.md` shows how to save the result to a file |

**Test configuration** (`config/test_config.yml`, section `postgis`)
- `graph_schema`: `ngt_source_graph_test`; `grid_schema`: `ngt_source_grid_test`; new `route_schema`: `ngt_source_routes_test`.
- Every `*_schema` name there is protected by `_pg_safety.py`, so tests can neither create nor drop these schemas.
- The names in the `compare` section stay as they are.

**Fixtures** (`tests/core_integ/conftest.py`, from the Reference Tree)
- Tests read the source graph and write only to copies in `graph_<worker>_test` and `grid_<worker>_test`.
- Copies include indexes, and statistics are updated (`LIKE ... INCLUDING ALL`, then `ANALYZE`).
- `postgis_engine_optional` returns `None` only when no database is configured or reachable. If there is an engine, a database error reaches the test.
- `drop_test_schema` keeps refusing schemas without the tag. The Reference Tree option `require_tag=False` is not ported.

**Protection check**: runs once, before the first and after the last test. It records row count and content checksum of every table in the schemas named in both configuration files. This took about 10 s each time in the trial. On a difference the run fails and names the tables. Other work in these schemas during a run also counts as a difference; the message says so.

**Row counts in `weights.py`**: five places read `cursor.rowcount` after an `UPDATE` that starts with `WITH`; Python's `sqlite3` returns `-1` there. They use `SELECT changes()` instead, read after the commit, which does not reset it. The SQL that calculates weights does not change.

**`get_layer` for layers without geometry** (`s57_data.py`)

| Case | Today | After |
| :--- | :--- | :--- |
| `dsid`, `c_aggr`, `c_asso` from PostGIS | `ValueError` | `pandas.DataFrame` without a geometry column |
| The same through `ENCDataFactory` from GeoPackage | `AttributeError` | The same table, with the same column names |
| `dsid` filtered by `US3CA52M` | No rows, because the layer stores `US3CA52M.000` | The row of that chart |
| Layers with geometry, unknown layers | `GeoDataFrame` | Unchanged |

**Chart names**: the import already cleans them. `_extract_file_info` removes `.000`, and features are stamped with the clean name. The `dsid` table keeps the original name with `.000`, and the updater depends on that. Neither the import nor the stored values change. Only the chart filter of `get_layer` is adjusted: for `dsid` it accepts the clean name as well as the original one.

Whether a table has geometry is read from the database, not from a fixed list of names.

**Lists of numbers in SpatiaLite**: GDAL stores them there as `JSONINTEGERLIST`, and `fiona` leaves such columns out (`ffpt_rind`, `mask`, `name_rcid`, `name_rcnm`, `ornt`, `usag`). `get_layer` reads them with a second query and returns lists, as from GeoPackage and PostGIS. Rows are matched by the row id that `fiona` reports, not by their order. The stored data does not change.

**Known defect left in place**: the summary of `WeightsOpen` on PostGIS is wrong (`STORY-116`). Two tests are marked `xfail(strict=True)`, so they fail when it is fixed. The tests of the edges use the limit from the configuration instead of the summary.

**Waiting for the disk**: the chart updater commits every small change. The integration tests set `OGR_SQLITE_SYNCHRONOUS=OFF`, as a unit test already does. In the first run without it, the file format test took 47 minutes; with it, 2.5 minutes. The product is not changed.

## 2. Data, Security & Failure Notes
- **Real data**: `enc_west`, `graph`, `grid` and `routes` are only read. The library's default for `grid_schema` is `grid`, so every test that applies static weights in PostGIS must pass the test schema.
- **Trust boundary**: the user's own database. Credentials stay in `.env` and must not appear in the saved result.
- **Deleting**: tests drop only tagged schemas that end in `_test`. The recipe drops only its own three schemas.
- **Interrupted runs**: the next run replaces leftover tagged schemas of the same name. The recipe ignores schemas tagged `ngt-pytest`.
- **Memory**: large test files go to `tests/core_integ/test_output/` and `output/pytest-tmp/` on disk, not to `/tmp`, which is held in memory on many Linux systems. The tests run one at a time: in the trial, nine parallel parts used up the 7.75 GB that Docker Desktop has for all containers, and a PostgreSQL process was stopped.
- **Limit**: two separate runs at the same time would use the same schema names. `TESTS_GUIDE.md` says so.
- **Changed Unit Tier tests**: `test_suite_selection.py` expects the five files to be switched off, the script `real_test_s57_converter.py`, and the text `Data file not found`. `test_pg_safety.py` checks the protected names.
- **Tolerance**: 2% as in the Reference Tree. The known differences of `SPIKE-108` are far below it (0.16% of the final weights).

- **Time**: the parts measured in the trial add up to about 40 minutes for one release check. Agent estimate: 2 full runs (80 min), 1 recipe run (6 min), single modules during development (about 40 min) and writing (about 55 min), about 180 minutes.

## 3. Verification Command
1. Board check: `ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils` (limit 300 s)
2. Release check: the integration command above. The board check does not include it, so its result is recorded in `tasks.md`
