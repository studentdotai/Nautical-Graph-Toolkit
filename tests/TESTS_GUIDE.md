# Tests

## Structure

| Directory | Marker (automatic) | Contents |
|---|---|---|
| `tests/core/` | `unit` | Core modules, mocked dependencies |
| `tests/utils/` | `unit` | Utility modules, the test safety rules and the test selection |
| `tests/core_integ/` | `integration` | Real S-57 data and PostGIS |

Markers come from the directory (`tests/conftest.py`), so new tests do not need
`@pytest.mark.unit` or `@pytest.mark.integration`.

## Running Tests

```bash
# Unit tests only, in random order. This is safe: no database is used.
pytest
pytest -n auto                          # in parallel

# Repeat a failure that depends on the order
pytest -p randomly --randomly-seed=<seed printed in the header>

# Integration tests: one at a time, in a fixed order
pytest -m integration -p no:randomly tests/core_integ

# Coverage of the unit tests (settings are in pytest.ini)
pytest -n auto --cov
pytest -n auto --cov --cov-report=html:output/htmlcov
```

Naming a folder is not enough to run integration tests: `-m integration` is always needed.
Other marker options, such as `-m "not slow"`, do not add them either.

## Integration Tests

They use the database in `.env` and the files named in `config/test_config.yml`.
A test skips, and says why, when the database or a file is missing.

### Prepare the data (once)

All commands run from the project folder in the `nautical` environment, with `DB_*` set in `.env`.

1. Unpack the charts. Both archives are in the repository (`7z x <archive> -o<folder>` works as well):

   ```bash
   mkdir -p data/test_files/ENC_SET_TEST data/test_files/ENC_UPDATE_TEST
   bsdtar xf data/ENC_SF_LA_SET.7z --strip-components 1 -C data/test_files/ENC_SET_TEST
   bsdtar xf data/ENC_ROOT_UPDATE_SET.7z -C data/test_files/ENC_UPDATE_TEST
   ```

2. Import the 47 charts into PostGIS and into a GeoPackage. Skip this if `enc_west` and `data/enc_west.gpkg`
   already hold these charts; step 3 checks it.

   ```bash
   python scripts/import_s57.py --mode advanced --input-path data/test_files/ENC_SET_TEST --output-format postgis --schema enc_west
   python scripts/import_s57.py --mode advanced --input-path data/test_files/ENC_SET_TEST --output-format gpkg --output-dir data --schema enc_west
   ```

3. Check that nothing is missing. This changes nothing:

   ```bash
   python scripts/check_test_graphs.py prerequisites
   ```

4. Build the test graphs. This takes about 6 minutes and needs 3 GB of free disk space:

   ```bash
   bash scripts/build_test_graphs.sh
   ```

   Repeat it after a change that affects graphs or weights. It can be run at any time, also after a failed
   run, and replaces only its own files and schemas. If a step fails, it names the log.

| Result of step 4 | Nodes | Edges | GeoPackage | Tables in `ngt_source_graph_test` |
| :--- | :-: | :-: | :--- | :--- |
| Undirected | 12,461 | 48,516 | `data/test_files/fine_graph_test_graph.gpkg` | `fine_graph_test_graph_nodes`, `_edges` |
| Weighted, `weights` | 12,461 | 97,032 | `data/compare_graphs/test_graph_directed_mem_v22w.gpkg` | `test_graph_directed_postgis_v22w_nodes`, `_edges` |
| Weighted, `weights_open` | 12,461 | 97,032 | `data/compare_graphs/test_graph_directed_mem_v22o.gpkg` | `test_graph_directed_postgis_v22o_nodes`, `_edges` |

The build ends with a comparison of the weighted graphs, for information only. It always shows `[FAIL] schema` and
`[WARN] dtypes`; both are mistakes in `compare_graphs.py` (`STORY-112`).

The build stops if the charts changed since the last build, because an earlier run could be the cause. If you
changed them yourself, run `python scripts/check_test_graphs.py prepare --accept-changes` once and build again.

### Check a release

```bash
mkdir -p output
set -o pipefail
pytest -m integration -p no:randomly --basetemp=output/pytest-tmp tests/core_integ 2>&1 | tee output/release-check.txt
```

On 2026-12-21 it ran 277 tests in 37 minutes: 267 passed, 8 skipped and 2 failed as expected (`xfailed`).
The database used at most 4.6 GB. Attach `output/release-check.txt` to the release.

- All tests must pass. The only allowed skips are listed at the end of the output and concern checks that do
  not apply to one variant. A skip that names missing data or a missing database means the check is not complete.
- A PostGIS query that fails makes its test fail.
- Before and after the run, the content of all schemas named in `config/workflow_config.yml` and
  `config/test_config.yml` is compared. If it differs, the run ends with an error that names the tables. Do
  not use these schemas for other work during a run, because that counts as a difference too.
- Do not start two runs at the same time: they would use the same schema names. Do not use `-n`: parallel
  tests can use up the memory of the database, and PostgreSQL then stops.
- After an interrupted run, just start again. Leftover test schemas are replaced.

### Known differences between the backends

They are far below the 2% that the tests allow (5% for rings around land):

- 154 of 97,032 edges have another final weight, because they are placed in another coastal zone.
- 16 edges have another sounding depth, or a depth in only one backend.
- `source_id` and `target_id` are empty on reverse edges in PostGIS (`STORY-113`), and layer names are missing
  in `wt_static_sources` there (`STORY-114`).
- The summary of `WeightsOpen` on PostGIS counts too many blocked edges and has no `max_penalty` (`STORY-116`). Two
  tests are therefore shown as `xfailed`. They fail as soon as the defect is fixed; then remove their mark.

### Test files

| File | What it checks |
| :--- | :--- |
| `test_s57_converter.py` | Conversion per chart and per layer, to GeoPackage and PostGIS |
| `test_deep_s57_converter.py` | Import, comparison and chart updates in all three formats |
| `test_enc_factory.py` | Every chart layer has the same content in all three formats |
| `test_convert_to_directed_real.py` | Undirected to directed graph |
| `test_enrich_features_cross_backend.py` | Chart features on edges |
| `test_static_weights_cross_backend.py`, `test_directional_weights_cross_backend.py`, `test_dynamic_weights_cross_backend.py` | The three kinds of weights in all backends |
| `test_buffer_methods.py`, `test_buffer_geometry_utils.py`, `test_buffer_land_geometry_utils.py` | Buffers around features and land |
| `test_bearing_cross_backend.py` | Bearings of edges |
| `test_working_schema_check_postgis.py` | The check of the working schemas notices changes |
| `test_chart_attributes_postgis.py`, `test_weights_workflow_sessions_postgis.py` | List attributes, and other database sessions during weighting |

### PostGIS test schemas

New integration tests must create schemas only through the `pg_test_schema("<base>")` fixture
(or `pg_session_schema` for a whole session). The rules are in `tests/_pg_safety.py`:

- Names have the form `<base>_<worker>_test`, for example `ports_main_test`. Any other ending, a system
  schema, a schema named in `workflow_config.yml` or `test_config.yml`, or a name over 63 characters is refused.
- A name can be used by only one fixture at a time.
- New schemas are tagged with the comment `ngt-pytest`. Cleanup drops only tagged schemas.
- An existing schema without the tag is never reused or dropped. Convert charts with `overwrite=False` into a schema
  from the fixture; `overwrite=True` recreates it without the tag.
- `--keep-test-schemas` or `KEEP_TEST_OUTPUT=1` keeps the schemas for inspection.

## Unit Test Details

### Real chart snapshots (after an upgrade)

Some unit tests compare today's results with recorded data from two NOAA charts of the Golden Gate, in
`tests/data/snapshots/` (its `README.md` describes each file). They need no database:

| Test file | What it compares |
|---|---|
| `core/test_s57_gdal_contract.py` | Reading, converting and updating the original charts |
| `core/test_enc_factory_snapshot.py` | Reading layers from a converted chart |
| `core/test_weight_calculator_snapshot.py` | Edge weights of a real run |
| `core/test_pathfinding_snapshot.py`, `core/test_route_direction.py` | Route search, and that it follows edge direction |
| `core/test_forced_route_and_mask_snapshot.py` | Routes through waypoints, land and channel mask, rounded corners |
| `core/test_route_io_snapshot.py`, `core/test_route_export.py` | Saving a route to GeoPackage, GeoJSON and CSV |
| `core/test_export_debug_gpkg_snapshot.py` | Debug GeoPackage of the three search passes |
| `utils/test_geometry_utils_snapshot.py` | Buffers and route slices |
| `core/test_snapshot_integrity.py` | File hashes, chart counts made without GDAL, one weight calculated by hand |

If one fails after an upgrade of GDAL, Python or a library:

1. "Snapshot file does not match" or "is missing" means the file is damaged. Restore it from git.
2. Otherwise the upgrade changed a result. Read the library's release notes and decide whether the new result is right.
3. If it is wrong, do not upgrade yet, or fix the code. If it is right, change the expected value in the same
   commit and say why. Never replace snapshot files just to make a test pass.

### Weights: which step failed?

`tests/core/weights/` has one file per step. If a step stops working, its file fails:

| Failing file | Step |
|---|---|
| `test_base_weights.py` | Loading the configuration and its layer list, tier rules, checks of vessel and environment values |
| `test_enrichment.py` | Chart features on edges |
| `test_static_weights.py` | Static blocking, penalty and bonus; buffers |
| `test_dynamic_weights.py` | Dynamic weights and smooth mode |
| `test_zone_penalties.py` | Penalties for zones around land |
| `test_weights_open.py` | Extra columns of `WeightsOpen` |
| `test_postgis_table_manager.py` | SQL for temporary PostGIS tables (no database needed) |

Files whose tests use the result of that step can fail too. If several files fail, start with the first one in
this list: `test_base_weights.py`, `test_static_weights.py`, `test_dynamic_weights.py`, then the others.

A wrong or missing value in `graph_config.yml` can also fail the file of the step that uses it, for example
`test_zone_penalties.py` for the zone penalties.

### GraphConfigManager (13 tests)
- Configuration file loading and validation
- Simple and nested value retrieval
- Value modification operations
- Error handling (missing files, invalid paths)
- YAML format preservation

### S57Classifier (36 tests across 7 classes)
1. **NavClassEnum** (3) - Enum values, names, cardinality
2. **Initialization** (2) - Database loading, common object verification
3. **Classification Retrieval** (9) - Dictionary format, fields, case-insensitivity
4. **Traversability** (6) - Safe/caution/dangerous object assessment
5. **Cost Factor** (5) - Risk multiplier calculation, infinite cost for dangers
6. **Classification Details** (4) - Specific object properties (fairway, wreck, TSS, light)
7. **Boundary Conditions** (4) - Empty strings, whitespace, long acronyms, special characters
8. **Database Integrity** (3) - All entries valid, well-known objects retrievable

### S57Utils (6 tests)
- Attributes DataFrame loading and validation
- Objects DataFrame loading and validation
- Properties DataFrame loading and validation
- Content verification (not empty, required columns)
