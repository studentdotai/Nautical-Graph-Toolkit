# Technical Design: [STORY-102]

## 1. Interface Contract (locked before parallel work starts)

No library code changes. The test commands become:

| Command | Runs |
| :--- | :--- |
| `pytest` | Unit tests, random order |
| `pytest -n auto` | The same, in parallel |
| `pytest -m integration -p no:randomly tests/core_integ` | Integration tests, one at a time, fixed order |
| `... --keep-test-schemas` or `KEEP_TEST_OUTPUT=1` | Keeps the test schemas for inspection |

**Ported from the Reference Tree**: `pytest.ini`, `tests/conftest.py`, `tests/_pg_safety.py`, `tests/_test_config.py`, `tests/core/conftest.py`, `tests/utils/conftest.py`, and the test files listed in the backlog.

**Adapted while porting**
- `tests/conftest.py`: leave out the snapshot fixtures, which need files from STORY-103. List only integration modules that exist.
- `tests/utils/conftest.py`: leave out the RTZ and port fixtures, which need v0.1.7 code. STORY-207 and STORY-209 add them.
- `test_pg_safety.py`: take the expected schema names from this project's config instead of fixed Reference Tree names.
- `config/test_config.yml`: add the `integration` section and the chart paths under `data/test_files`. Leave the `compare` section as it is: the files it names do not exist, and SPIKE-108 decides their names.
- `tests/core_integ/conftest.py`: remove `postgis_db_params` and `keep_test_output`, so that the shared versions apply. The shared one skips when the database cannot be reached.
- `tests/utils/__init__.py`: new; needed for importing `tests._pg_safety`.

**Unchanged file names**: `real_test_*.py` and `deep_test_*.py` keep their names. A normal run does not find them; when one is named, its tests are skipped. STORY-108 replaces them.

**Guard for old tests (addition to the story)**: `tests/core_integ/conftest.py` lists these files and marks their tests as skipped, with the reason "writes to PostGIS without the test schema rules; replaced by STORY-108":
`test_enc_factory.py`, `test_convert_to_directed_real.py`, `test_enrich_features_cross_backend.py`, `test_static_weights_cross_backend.py`, `test_buffer_land_geometry_utils.py`.
The skip mark is evaluated before any fixture runs. The whole file is skipped, including its GeoPackage tests, because that is simpler to check. There is no option to switch the guard off; STORY-108 removes each entry when it replaces the file.

**Found during development**
- `-m` on the command line replaces the default in `pytest.ini`, so `pytest -m "not slow"` still selected integration tests. `tests/conftest.py` now leaves them out unless `-m` names `integration`.
- `test_buffer_methods.py` created an empty graph file when the real one was missing, and `test_buffer_geometry_utils.py` then failed instead of skipping. Both now use the paths from `test_config.yml`, and the file is no longer created.

- **Changes after audit round 1**
  - Schema names are matched in full, so a trailing newline is refused, and names over 63 characters are refused because PostgreSQL would shorten them.
  - A schema name can be used by only one fixture at a time. Before, a second fixture with the same name dropped the first one's schema.
  - `drop_test_schema` no longer has the Reference Tree's `require_tag=False` option, which could drop an untagged schema. **STORY-108**: three Reference Tree modules use that option and must be adapted when they are ported.
  - Tests in the manual scripts are skipped when a script is named.

**Dependencies**: `pytest-cov`, `pytest-randomly` and `pytest-xdist[psutil]` in `requirements.in`. A trial compile adds `coverage`, `execnet` and these three, and changes no existing pin.

## 2. Data, Security & Failure Notes

- **Schema rules** (`_pg_safety.py`): a test schema name must be lowercase and end in `_test`, and must not be a system schema or one named in the config files. Schemas are tagged when created. Cleanup checks the name and the tag again before `DROP SCHEMA`.
- **What the rules do not cover**: they protect only tests that use the new fixtures. That is why the old files are skipped.
- **Remaining manual risk**: `real_test_s57_converter.py` and `deep_test_s57_workflow.py` can still be started by hand as scripts. The second one can write to the database; the first writes only files. STORY-108 replaces them.
- **Credentials**: `tests/conftest.py` loads `.env` for the integration tests. Unit tests must not connect; they are run once with networking disabled to prove it.
- **No database writes in this card.** The integration tests are only collected, or run with an empty `DB_NAME`, which `.env` does not override.
- **The `nautical` environment** gets only the five new packages, installed with `--no-deps`. Installing all of `requirements.txt` would also replace 14 unrelated packages with older versions.

## 3. Verification Command

`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's `checks_cmd`. In addition, run plain `pytest` and `pytest -n auto`. The check stays temporary after this card, because `ruff check` still reports style problems.

## 4. Evidence

Measured 2026-12-18 in `nautical`.

- **Pins**: five added (`coverage` 7.18.0, `execnet` 2.1.2, `pytest-cov` 7.1.0, `pytest-randomly` 5.1.0, `pytest-xdist` 3.9.0); none changed. Only these five were installed.
- **Shown failing first**: plain `pytest` and a named folder selected integration tests; the old files were not skipped; the safety rules did not exist; `-m "not slow"` selected integration tests; a missing graph file was created. After audit round 1: a trailing newline, a name over 63 characters and a name already in use were accepted, and the conversion script was not skipped.
- **Unit tests**: 466 pass, with `-n auto` and seeds 11, 22 and 33, in 9 to 16 seconds on 16 cores. The checks that start a separate pytest take most of that time.
- **Without networking** (separate network namespace, `.env` present): all pass.
- **Integration tests with an empty `DB_NAME`**: 126 found, 126 skipped, 0 failed. 62 are skipped by the guard, the rest because of missing files or no database.
- **Coverage**: 17 old test function names are gone, replaced by parametrized or stronger tests. Audit round 1 found one lost check, the default simplify tolerance of 0.0001; a test for it was added.
- **No database writes**: no integration test ran against the database.
- **Without the plugins**: pytest stops with `unrecognized arguments: --cov-config=pytest.ini`.
