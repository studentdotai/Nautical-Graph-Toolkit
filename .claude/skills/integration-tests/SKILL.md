---
name: integration-tests
description: Setup and execution of integration tests using real S-57 ENC files for full pipeline validation. Use when validating complete ENC processing pipeline, testing with real data, or running CI/CD integration tests.
---

# Integration Tests with Real S-57 Data

`tests/TESTS_GUIDE.md` is the source for all commands, data and rules. Read its section "Integration Tests" first; this skill adds only how to work with them.

## Which command

| Goal | Command |
| :--- | :--- |
| Fast feedback, no database | `pytest -n auto` |
| Is the test data complete? | `python scripts/check_test_graphs.py prerequisites` |
| Build the test graphs (about 6 minutes) | `bash scripts/build_test_graphs.sh` |
| One area | `pytest -m integration -p no:randomly tests/core_integ/test_buffer_methods.py -v -k uwtroc` |
| Check a release | The command under "Check a release" in the guide |

## Rules

- Run the unit tests first. They find most problems without data.
- `-m integration` is always needed, and `-p no:randomly` keeps the fixed order.
- One run at a time and no `-n`: parallel tests can use up the memory of the database.
- Tests write only to schemas from `pg_test_schema` or `pg_session_schema`. Working schemas such as `enc_west` and `graph` are only read; a run fails if their content changes.
- Read the skip reasons at the end of the output. A skip because of missing data or a missing database means that nothing was checked.
- Never catch a database error in a test to continue without PostGIS.

## When something fails

| Message | What to do |
| :--- | :--- |
| `PostGIS not configured` or `not reachable` | Check `DB_*` in `.env` and that the database runs; see the skill `postgis-setup` |
| `S-57 data not found`, `GeoPackage source not found`, `PostGIS tables missing` | Follow "Prepare the data" in the guide |
| `Working schemas changed during the integration tests` | Was something else using these schemas? If not, a test writes to the wrong place: fix it before running again |
| `already exists without the 'ngt-pytest' tag` | Somebody else made this schema. Look at it and ask before removing it |
| A comparison fails | Run the one test with `-v -s`, and keep its data with `--keep-test-schemas` and `KEEP_TEST_OUTPUT=1` |

## Related skills

- `environment-setup`, `postgis-setup`, `gdal-s57-setup`: the environment
- `mock-gdal`: unit tests without charts
