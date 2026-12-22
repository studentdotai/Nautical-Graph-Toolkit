# Implementation Tasks: [STORY-102]

## 1. Setup
- [x] 1.1 Add the three pytest plugins to `requirements.in`, recompile, confirm that no existing pin changes, and install only the new packages in `nautical`
- [x] 1.2 Rename `tests/core__real_data` to `tests/core_integ` with `git mv`, and delete the empty `tests/test.py`

## 2. Safety, tests first
- [x] 2.1 Port `test_pg_safety.py`, adapted to this project's schema names, and show it failing without `_pg_safety.py`
- [x] 2.2 Add tests that plain `pytest` selects no integration test, and that the five old files are skipped; show them failing
- [x] 2.3 Port `pytest.ini`, the conftest files, `_pg_safety.py`, `_test_config.py` and the config; add the guard
- [x] 2.4 Add a test that an unreachable database leads to a skip that says so

## 3. Port the unit tests
- [x] 3.1 Replace the 102 core tests and the existing utils tests; list any test that exists only in the old files
- [x] 3.2 Add `test_logging_utils` and `test_s57_utils_extra`

## 4. Documentation
- [x] 4.1 Update the folder name and test commands in the owned documents and notebooks
- [x] 4.2 Update `tests/TESTS_GUIDE.md`; correct the NumPy advice in the install guide

## 5. Checks
- [x] 5.1 Run plain `pytest` and `pytest -n auto` several times in random order; record times and seeds
- [x] 5.2 Run the unit tests with networking disabled
- [x] 5.3 Run `verify-gate STORY-102` and fix every failure
