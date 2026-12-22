# Implementation Tasks: [STORY-101]

## 1. Tests first
- [x] 1.1 Add `tests/core/test_environment_versions.py`: the engine read and the version check, including a case with injected old versions
- [x] 1.2 Show both checks failing with SQLAlchemy 2.0.41 from a separate folder, and passing in `nautical`; record the output in `design.md`
- [x] 1.3 Add `tests/core/test_undefined_name_regressions.py`: creating `EdgeCleaner`, and the missing geometry column message; show both failing

## 2. Fixes
- [x] 2.1 Raise the SQLAlchemy and pandas limits, recompile `requirements.txt`, and list the changed pins in `design.md`
- [x] 2.2 Fix the 8 undefined names
- [x] 2.3 Correct the tolerance in `test_simplify_appears_in_sql`
- [x] 2.4 Update the install guide
- [x] 2.5 Run the quality check; confirm the 348 tests that passed before still pass

## 3. Fresh-install check
- [x] 3.1 Build `nautical-story101` by following the install guide, and run the unit tests in it
- [x] 3.2 Record the state of the working schemas and `data/enc_west.gpkg`; create the config with `_test` schemas
- [x] 3.3 Create the San Francisco to Los Angeles base graph on GeoPackage and on PostGIS; check the PostGIS log for a fallback
- [x] 3.4 Confirm the working data is unchanged; drop the three test schemas and remove `nautical-story101`

## 4. Gate
- [x] 4.1 Run `verify-gate STORY-101` and fix every failure
