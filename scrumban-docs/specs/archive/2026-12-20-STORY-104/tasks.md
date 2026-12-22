# Implementation Tasks: [STORY-104]

## 1. Tests first
- [x] 1.1 Port all 44 tests of `test_s57_logic.py`, without its import of `tests._snapshots`. Skip the 2 `test_real_cell_header` cases with a reason that names STORY-103. Of the other 42, only `test_list_column_none_becomes_empty_list_and_json_parsed` fails today
- [x] 1.2 Add list tests to `test_chart_attributes.py`: `object`, `str` and `string` columns; `None`, `NaN` and `pd.NA`; malformed JSON, very deep nesting and a very long number
- [x] 1.3 Add clearance tests: an existing text column; "9" and "10" on one edge; a valid and an invalid value on one edge; two attributes combined; the depth layers; numeric input unchanged
- [x] 1.4 Show the new tests failing, and record which ones already pass

## 2. Implementation
- [x] 2.1 `s57_data.py`: accept text columns and turn every missing value into `[]`
- [x] 2.2 `weights.py`: accept text columns in both existing checks
- [x] 2.3 `weights.py`: convert numeric attributes before combining, filtering and comparing, also for the depth layers

## 3. Compare the backends
- [x] 3.1 Unit test: write a layer with a list field to GeoPackage and SpatiaLite in a temporary folder; both return the same lists. It uses no chart, because `data/` is not in git
- [x] 3.2 PostGIS test: convert one real chart (`US2WC05M`) for all three backends, with PostGIS in a schema from `pg_test_schema`; list attributes have the same types and values
- [x] 3.3 Confirm that `enc_west` and `data/enc_west.gpkg` are unchanged

The backends already return real lists, so these tests are expected to pass before the fix. They protect against later changes.

## 4. Checks
- [x] 4.1 Run `verify-gate STORY-104` and fix every failure

## Results (2026-12-20)

| Check | Result |
| :--- | :--- |
| Ported tests before the fix | 41 pass, 1 fails (the expected one), 2 skipped until STORY-103 |
| New unit tests before the fix | 48 of 65 fail. The other 17 cover behaviour that was already correct, including both file backends |
| All of these tests after the fix | 107 pass, 2 skipped |
| PostGIS test, run only after the fix | Passes: PostGIS, GeoPackage and SpatiaLite return the same lists for 5 layers |
| Enrichment in memory of 9,760 edges near San Francisco with real charts, before and after | Identical values, column types and sources |
| `enc_west` and `data/enc_west.gpkg` | Unchanged: same table count, size and row counters; same file size and time. The test schema was removed |

Found while testing: very deeply nested text and very long numbers in a list attribute stopped loading with an error, also with pandas 2 column types. They now stay text.
