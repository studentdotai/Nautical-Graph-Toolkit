# Implementation Tasks: [STORY-107]

## 1. Tests first
- [x] 1.1 Port all tests of `test_s57_classifier_extra.py` and `test_misc_utils.py` to `tests/utils/`, with the licence header
- [x] 1.2 Add `gdf_to_df` tests: mixed geometry types, a missing geometry, and a table without rows
- [x] 1.3 Add CSV tests: `nan`, `inf`, `-inf` and a negative number in `RiskMultiplier` and in `BufferMeters` are rejected with the row named; `0` is accepted; a rejected file leaves the default classes unchanged
- [x] 1.4 Add `test_layer_classification_weights.py`: edges through a `brgare` and a `lokare` area get blocking 100 and penalty 30, and an edge outside both stays neutral. Run it in memory and on a temporary GeoPackage with `mode='sql'`
- [x] 1.5 Show the new tests failing, and record which ones already pass. Of the 57 ported tests, 10 are expected to fail: 8 for the classifier and 2 for `gdf_to_df`

## 2. Implementation
- [x] 2.1 `s57_classification.py`: make every default key upper case
- [x] 2.2 `misc_utils.py`: use the `Point` class from shapely
- [x] 2.3 `s57_classification.py`: reject risk multipliers and buffers that are not finite or are negative

## 3. Compare weights before and after
- [x] 3.1 Weight a copy of `data/test_files/fine_graph_test_graph.gpkg` with the charts in `data/enc_west.gpkg` and the default layers, before and after the fix. All static weights must be identical. Keep the copies outside `data/`
- [x] 3.2 Confirm that both source files are unchanged

No chart in `enc_west.gpkg` has any of the 23 layers, so 3.1 only shows that nothing else changed. Task 1.4 shows the intended change.

## 4. Checks
- [x] 4.1 Run `verify-gate STORY-107` and fix every failure

## Results (2026-12-20)

| Check | Result |
| :--- | :--- |
| Ported tests before the fix | 10 of 57 fail, as expected: 8 classifier, 2 `gdf_to_df`. `brgare` in lower case already passed |
| New tests before the fix | 14 of 17 fail. The 3 that pass: zero is accepted, all default classes meet the number rule, and a table without rows converts |
| All new and existing classifier tests after the fix | 110 pass |
| Board quality check (`ruff` + `pytest tests/core tests/utils`) | 663 passed, 2 skipped until STORY-103 (was 589 before this card) |
| Weighting test, memory and GeoPackage SQL | Bridge area edge: blocking 100; lock area edge: penalty 30; the third edge stays neutral |
| `fine_graph_test_graph.gpkg` (48,516 edges, 11 charts) weighted in memory with the default layers, before and after | Static weights and sources identical. Weights do change on this graph (779 edges blocked, 793 penalised, 11,239 with a bonus), so the comparison is not empty |
| `data/test_files/fine_graph_test_graph.gpkg` and `data/enc_west.gpkg` | Same checksum, size and time before and after |

The code changes in `s57_classification.py` (key conversion) and `misc_utils.py` are the Reference Tree's. The CSV number check is new (decision 6).
