# Implementation Tasks: [STORY-106]

## 1. Failing tests first
- [x] 1.1 Port `test_route_io_snapshot.py` and `test_export_debug_gpkg_snapshot.py` (51 tests). Record that exactly 7 fail: 5 GeoPackage exports, the unsupported format and the old debug layer
- [x] 1.2 Add the 5 tests from `design.md` in `test_route_export.py`. Record which fail before the fix

## 2. Fix
- [x] 2.1 `save_detailed_route_to_file`: refuse unsupported formats, name the supported formats in both errors, store lists and dictionaries as JSON text, and rename `geom` to `geom_json`
- [x] 2.2 `export_debug_gpkg`: delete the old file before writing; return `False` if that fails
- [x] 2.3 Update both docstrings (`geom_json`, supported formats, file that cannot be deleted). All tests from step 1 pass

## 3. Checks
- [x] 3.1 Calculate the baseline route (San Francisco Arrival to SF Pilot, smoothed) from the files of the baseline run, opened read-only. Export it to a temporary folder, read all three layers back and record the number of edges and columns
- [x] 3.2 Confirm that CSV and GeoJSON exports of the same route are identical before and after the fix
- [x] 3.3 Add the new test files to the table in `tests/TESTS_GUIDE.md`
- [x] 3.4 Confirm that `git diff dev -- src` shows only the two export functions and the import
- [x] 3.5 Make sure "What Changes" in `proposal.md` matches the final result, because the changelog is generated from it
- [x] 3.6 Run `verify-gate STORY-106` and fix every failure

## Results (2026-12-21)

| Check | Result |
| :--- | :--- |
| Ported tests before the fix | 7 of 51 fail, as listed in 1.1 |
| New tests before the fix | 4 of 5 fail (6 of 7 cases); the one about other files in the folder passes, as intended |
| After the fix | All 58 cases pass. The ported files were not edited |
| Baseline route, smoothed, 18 NM corridor | The Pass 2 path equals the recorded one |
| Its GeoPackage export before the fix | Fails: `Error adding field 'geom' to layer` |
| Its GeoPackage export after the fix | `route_edges` 305 rows, `route` 1 row, `smoothed_segments` 9 rows. All 44 edge attributes are present, `geom` as `geom_json` |
| Its CSV and GeoJSON exports | Byte-identical before and after (SHA-256 of 4 files) |
| `git diff dev -- src` | Only the two export functions and `import json` |

The baseline files were opened read-only and the exports went to a temporary folder. The replay used default smoothing settings and no land or channel data, so it has 9 smoothed segments; the recorded run has 23.
