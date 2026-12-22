# Review Brief: [STORY-106] Export a detailed route to GeoPackage

## Summary
- **Defect**: exporting a detailed route to GeoPackage failed for every graph whose edges have a `geom` attribute, which includes all graphs loaded from a file. Unsupported formats were reported as a success, and a repeated debug export kept old layers.
- **Fix**: two functions in `pathfinding_lite.py`. Lists and dictionaries are stored as JSON text, `geom` becomes `geom_json`, unsupported formats return `False`, and a debug export replaces the whole file.
- **Your baseline route (San Francisco Arrival to SF Pilot)**: replayed with smoothing, it now exports with 305 edges and all 44 edge attributes. Its CSV and GeoJSON exports are byte-identical before and after.

| Change | File |
| :--- | :--- |
| Fix | `src/nautical_graph_toolkit/core/pathfinding_lite.py` |
| 51 ported tests (7 failed before the fix) | `tests/core/test_route_io_snapshot.py`, `tests/core/test_export_debug_gpkg_snapshot.py` |
| 5 new tests, 7 cases (6 cases failed before the fix) | `tests/core/test_route_export.py` |
| Test guide | `tests/TESTS_GUIDE.md` |

## Auditor Verdicts (round 1, fingerprint `2729de4b148b3e59`)

| Check | Result |
| :--- | :--- |
| `verify-gate` (`ruff` + `pytest tests/core tests/utils`) | PASS: 941 passed in 153 s (limit 300 s) |
| `auditor-code-spec` (opus) | PASS, no findings |

The auditor's three notes were about wording in the card. They were corrected after the audit; the code did not change.

## Assumptions Made
- **PostGIS was not used.** The baseline was replayed from the files your run exported, with default smoothing settings and no land or channel data. The replay has 9 smoothed segments; your recorded run has 23.
- **The files were read back with `pyogrio`.** They were not opened in QGIS.
- **Upper-case format names such as `GPKG` are refused.** Before, they returned `True` without writing a file.

## For the Human
1. `pathfinding_lite.py`, `export_debug_gpkg`: the old file is deleted before writing. If that fails, the export returns `False` and the route is kept. You approved this difference from the Reference Tree.
2. `pathfinding_lite.py`, `save_detailed_route_to_file`: the format check and the JSON conversion.
3. **Test time**: the full check took 153 s of its 300 s limit; it took 103 s in `STORY-105`.
4. **Left out, possible new stories**:
   - The workflow scripts print "Route saved" even if the export fails.
   - An unsmoothed export over a smoothed one keeps the old `smoothed_segments` layer (your decision).
   - `layer_name='route'` makes the route layer replace the edge layer.
