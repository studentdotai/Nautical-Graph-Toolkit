# Implementation Tasks: [STORY-103]

## 1. Data and ported tests
- [x] 1.1 Copy `tests/data/snapshots/` from the Reference Tree and confirm that all 9 data files match `manifest.json`
- [x] 1.2 Port `_snapshots.py`, the 5 fixtures and the 4 test files (26 + 15 + 34 + 25 = 100 tests). Record that they pass without a fix
- [x] 1.3 `test_s57_logic.py`: remove the skip marker, so that missing charts fail the 2 tests instead of hiding them
- [x] 1.4 Adapt the snapshot `README.md`: remove references to files this repo does not have, and say that the graph and routes cannot be rebuilt

## 2. Hash check (failing tests first)
- [x] 2.1 Tests: a changed copy and a missing file each raise an error that names the file, for the graph, the routes and the chart GeoPackage. Show them failing
- [x] 2.2 Add `verify_snapshot`, call it in the 3 loaders, and check all 9 files

## 3. Independent values
- [x] 3.1 Add the raw chart reader and compare its counts with the fixed numbers, with GDAL and with the project's converter
- [x] 3.2 Calculate one edge weight by hand and compare it with `WeightCalculator`
- [x] 3.3 Change one expected value for a moment to prove that each check can fail

## 4. Script
- [x] 4.1 Tests that run the script into a temporary folder, using the committed graph, routes and charts as input: same counts and routes as the manifest; a missing input exits with 1, names the path and writes nothing
- [x] 4.2 Port `make_snapshots.py` without the `graph_metadata` step, and check all inputs first

## 5. Packaging and documents
- [x] 5.1 Test that builds the source distribution from a temporary copy with decoy files; show it failing with today's `MANIFEST.in`
- [x] 5.2 Update `MANIFEST.in`
- [x] 5.3 `THIRD_PARTY_LICENSES.md`: add the NOAA section and correct the SQLAlchemy version
- [x] 5.4 `TESTS_GUIDE.md`: explain what the snapshots are and what to do when one fails after an upgrade

## 6. Checks
- [x] 6.1 Run all unit tests from an unpacked source distribution, and with networking disabled
- [x] 6.2 Time all unit tests with `-n auto`: about 45 s or less
- [x] 6.3 Confirm that the wheel contains no tests or chart data, and that `git status` shows no leftover files
- [x] 6.4 Run `verify-gate STORY-103` and fix every failure

## Results (2026-12-21)

| Check | Result |
| :--- | :--- |
| Ported tests | All 100 pass without a fix; the 2 skipped tests now run and pass |
| New tests before the change | Hash check: 18 of 26 fail. Script: 2 of 5 fail. Source distribution: 3 of 4 fail; the fourth, about private files, passes because no data was packaged yet |
| New tests after the change | 36 pass, including one added in round 2 |
| All unit tests | 801 pass, none skipped (was 663 and 2 skipped) |
| From an unpacked source distribution; with networking disabled | 801 pass in each |
| Time with `-n auto` on 16 cores | 23 s (measured in round 1) |
| Wheel | 475 KB, no tests or chart data |

Proof that the checks can fail, each tried in a separate copy:

| Deliberate error | Noticed by |
| :--- | :--- |
| Preference strength 0.8 instead of 0.85 in `WeightCalculator` | The weight calculated by hand |
| Expected feature count changed by 1 | The raw file, GDAL and converter counts |
| Converter no longer splits soundings | The converter count |
| `MANIFEST.in` packages every file in the snapshot folder, as in the Reference Tree | Both tests about packaged files |

Round 2 fixes two audit findings. Each was first shown with a failing test:
- A stray S-63 chart in the snapshot folder would have been packaged. The files are now named one by one.
- `make_snapshots.py` accepted a chart whose update `.001` was missing although `.002` was there. It now stops before writing.
