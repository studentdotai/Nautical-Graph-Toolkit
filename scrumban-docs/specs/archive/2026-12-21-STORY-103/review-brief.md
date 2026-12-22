# Review Brief: [STORY-103] Verify upgrades against real chart data

## Summary
- **Recorded data**: two NOAA charts of the Golden Gate, the same charts converted by this project, a real weighted graph and its routes (11 MB). Copied unchanged from the Reference Tree.
- **Tests**: 100 ported tests compare chart conversion, chart reading, edge weights and buffers with this data. All passed without a fix, so they protect later upgrades and do not repair anything. 36 new tests cover the points below. The 2 tests that were skipped now run.
- **Hash check (extended)**: every data file is compared with `manifest.json` when it is loaded. A changed or missing file is named.
- **Independent values**: chart features are counted from the raw bytes without GDAL or project code (1,215 and 2,425), and one edge weight is calculated by hand (9.896).
- **Source distribution**: now contains the data, the NOAA licence note, `pytest.ini` and two `config` files, so the unit tests run from a download. The wheel is unchanged.
- Nothing in `src/` changed.

| Change | File |
| :--- | :--- |
| Data and its description | `tests/data/snapshots/` |
| Hash check, fixtures | `tests/_snapshots.py`, `tests/conftest.py` |
| Ported tests | `test_enc_factory_snapshot.py`, `test_weight_calculator_snapshot.py`, `test_s57_gdal_contract.py`, `test_geometry_utils_snapshot.py` |
| New tests | `test_snapshot_integrity.py`, `test_make_snapshots.py`, `test_source_distribution.py` |
| Script that made the data | `scripts/make_snapshots.py` |
| Packaging, licence, guide | `MANIFEST.in`, `THIRD_PARTY_LICENSES.md`, `tests/TESTS_GUIDE.md` |

## Auditor Verdicts (round 2, fingerprint `0de68eaf6318d00a`)

| Check | Result |
| :--- | :--- |
| `verify-gate` (`ruff` + `pytest tests/core tests/utils`) | PASS: 801 passed, none skipped |
| `auditor-code-spec` (opus), round 1 | CHANGES, 2 blocking findings |
| `auditor-code-spec` (opus), round 2 | PASS, no findings |

Round 1 found two real gaps, both fixed with a test that failed first:
- A stray S-63 chart in the snapshot folder would have been packaged. The files are now named one by one.
- `make_snapshots.py` accepted a chart with update `.002` but no `.001` and overwrote the snapshots. It now stops before writing.

Round 2 left two notes, neither blocking:
- The script cannot notice that a chart's last update is missing.
- Recreating the data from a chart edition with a different number of updates needs a change in `MANIFEST.in` or a file removed by hand. A test fails in both cases.

## Assumptions Made
- **`.gitignore` is unchanged**, although the backlog lists it. None of the new files is ignored.
- **The recorded graph and routes are kept as they are.** The run that made them was not found in either repo, so they cannot be recreated.
- **The script does not copy run details into the graph.** That needs `graph_metadata.py`, which belongs with `STORY-205`.
- **SQLAlchemy version** in `THIRD_PARTY_LICENSES.md` corrected to match `requirements.in`. The same table lists GDAL 3.11.3 while the environment uses 3.10; that was left alone.
- **PostGIS was not used.** The data needs no database.

## For the Human
1. **Repository size**: merging adds 11 MB to git history permanently.
2. **Quality gate time**: it runs the tests one after another and took 80 s in round 2, while two other test runs were active (about 20 s before this card, limit 300 s). `pytest -n auto` takes about 23 s.
3. `THIRD_PARTY_LICENSES.md`, "Data: NOAA": the licence wording, ported unchanged.
4. `MANIFEST.in`: the list of packaged files.
5. `test_snapshot_integrity.py`, last test: the hand calculation.
