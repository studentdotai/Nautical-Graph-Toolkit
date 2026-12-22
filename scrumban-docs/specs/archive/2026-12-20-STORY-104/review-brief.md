# Review brief: [STORY-104] Keep chart attributes correct on pandas 3

## Summary
- List attributes stored as text become lists on pandas 2 and 3, and every kind of missing value becomes an empty list.
- Enrichment in memory compares text clearances and depths as numbers. Before, "10" was chosen over "9", and an invalid value could hide a valid one.
- A graph whose clearance column is stored as text can be enriched again. On pandas 3 this stopped with a `TypeError`.
- Very deeply nested text or very long numbers in a list attribute no longer stop loading.
- Results for the charts in use do not change: enriching 9,760 edges near San Francisco gave identical values before and after.

## Auditor verdicts

| Lens | Round 1 |
| :--- | :--- |
| Code and spec | PASS, no blocking findings |

Gate: PASS, round 1, fingerprint `4c9bf593b6fc69db`, 589 unit tests passed and 2 skipped. The PostGIS test also passes: one real chart gives the same lists from PostGIS, GeoPackage and SpatiaLite. The auditor ran it too.

## Assumptions Made
- pandas 2 is not installed, so the tests imitate its column type on pandas 3.1.2.
- Text with a unit, such as "9 m", counts as missing, as before.
- The 2 skipped tests need the chart files from STORY-103 and start running when those are added.

## For the Human
Look at:
1. `_convert_numeric_attributes` in `src/nautical_graph_toolkit/core/weights.py`, and the two places that call it: the conversion happens before features are compared.
2. The list handling in `_unify_dataframe` in `src/nautical_graph_toolkit/core/s57_data.py`: what counts as a missing value.

Open points from the audit, none blocking:
- **SQLite enrichment still has a similar defect.** If one feature has both `verclr` and `vercsa` stored as text, they are compared alphabetically. This was found by reading the code, not by a test, and is outside this card. It needs its own story if you want it fixed.
- The text "-inf" would be read as a number and win the minimum. This is unlikely in a real chart.
- `tests/core/test_s57_logic.py` is marked as executable, which it does not need to be.
- The three new test files have no AGPL header. Most existing test files do not have one either.
