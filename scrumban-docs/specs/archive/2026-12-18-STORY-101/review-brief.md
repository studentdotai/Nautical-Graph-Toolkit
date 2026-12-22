# Review brief: [STORY-101] Create graphs on a fresh install

## Summary
- A fresh install can create graphs again. In a new environment built by the install guide, the San Francisco to Los Angeles base graph was created on GeoPackage and on PostGIS, the latter in the database without a fallback.
- SQLAlchemy is now `>=2.0.42,<2.1` (pinned 2.0.59) and pandas `>=2.3,<4`. No other pin changed.
- New unit tests fail on incompatible or missing versions and name the package, the installed version and the required version. With SQLAlchemy 2.0.41 they reproduce the original error.
- Two crashes are fixed: creating `EdgeCleaner`, and the missing-geometry message in `calculate_directional_weights_sql`.
- The board's quality check passes: no lint errors, 362 tests (13 new).

## Auditor verdicts

| Lens | Round 1 | Round 2 |
| :--- | :--- | :--- |
| Code and spec | CHANGES: a missing SQLAlchemy stopped the version check | PASS, no findings |
| Architecture | CHANGES: python-dateutil was not checked | PASS, no findings |

Gate: PASS, round 2, fingerprint `f6132443d7ce9c08`.

## Assumptions Made
- The correct tolerance in `test_simplify_appears_in_sql` is the code's current default, 0.0001. The test was changed, not the code.
- `PerformanceTracker` was meant to be the existing `PerformanceMetrics`, which has the methods `EdgeCleaner` calls.
- The fresh environment was tested before round 2. Since then only a test file and documents changed, so it was not rebuilt.

## For the Human
Look at:
1. `tests/core/test_environment_versions.py`: the version check, the main new logic.
2. `requirements.in`, `requirements.txt`, `environment.yml`: the version limits.
3. `documentation/getting-started/install.md`, section 7, Test 6.

Open points, none blocking:
- `THIRD_PARTY_LICENSES.md:334` still says `sqlalchemy >=2.0.41`; line 52 was corrected.
- The install guide's advice for a failing Test 6 does not suit NumPy, which the guide says must stay out of `requirements.in`. It cannot matter with today's versions.
- `requirements.txt` replaces 14 newer Conda packages with older pinned versions in the `nautical` environment. This predates the card.
- The GeoPackage and PostGIS graphs differ slightly (371,849 and 372,893 nodes). SPIKE-108 expects matching counts and must explain this.
