# Review Brief: [STORY-107] Classify every chart layer correctly

## Summary
- **Layer classes**: the 23 default classes stored under lower-case names are now upper case, so weighting finds them. A bridge area (`brgare`) now blocks an edge with factor 100 and a lock area (`lokare`) adds a penalty of 30. Ported from the Reference Tree.
- **Table conversion**: `gdf_to_df()` works again on tables with geometry. It crashed with `AttributeError` because `gpd.points` no longer exists. Ported from the Reference Tree.
- **CSV check (decision 6, new)**: a custom classification CSV with a `RiskMultiplier` or `BufferMeters` that is `nan`, infinite or negative stops loading, with an error that names the row and the field. `0` is still accepted.
- **Real data**: the default layers give identical static weights on `fine_graph_test_graph.gpkg` (48,516 edges) before and after. None of the 23 layers is in the default settings or in `enc_west.gpkg`.

| Change | File |
| :--- | :--- |
| Upper-case keys, CSV number check | `src/nautical_graph_toolkit/utils/s57_classification.py` (+13 lines) |
| Point check | `src/nautical_graph_toolkit/utils/misc_utils.py` (2 lines) |
| Ported tests and STORY-107 classes | `tests/utils/test_s57_classifier_extra.py`, `tests/utils/test_misc_utils.py` |
| Weighting test, memory and GeoPackage SQL | `tests/core/test_layer_classification_weights.py` |

## Auditor Verdicts (round 1, fingerprint `19829cf2e766d804`)

| Check | Result |
| :--- | :--- |
| `verify-gate` (`ruff` + `pytest tests/core tests/utils`) | PASS: 663 passed, 2 skipped until STORY-103 |
| `auditor-code-spec` (opus) | PASS, no findings |

The auditor added two notes and a nit, none blocking:
- The real-graph comparison is a scratch script, not an automated test.
- Lower-case lookup is tested by name only for `brgare`. The other names are covered by the general case-insensitive test.
- Nit: `import math` sits inside a test function.

## Assumptions Made
- **`BufferMeters` is checked too.** You approved the check for risk multipliers. A buffer of `nan` or a negative buffer has the same gap, so it is checked as well.
- **Factors unchanged.** A bridge area keeps blocking factor 100, like `BRIDGE`. A fully blocked edge needs 999.
- **PostGIS not run.** It uses the same classifier and the same upper-case lookup. STORY-108 runs weighting against a real database.
- **Changelog.** The "Fixed" entry comes from this card when it is archived; `documentation/project/changelog.md` was not edited.

## For the Human
1. `s57_classification.py`, end of the file: the keys are converted once, at import. No two names collide (198 before and after).
2. `s57_classification.py`, `_load_from_csv`: the new number check and its error message.
3. `tests/core/test_layer_classification_weights.py`: the test that shows the weights change only on edges that touch the two layers.
4. `tasks.md`, Results: the before and after figures.
