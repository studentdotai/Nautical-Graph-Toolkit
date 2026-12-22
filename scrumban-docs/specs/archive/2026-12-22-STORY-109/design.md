# Technical Design: [STORY-109]

## 1. Interface Contract (locked before parallel work starts)
No function, option or file format of the toolkit changes. `git diff dev -- src` stays empty.

**Mapping of the old tests.** All 26 test classes keep their names, so an old test is found by searching for its class or function.

| New file in `tests/core/weights/` | Classes from `test_weights.py` | Functions | Cases |
| :--- | :--- | :-: | :-: |
| `test_base_weights.py` | `TestBaseWeightsInit`, `TestApplyTierWeight`, `TestWeightCalculatorValidation` | 23 | 23 |
| `test_static_weights.py` | `TestApplyStaticWeightsGdf`, `TestStaticWeightsVectorizedPrecision`, `TestBufferMethodResolution`, `TestStaticSourcesTupleFormat` | 29 | 31 |
| `test_enrichment.py` | `TestEnrichEdgesWithFeaturesGdf`, `TestInformationalSkipPreLoad` | 15 | 19 |
| `test_dynamic_weights.py` | `TestDynamicWeightsGdf`, `TestDynamicWeightsSmoothGdf`, `TestDynamicWeightsGpkgDispatcher` | 21 | 21 |
| `test_zone_penalties.py` | `TestZonePenalties` | 7 | 7 |
| `test_weights_open.py` | `TestWeightsOpenStaticGdf`, `TestWeightsOpenFlatColumns`, `TestWeightsOpenInformationalSkip`, `TestWeightsOpenDynamicGdf`, `TestWeightsOpenSmoothGdf` | 25 | 27 |
| `test_postgis_table_manager.py` | The 7 `TestPostgisTableManager...` classes, `TestSanitizeForName` | 22 | 22 |
| **Total ported** | 26 classes | **142** | **150** |

How the functions compare, ignoring docstrings and the `unit` marker, which `tests/conftest.py` now sets by folder:

| Result | Functions |
| :--- | :-: |
| Identical | 100 |
| Same name; stricter checks, or only a different way of creating mocks | 41 |
| Replaced: `test_buffer_method_accepted_in_gdf_backend` only checked that no error occurred. `test_buffer_method_is_forwarded_to_calculator` checks that each method reaches the calculator | 1 |

**Added test**: `test_caution_and_safe_features_set_their_tier` in `TestApplyStaticWeightsGdf`, with 2 cases:

| Layer | Class | Column on the edge inside the area | Edge outside |
| :--- | :--- | :--- | :--- |
| `resare` | Caution | `wt_static_penalty` equals the layer's risk multiplier (10) | 1.0 |
| `fairwy` | Safe | `wt_static_bonus` equals the layer's risk multiplier (1) | 0.0 |

The package then has 152 cases. Apart from this test, the files are ported unchanged; any other edit is recorded in `tasks.md` with its reason.

## 2. Data, Security & Failure Notes
- **Data**: the tests use mocked chart data and small made-up graphs. They read no charts and write no graph.
- **Trust boundary**: none. The PostGIS table manager is tested with a mocked connection.
- **Source of the files**: the Reference Tree is only read. Its files contain no credentials or personal paths.
- **Deleting the old file**: only after the mapping has been checked again on the branch. It stays in git history.

## 3. Verification Command
`ruff check --isolated --select E9,F63,F7,F82 src tests scripts && pytest tests/core tests/utils`

This is the board's quality check. The package itself takes about 3 seconds.
