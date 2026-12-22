# Implementation Tasks: [STORY-109]

## 1. Port
- [x] 1.1 Copy `tests/core/weights/` from the Reference Tree without `test_graph_metadata_hooks.py`. Record that 150 cases pass
- [x] 1.2 Break static penalties and bonuses on purpose and record that all 150 still pass. Add `test_caution_and_safe_features_set_their_tier` and record that the matching case now fails for each

## 2. Replace the old file
- [x] 2.1 While both versions exist, compare them again by function and by covered lines and branches. Correct the mapping in `design.md` if it differs
- [x] 2.2 Delete `tests/core/test_weights.py`

## 3. Docs
- [x] 3.1 `tests/TESTS_GUIDE.md`: add a table of weight steps and test files, and say which file to look at first when several fail
- [x] 3.2 `README.md` and `documentation/project/contributing.md` (2 places): use a file of the new package in the example command
- [x] 3.3 `tests/core/conftest.py`: say where the fixtures for weights are

## 4. Checks
- [x] 4.1 Break each step from the table in `proposal.md` once and record which files fail. The source code is not edited for this
- [x] 4.2 Run the package without credentials and with networking disabled
- [x] 4.3 Confirm that `git diff dev -- src` is empty and that only the two places named in "Out of Scope" still mention the old file, apart from planning documents and archives
- [x] 4.4 Make sure "What Changes" in `proposal.md` matches the final result, because the changelog is generated from it
- [x] 4.5 Run `verify-gate STORY-109` and fix every failure

## Results (2026-12-22)

| Check | Result |
| :--- | :--- |
| Ported package before the added test | 150 pass, also with static penalties or static bonuses broken |
| With the added test | 152 pass |
| Old and new test functions | 142 in the old file: 100 identical, 41 with the same name, 1 replaced. Matches `design.md` |
| Lines and branches covered in `src/` | None lost. The added test covers 7 more lines and 5 more branches |
| Networking disabled, no environment variables | 152 pass |
| `git diff dev -- src` | Empty |

The ported files were not edited, except for the added test in `test_static_weights.py`.

Broken steps, with 152 cases each. A pytest plugin outside the repository changed one value in the result of the step:

| Broken step | Failing file (failed cases) |
| :--- | :--- |
| Tier rules | `test_base_weights.py` (7) |
| Configuration: layer list | `test_base_weights.py` (2) |
| Enrichment: depth layers; other layers | `test_enrichment.py` (4; 2) |
| Static blocking; penalty; bonus | `test_static_weights.py` (9; 1; 1) |
| Dynamic weights | `test_dynamic_weights.py` (4), `test_weights_open.py` (1) |
| Smooth mode | `test_dynamic_weights.py` (2), `test_weights_open.py` (1) |
| Zone penalties | `test_zone_penalties.py` (1) |
| `WeightsOpen`: static columns; dynamic columns | `test_weights_open.py` (8; 1) |
| PostGIS table manager | `test_postgis_table_manager.py` (2) |
| Configuration value: `blocking_threshold` 500 | `test_dynamic_weights.py` (1), the step that uses it |
| Configuration value: zone penalties 9.0 | `test_zone_penalties.py` (1), the step that uses it |

**Round 1 audit**: one blocking finding. Scenario Q4 claimed for the whole configuration what had only been checked for the layer list. The scenario and `tests/TESTS_GUIDE.md` were narrowed, and a scenario for wrong configuration values was added. The tests did not change.

**Round 2 audit**: one blocking finding. Scenario Q4 said that no other file fails, but the zone tests also check dynamic weights. The whole result of each step was then removed, again with 152 cases:

| Missing result | File of the step (failed cases) | Other files |
| :--- | :--- | :--- |
| Layer list (empty) | `test_base_weights.py` (2) | none |
| Tier rules | `test_base_weights.py` (8) | none |
| Enrichment | `test_enrichment.py` (5) | none |
| Static weights, columns missing | `test_static_weights.py` (13) | `test_weights_open.py` (15), `test_enrichment.py` (4) |
| Static weights, calculation skipped | `test_static_weights.py` (13) | `test_weights_open.py` (7) |
| Static weights, all neutral | `test_static_weights.py` (4) | none |
| Dynamic weights, columns missing | `test_dynamic_weights.py` (18) | `test_weights_open.py` (3), `test_zone_penalties.py` (3) |
| Dynamic weights, all neutral | `test_dynamic_weights.py` (8) | `test_zone_penalties.py` (2) |
| Smooth mode | `test_dynamic_weights.py` (2) | none |
| Zone penalties | `test_zone_penalties.py` (2) | none |
| `WeightsOpen`: static columns; dynamic columns | `test_weights_open.py` (8; 6) | none |
| Table manager: create; update; table names | `test_postgis_table_manager.py` (2; 2; 2) | none |

The file of the step fails every time. The scenario and the guide now say this, and that files whose tests use the result can fail too. The tests did not change.
