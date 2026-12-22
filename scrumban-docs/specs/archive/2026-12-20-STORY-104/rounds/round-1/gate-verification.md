GATE: PASS
ROUND: 1
COMMIT: 1d1b6ea047e5be992e3e2fe430f7cda5c9924573
CODE_FINGERPRINT: 4c9bf593b6fc69db
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 21s
- Protected paths: none changed
- Code fingerprint: 4c9bf593b6fc69db (commit 1d1b6ea, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=3141253944
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 591 items

tests/core/test_chart_attributes.py .................................... [  6%]
.............................                                            [ 10%]
tests/core/test_environment_versions.py ...........                      [ 12%]
tests/core/test_fillet_smoothing.py .................................    [ 18%]
tests/core/test_weights.py ............................................. [ 26%]
........................................................................ [ 38%]
...............................                                          [ 43%]
tests/utils/test_pg_safety.py ............................               [ 48%]
tests/utils/test_s57_classifier.py ....................................  [ 54%]
tests/utils/test_logging_utils.py ...........                            [ 56%]
tests/core/test_s57_logic.py ...........................ss.............. [ 63%]
.                                                                        [ 63%]
tests/core/test_convert_to_directed.py .....................             [ 67%]
tests/core/test_string_pulling.py .........................              [ 71%]
tests/utils/test_s57_utils_extra.py ................................     [ 76%]
tests/core/test_graph_config_manager.py .............                    [ 79%]
tests/utils/test_bearing.py ............................................ [ 86%]
....                                                                     [ 87%]
tests/utils/test_buffer_zones.py ...............................         [ 92%]
tests/core/test_undefined_name_regressions.py ..                         [ 92%]
tests/utils/test_s57_utils.py ......                                     [ 93%]
tests/utils/test_suite_selection.py ...........                          [ 95%]
tests/core/test_weights_workflow_sessions.py ................            [ 98%]
tests/core/test_buffer_zone_classify.py ..........                       [100%]

=============================== warnings summary ===============================
tests/core/test_chart_attributes.py::test_list_text_is_parsed_and_missing_becomes_empty[NaN-object]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [2] tests/core/test_s57_logic.py:242: chart snapshots arrive with STORY-103
================== 589 passed, 2 skipped, 1 warning in 20.35s ==================
```
