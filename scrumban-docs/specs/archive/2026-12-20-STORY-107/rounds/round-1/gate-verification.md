GATE: PASS
ROUND: 1
COMMIT: 571e4250c1db3eea087a7903df91bd171a3e354f
CODE_FINGERPRINT: 19829cf2e766d804
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 20s
- Protected paths: none changed
- Code fingerprint: 19829cf2e766d804 (commit 571e425, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=1740742408
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 665 items

tests/core/test_chart_attributes.py .................................... [  5%]
.............................                                            [  9%]
tests/core/test_fillet_smoothing.py .................................    [ 14%]
tests/utils/test_s57_classifier_extra.py ............................... [ 19%]
...                                                                      [ 19%]
tests/core/test_buffer_zone_classify.py ..........                       [ 21%]
tests/utils/test_bearing.py ............................................ [ 27%]
....                                                                     [ 28%]
tests/core/test_weights.py ............................................. [ 35%]
........................................................................ [ 46%]
...............................                                          [ 50%]
tests/core/test_string_pulling.py .........................              [ 54%]
tests/utils/test_s57_utils.py ......                                     [ 55%]
tests/core/test_convert_to_directed.py .....................             [ 58%]
tests/core/test_weights_workflow_sessions.py ................            [ 61%]
tests/utils/test_misc_utils.py .....................................     [ 66%]
tests/core/test_graph_config_manager.py .............                    [ 68%]
tests/utils/test_s57_classifier.py ....................................  [ 73%]
tests/utils/test_s57_utils_extra.py ................................     [ 78%]
tests/utils/test_pg_safety.py ............................               [ 83%]
tests/core/test_layer_classification_weights.py ...                      [ 83%]
tests/core/test_undefined_name_regressions.py ..                         [ 83%]
tests/utils/test_suite_selection.py ...........                          [ 85%]
tests/core/test_environment_versions.py ...........                      [ 87%]
tests/core/test_s57_logic.py .......ss.................................. [ 93%]
.                                                                        [ 93%]
tests/utils/test_logging_utils.py ...........                            [ 95%]
tests/utils/test_buffer_zones.py ...............................         [100%]

=============================== warnings summary ===============================
tests/core/test_chart_attributes.py::test_real_lists_are_kept
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [2] tests/core/test_s57_logic.py:256: chart snapshots arrive with STORY-103
================== 663 passed, 2 skipped, 1 warning in 19.59s ==================
```
