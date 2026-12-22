GATE: PASS
ROUND: 1
COMMIT: 23f6bc3fcc39feb04b23f4539735604436c5d801
CODE_FINGERPRINT: cc01c3080cc12143
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 13/13)
- Checks (base_branch:dev): exit 0 in 21s
- Protected paths: none changed
- Code fingerprint: cc01c3080cc12143 (commit 23f6bc3, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=3806830367
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 466 items

tests/core/test_graph_config_manager.py .............                    [  2%]
tests/utils/test_s57_utils_extra.py ................................     [  9%]
tests/utils/test_pg_safety.py ............................               [ 15%]
tests/utils/test_logging_utils.py ...........                            [ 18%]
tests/core/test_buffer_zone_classify.py ..........                       [ 20%]
tests/utils/test_suite_selection.py ...........                          [ 22%]
tests/core/test_string_pulling.py .........................              [ 27%]
tests/core/test_fillet_smoothing.py .................................    [ 34%]
tests/core/test_environment_versions.py ...........                      [ 37%]
tests/utils/test_s57_utils.py ......                                     [ 38%]
tests/core/test_weights.py ............................................. [ 48%]
........................................................................ [ 63%]
...............................                                          [ 70%]
tests/core/test_convert_to_directed.py .....................             [ 74%]
tests/utils/test_s57_classifier.py ....................................  [ 82%]
tests/utils/test_bearing.py ............................................ [ 92%]
....                                                                     [ 92%]
tests/utils/test_buffer_zones.py ...............................         [ 99%]
tests/core/test_undefined_name_regressions.py ..                         [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestLookups::test_attribute_name_case_insensitive
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 466 passed, 1 warning in 21.00s ========================
```
