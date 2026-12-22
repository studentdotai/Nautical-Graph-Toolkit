GATE: PASS
ROUND: 2
COMMIT: 0ede9269de818a81f038490f64f874ef809e473e
CODE_FINGERPRINT: 990c8967f04085c1
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 2, tasks 13/13)
- Checks (base_branch:dev): exit 0 in 20s
- Protected paths: none changed
- Code fingerprint: 990c8967f04085c1 (commit 0ede926, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=385270236
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 466 items

tests/utils/test_s57_classifier.py ....................................  [  7%]
tests/utils/test_bearing.py ............................................ [ 17%]
....                                                                     [ 18%]
tests/core/test_string_pulling.py .........................              [ 23%]
tests/core/test_graph_config_manager.py .............                    [ 26%]
tests/utils/test_s57_utils_extra.py ................................     [ 33%]
tests/core/test_buffer_zone_classify.py ..........                       [ 35%]
tests/utils/test_suite_selection.py ...........                          [ 37%]
tests/utils/test_buffer_zones.py ...............................         [ 44%]
tests/utils/test_pg_safety.py ............................               [ 50%]
tests/core/test_weights.py ............................................. [ 59%]
........................................................................ [ 75%]
...............................                                          [ 81%]
tests/utils/test_s57_utils.py ......                                     [ 83%]
tests/core/test_environment_versions.py ...........                      [ 85%]
tests/core/test_undefined_name_regressions.py ..                         [ 86%]
tests/core/test_fillet_smoothing.py .................................    [ 93%]
tests/core/test_convert_to_directed.py .....................             [ 97%]
tests/utils/test_logging_utils.py ...........                            [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestLookups::test_frames_exposed
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 466 passed, 1 warning in 19.49s ========================
```
