GATE: PASS
ROUND: 1
COMMIT: 4e092c3aac0850cb4cab17ed2b88218b0b36d7fa
CODE_FINGERPRINT: e2034c05696561cd
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 13/13)
- Checks (base_branch:dev): exit 0 in 16s
- Protected paths: none changed
- Code fingerprint: e2034c05696561cd (commit 4e092c3, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=1949409223
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 461 items

tests/utils/test_suite_selection.py .........                            [  1%]
tests/utils/test_pg_safety.py ..........................                 [  7%]
tests/utils/test_logging_utils.py ...........                            [  9%]
tests/core/test_buffer_zone_classify.py ..........                       [ 12%]
tests/utils/test_bearing.py ............................................ [ 21%]
....                                                                     [ 22%]
tests/utils/test_s57_classifier.py ....................................  [ 30%]
tests/core/test_graph_config_manager.py .............                    [ 33%]
tests/utils/test_buffer_zones.py ..............................          [ 39%]
tests/core/test_undefined_name_regressions.py ..                         [ 40%]
tests/utils/test_s57_utils_extra.py ................................     [ 47%]
tests/core/test_convert_to_directed.py .....................             [ 51%]
tests/core/test_weights.py ............................................. [ 61%]
........................................................................ [ 77%]
...............................                                          [ 83%]
tests/core/test_string_pulling.py .........................              [ 89%]
tests/core/test_environment_versions.py ...........                      [ 91%]
tests/core/test_fillet_smoothing.py .................................    [ 98%]
tests/utils/test_s57_utils.py ......                                     [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestPropertiesConvert::test_unknown_id_and_non_numeric
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 461 passed, 1 warning in 15.42s ========================
```
