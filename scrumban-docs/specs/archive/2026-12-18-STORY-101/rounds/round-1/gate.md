GATE: PASS
ROUND: 1
COMMIT: 3c72e07d8d31f9a8d72ed28cb4b8815b660f5708
CODE_FINGERPRINT: ecb7357df531e202
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 13/13)
- Checks (base_branch:dev): exit 0 in 4s
- Protected paths: none changed
- Code fingerprint: ecb7357df531e202 (commit 3c72e07, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, mock-3.14.1
collected 359 items

tests/core/test_buffer_zone_classify.py ......                           [  1%]
tests/core/test_convert_to_directed.py .....................             [  7%]
tests/core/test_environment_versions.py ........                         [  9%]
tests/core/test_fillet_smoothing.py .................................    [ 18%]
tests/core/test_graph_config_manager.py .............                    [ 22%]
tests/core/test_string_pulling.py .........................              [ 29%]
tests/core/test_undefined_name_regressions.py ..                         [ 30%]
tests/core/test_weights.py ............................................. [ 42%]
........................................................................ [ 62%]
...............................                                          [ 71%]
tests/utils/test_bearing.py ...............................              [ 79%]
tests/utils/test_buffer_zones.py ..............................          [ 88%]
tests/utils/test_s57_classifier.py ....................................  [ 98%]
tests/utils/test_s57_utils.py ......                                     [100%]

=============================== warnings summary ===============================
tests/core/test_convert_to_directed.py::TestConvertToDirectedGdf::test_gdf_doubles_edges
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 359 passed, 1 warning in 4.26s ========================
```
