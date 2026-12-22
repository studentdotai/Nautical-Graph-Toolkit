GATE: PASS
ROUND: 1
COMMIT: 680a86d554110cdbb477d2004723c328a4939f3d
CODE_FINGERPRINT: 4c9bf593b6fc69db
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 20s
- Protected paths: none changed
- Code fingerprint: 4c9bf593b6fc69db (commit 680a86d, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=89009328
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 591 items

tests/utils/test_suite_selection.py ...........                          [  1%]
tests/core/test_graph_config_manager.py .............                    [  4%]
tests/core/test_s57_logic.py ss......................................... [ 11%]
.                                                                        [ 11%]
tests/utils/test_buffer_zones.py ...............................         [ 16%]
tests/core/test_buffer_zone_classify.py ..........                       [ 18%]
tests/core/test_weights_workflow_sessions.py ................            [ 21%]
tests/core/test_weights.py ............................................. [ 28%]
........................................................................ [ 40%]
...............................                                          [ 46%]
tests/utils/test_pg_safety.py ............................               [ 50%]
tests/core/test_undefined_name_regressions.py ..                         [ 51%]
tests/utils/test_s57_utils_extra.py ................................     [ 56%]
tests/core/test_string_pulling.py .........................              [ 60%]
tests/utils/test_s57_classifier.py ....................................  [ 67%]
tests/core/test_convert_to_directed.py .....................             [ 70%]
tests/utils/test_logging_utils.py ...........                            [ 72%]
tests/utils/test_bearing.py ............................................ [ 79%]
....                                                                     [ 80%]
tests/core/test_environment_versions.py ...........                      [ 82%]
tests/utils/test_s57_utils.py ......                                     [ 83%]
tests/core/test_fillet_smoothing.py .................................    [ 89%]
tests/core/test_chart_attributes.py .................................... [ 95%]
.............................                                            [100%]

=============================== warnings summary ===============================
tests/core/test_s57_logic.py::TestUnifyDataframe::test_types_enforced
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_chart_attributes.py::test_file_backends_return_lists[chart.gpkg-options0]
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/gdal.py:9395: RuntimeWarning: The output driver does not seem to natively support StringList type for field COLOUR. Converting it to String(JSON) instead. -mapFieldType can be used to control field type conversion.
    return _gdal.wrapper_GDALVectorTranslateDestName(*args)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [2] tests/core/test_s57_logic.py:242: chart snapshots arrive with STORY-103
================= 589 passed, 2 skipped, 2 warnings in 19.29s ==================
```
