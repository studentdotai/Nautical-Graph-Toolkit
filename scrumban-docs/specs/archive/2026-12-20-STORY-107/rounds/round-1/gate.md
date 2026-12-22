GATE: PASS
ROUND: 1
COMMIT: d063b4d9e1c0551cd8258e728b3e51006c27c39e
CODE_FINGERPRINT: 19829cf2e766d804
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 11/11)
- Checks (base_branch:dev): exit 0 in 20s
- Protected paths: none changed
- Code fingerprint: 19829cf2e766d804 (commit d063b4d, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
All checks passed!
============================= test session starts ==============================
platform linux -- Python 3.11.18, pytest-8.4.1, pluggy-1.6.0
Using --randomly-seed=962090334
rootdir: /home/vikont/PycharmProjects/Nautical-Graph-Toolkit
configfile: pytest.ini
plugins: anyio-4.12.0, randomly-5.1.0, xdist-3.9.0, mock-3.14.1, cov-7.1.0
collected 665 items

tests/core/test_buffer_zone_classify.py ..........                       [  1%]
tests/core/test_string_pulling.py .........................              [  5%]
tests/utils/test_s57_classifier_extra.py ............................... [  9%]
...                                                                      [ 10%]
tests/utils/test_suite_selection.py ...........                          [ 12%]
tests/utils/test_s57_classifier.py ....................................  [ 17%]
tests/utils/test_misc_utils.py .....................................     [ 23%]
tests/core/test_undefined_name_regressions.py ..                         [ 23%]
tests/utils/test_s57_utils_extra.py ................................     [ 28%]
tests/core/test_convert_to_directed.py .....................             [ 31%]
tests/core/test_graph_config_manager.py .............                    [ 33%]
tests/utils/test_s57_utils.py ......                                     [ 34%]
tests/utils/test_pg_safety.py ............................               [ 38%]
tests/utils/test_buffer_zones.py ...............................         [ 43%]
tests/core/test_s57_logic.py ss......................................... [ 49%]
.                                                                        [ 49%]
tests/utils/test_logging_utils.py ...........                            [ 51%]
tests/core/test_weights_workflow_sessions.py ................            [ 53%]
tests/core/test_fillet_smoothing.py .................................    [ 58%]
tests/core/test_chart_attributes.py .................................... [ 64%]
.............................                                            [ 68%]
tests/utils/test_bearing.py ............................................ [ 75%]
....                                                                     [ 75%]
tests/core/test_weights.py ............................................. [ 82%]
........................................................................ [ 93%]
...............................                                          [ 97%]
tests/core/test_layer_classification_weights.py ...                      [ 98%]
tests/core/test_environment_versions.py ...........                      [100%]

=============================== warnings summary ===============================
tests/utils/test_s57_utils_extra.py::TestPropertiesConvert::test_free_text_passthrough
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_chart_attributes.py::test_file_backends_return_lists[chart.gpkg-options0]
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/gdal.py:9395: RuntimeWarning: The output driver does not seem to natively support StringList type for field COLOUR. Converting it to String(JSON) instead. -mapFieldType can be used to control field type conversion.
    return _gdal.wrapper_GDALVectorTranslateDestName(*args)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [2] tests/core/test_s57_logic.py:256: chart snapshots arrive with STORY-103
================= 663 passed, 2 skipped, 2 warnings in 19.59s ==================
```
