GATE: PASS
ROUND: 2
COMMIT: 73a4c38db8c599981e0e9740d22520ca01e10b99
CODE_FINGERPRINT: 0850e059d8d25dae
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 2, tasks 24/24)
- Checks (base_branch:dev): exit 0 in 125s
- Protected paths: none changed
- Code fingerprint: 0850e059d8d25dae (commit 73a4c38, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/utils/test_s57_classifier_extra.py ............................... [ 31%]
...                                                                      [ 31%]
tests/utils/test_bearing.py ............................................ [ 35%]
....                                                                     [ 36%]
tests/core/test_layer_classification_weights.py ...                      [ 36%]
tests/core/test_route_direction.py ......                                [ 36%]
tests/core/test_string_pulling.py .........................              [ 39%]
tests/utils/test_s57_classifier.py ....................................  [ 43%]
tests/core/test_environment_versions.py ...........                      [ 44%]
tests/core/test_static_weights_sql_counts.py ....                        [ 44%]
tests/core/test_weights.py ............................................. [ 48%]
........................................................................ [ 56%]
...............................                                          [ 59%]
tests/utils/test_s57_utils_extra.py ................................     [ 62%]
tests/core/test_forced_route_and_mask_snapshot.py ...................... [ 64%]
..............                                                           [ 65%]
tests/core/test_route_export.py .......                                  [ 66%]
tests/core/test_buffer_zone_classify.py ..........                       [ 67%]
tests/core/test_make_snapshots.py ......                                 [ 68%]
tests/utils/test_misc_utils.py .....................................     [ 71%]
tests/core/test_snapshot_integrity.py ..........................         [ 74%]
tests/utils/test_logging_utils.py ...........                            [ 75%]
tests/core/test_s57_gdal_contract.py ..................................  [ 78%]
tests/utils/test_buffer_zones.py ...............................         [ 81%]
tests/core/test_undefined_name_regressions.py ..                         [ 82%]
tests/core/test_export_debug_gpkg_snapshot.py .......................    [ 84%]
tests/core/test_s57_logic.py ........................................... [ 88%]
.                                                                        [ 88%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 91%]
tests/core/test_compare_route_baseline.py .....                          [ 91%]
tests/core/test_enc_factory_snapshot.py ..........................       [ 94%]
tests/utils/test_suite_selection.py ..........                           [ 95%]
tests/utils/test_pg_safety.py ..................................         [ 98%]
tests/core/test_graph_config_manager.py .............                    [100%]

=============================== warnings summary ===============================
tests/core/test_chart_attributes.py::test_text_that_is_not_a_list_stays_text[plain-text-object]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_chart_attributes.py::test_file_backends_return_lists[chart.gpkg-options0]
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/gdal.py:9395: RuntimeWarning: The output driver does not seem to natively support StringList type for field COLOUR. Converting it to String(JSON) instead. -mapFieldType can be used to control field type conversion.
    return _gdal.wrapper_GDALVectorTranslateDestName(*args)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1009 passed, 247 warnings in 124.22s (0:02:04) ================
```
