GATE: PASS
ROUND: 1
COMMIT: d4f2b8efb9307e65dde80053e181d65d6dabb758
CODE_FINGERPRINT: 0ea473ca73dbdf9b
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 12/12)
- Checks (base_branch:dev): exit 0 in 124s
- Protected paths: none changed
- Code fingerprint: 0ea473ca73dbdf9b (commit d4f2b8e, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_compare_route_baseline.py .....                          [ 40%]
tests/core/weights/test_postgis_table_manager.py ......................  [ 42%]
tests/core/weights/test_enrichment.py ...................                [ 44%]
tests/core/test_forced_route_and_mask_snapshot.py ...................... [ 46%]
..............                                                           [ 47%]
tests/core/test_export_debug_gpkg_snapshot.py .......................    [ 50%]
tests/utils/test_suite_selection.py ..........                           [ 51%]
tests/utils/test_buffer_zones.py ...............................         [ 54%]
tests/core/test_make_snapshots.py ......                                 [ 54%]
tests/utils/test_source_distribution.py ....                             [ 55%]
tests/core/test_undefined_name_regressions.py ..                         [ 55%]
tests/core/test_weights_workflow_sessions.py ................            [ 56%]
tests/utils/test_pg_safety.py ..................................         [ 60%]
tests/core/test_s57_logic.py ........................................... [ 64%]
.                                                                        [ 64%]
tests/core/test_layer_classification_weights.py ...                      [ 64%]
tests/core/test_environment_versions.py ...........                      [ 65%]
tests/core/weights/test_dynamic_weights.py .....................         [ 68%]
tests/utils/test_logging_utils.py ...........                            [ 69%]
tests/core/test_snapshot_integrity.py ..........................         [ 71%]
tests/core/test_pathfinding_snapshot.py ................................ [ 74%]
...                                                                      [ 75%]
tests/core/test_convert_to_directed.py .....................             [ 77%]
tests/core/test_static_weights_sql_counts.py ....                        [ 77%]
tests/core/test_route_direction.py ......                                [ 78%]
tests/utils/test_geometry_utils_snapshot.py .........................    [ 80%]
tests/utils/test_s57_classifier.py ....................................  [ 84%]
tests/utils/test_s57_utils_extra.py ................................     [ 87%]
tests/core/test_s57_gdal_contract.py ..................................  [ 90%]
tests/utils/test_s57_classifier_extra.py ............................... [ 93%]
...                                                                      [ 94%]
tests/core/weights/test_weights_open.py ...........................      [ 96%]
tests/core/weights/test_static_weights.py .............................. [ 99%]
...                                                                      [100%]

=============================== warnings summary ===============================
tests/core/test_layers_without_geometry.py::test_layer_without_geometry_is_a_table_with_every_row[gpkg-c_asso]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5489: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

tests/core/test_chart_attributes.py::test_file_backends_return_lists[chart.gpkg-options0]
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/gdal.py:9395: RuntimeWarning: The output driver does not seem to natively support StringList type for field COLOUR. Converting it to String(JSON) instead. -mapFieldType can be used to control field type conversion.
    return _gdal.wrapper_GDALVectorTranslateDestName(*args)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 1013 passed, 247 warnings in 123.11s (0:02:03) ================
```
