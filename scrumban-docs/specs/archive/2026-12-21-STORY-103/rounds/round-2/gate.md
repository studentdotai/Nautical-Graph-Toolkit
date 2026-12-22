GATE: PASS
ROUND: 2
COMMIT: 99d4296f4947b424a388f2ef8bd31482db92be62
CODE_FINGERPRINT: 0de68eaf6318d00a
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 2, tasks 19/19)
- Checks (base_branch:dev): exit 0 in 81s
- Protected paths: none changed
- Code fingerprint: 0de68eaf6318d00a (commit 99d4296, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCID' has 382 characters, whereas maximum allowed is 10.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'ORNT' has 227 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'USAG' has 227 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCNM' has 1162 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCID' has 1191 characters, whereas maximum allowed is 10.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'ORNT' has 698 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'USAG' has 698 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'MASK' has 698 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'LNAM_REFS' has 182 characters, whereas maximum allowed is 16.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_no_duplicate_features
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'FFPT_RIND' has 29 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_logic.py::TestUnifyDataframe::test_list_column_none_becomes_empty_list_and_json_parsed
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/utils/s57_utils.py:151: Pandas4Warning: The inplace keyword in DataFrame.dropna is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    prop_df.dropna(subset=['ID', 'Acronym'], inplace=True)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[east_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[both_cells]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[west_cell]
tests/core/test_enc_factory_snapshot.py::TestGeographicSelection::test_get_encs_by_boundary[outside]
tests/core/test_enc_factory_snapshot.py::TestSummaries::test_enc_summary_reports_cells_and_applied_updates
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/src/nautical_graph_toolkit/core/s57_data.py:5436: Pandas4Warning: The inplace keyword in DataFrame.rename is deprecated and will be removed in a future version (PDEP-8).
  See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
    df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 801 passed, 3121 warnings in 79.84s (0:01:19) =================
```
