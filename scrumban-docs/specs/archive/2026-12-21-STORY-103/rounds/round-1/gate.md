GATE: PASS
ROUND: 1
COMMIT: 713ee04a5aaefb98bc8a5e27ecf1f7b28098ff49
CODE_FINGERPRINT: 8b8aa3e8b2078fb8
TREE_CLEAN: no
CHECKS_SOURCE: base_branch:dev
EXIT_CODE: 0

## Summary
- Gate PASS (round 1, tasks 19/19)
- Checks (base_branch:dev): exit 0 in 72s
- Protected paths: none changed
- Code fingerprint: 8b8aa3e8b2078fb8 (commit 713ee04, clean=no)

## Protected Paths
None changed.

## Errors
None.

## Command Output (Tail)
```text
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'MASK' has 171 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCID' has 115 characters, whereas maximum allowed is 10.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCNM' has 377 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCID' has 382 characters, whereas maximum allowed is 10.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'ORNT' has 227 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'USAG' has 227 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCNM' has 1162 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'NAME_RCID' has 1191 characters, whereas maximum allowed is 10.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'ORNT' has 698 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'USAG' has 698 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'MASK' has 698 characters, whereas maximum allowed is 3.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'LNAM_REFS' has 182 characters, whereas maximum allowed is 16.
    return _ogr.Layer_CreateFeature(self, *args)

tests/core/test_s57_gdal_contract.py::TestS57UpdaterEndToEnd::test_update_applies_both_cells
  /home/vikont/miniforge3/envs/nautical/lib/python3.11/site-packages/osgeo/ogr.py:1106: RuntimeWarning: Value of field 'FFPT_RIND' has 29 characters, whereas maximum allowed is 1.
    return _ogr.Layer_CreateFeature(self, *args)

tests/utils/test_geometry_utils_snapshot.py: 240 warnings
  /home/vikont/PycharmProjects/Nautical-Graph-Toolkit/tests/utils/test_geometry_utils_snapshot.py:46: DeprecationWarning: The 'shapely.ops.transform()' function is deprecated. Use 'shapely.transform()' or 'shapely.transform_coordseq()' instead. See https://shapely.readthedocs.io/en/latest/manual.html#shapely.ops.transform for more details.
    src, buf = transform(to_m, source), transform(to_m, buffered)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
================ 800 passed, 3121 warnings in 71.12s (0:01:11) =================
```
