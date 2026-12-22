#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""STORY-108: ``get_layer`` reads chart layers that have no geometry.

``dsid`` holds the chart information that features are stamped with; ``c_aggr`` and ``c_asso`` hold
relations between features. Real charts, no database: the Golden Gate snapshot as GeoPackage, and the
same tables converted to SpatiaLite. PostGIS is checked in ``tests/core_integ/test_enc_factory.py``.
"""
import geopandas as gpd
import pandas as pd
import pytest

from nautical_graph_toolkit.core.s57_data import ENCDataFactory

CELLS = ["US5OAKFF", "US5OAKFG"]
LAYERS = ["dsid", "c_aggr", "c_asso"]


@pytest.fixture(scope="module")
def spatialite_factory(goldengate_enc_gpkg, tmp_path_factory):
    from osgeo import gdal

    target = tmp_path_factory.mktemp("spatialite") / "goldengate.sqlite"
    result = gdal.VectorTranslate(
        str(target), str(goldengate_enc_gpkg), format="SQLite", datasetCreationOptions=["SPATIALITE=YES"],
        layers=[*LAYERS, "depare"],
    )
    if result is None:
        pytest.skip("GDAL cannot write SpatiaLite files")
    del result  # closes and writes the file
    return ENCDataFactory(str(target))


@pytest.fixture(params=["gpkg", "spatialite"])
def factory(request):
    name = "goldengate_enc_factory" if request.param == "gpkg" else "spatialite_factory"
    return request.getfixturevalue(name)


@pytest.mark.parametrize("layer", LAYERS)
def test_layer_without_geometry_is_a_table_with_every_row(factory, snapshot_manifest, layer):
    table = factory.get_layer(layer)

    assert isinstance(table, pd.DataFrame) and not isinstance(table, gpd.GeoDataFrame)
    assert len(table) == snapshot_manifest["enc"]["layer_feature_counts"][layer] > 0
    assert "geometry" not in table.columns
    assert all(c == c.lower() for c in table.columns)
    assert "dsid_dsnm" in table.columns


@pytest.mark.parametrize("layer", LAYERS)
def test_file_backends_return_the_same_table(goldengate_enc_factory, spatialite_factory, layer):
    a, b = goldengate_enc_factory.get_layer(layer), spatialite_factory.get_layer(layer)

    columns = sorted(set(a.columns) & set(b.columns))
    assert set(a.columns) ^ set(b.columns) <= {"ogc_fid"}
    keys = ["dsid_dsnm", "rcid"] if "rcid" in columns else ["dsid_dsnm"]
    a, b = (t[columns].astype(str).sort_values(keys).reset_index(drop=True) for t in (a, b))
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


@pytest.mark.parametrize("name", ["US5OAKFF", "US5OAKFF.000"])
def test_dsid_is_found_by_clean_and_original_chart_name(factory, name):
    """The table stores ``US5OAKFF.000``; features and all other layers use ``US5OAKFF``."""
    table = factory.get_layer("dsid", filter_by_enc=[name])

    assert table["dsid_dsnm"].tolist() == ["US5OAKFF.000"]


@pytest.mark.parametrize("layer", LAYERS)
def test_chart_filter_partitions_the_table(factory, layer):
    parts = [factory.get_layer(layer, filter_by_enc=[cell]) for cell in CELLS]

    assert all(isinstance(p, pd.DataFrame) for p in parts)
    assert sum(len(p) for p in parts) == len(factory.get_layer(layer)) > 0


def test_chart_filter_of_layers_with_geometry_is_unchanged(factory):
    clean = factory.get_layer("depare", filter_by_enc=["US5OAKFF"])

    assert isinstance(clean, gpd.GeoDataFrame) and clean.crs.to_epsg() == 4326
    assert set(clean["dsid_dsnm"]) == {"US5OAKFF"}
    assert clean.geometry.notna().all()


@pytest.mark.parametrize("layer", ["dsid", "depare"])
def test_chart_name_is_never_run_as_sql(factory, layer):
    assert factory.get_layer(layer, filter_by_enc=["x') OR ('1'='1"]).empty


def test_unknown_layer_is_empty(factory):
    assert factory.get_layer('dsid"; DROP TABLE dsid; --').empty
    assert not factory.get_layer("dsid").empty


def test_converting_names_works_without_geometry(factory):
    table = factory.get_layer("dsid", convert_acronyms=True)

    assert len(table) == len(CELLS)


@pytest.fixture(scope="module")
def number_list_factory(tmp_path_factory):
    """Three features of two charts, stored in an order that the chart index does not follow."""
    import sqlite3

    from osgeo import ogr, osr

    path = tmp_path_factory.mktemp("lists") / "charts.sqlite"
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    source = ogr.GetDriverByName("SQLite").CreateDataSource(str(path), options=["SPATIALITE=YES"])
    layer = source.CreateLayer("depare", srs, ogr.wkbPoint)
    for name, kind in (("rcid", ogr.OFTInteger), ("dsid_dsnm", ogr.OFTString), ("mask", ogr.OFTIntegerList),
                       ("usag", ogr.OFTIntegerList)):
        layer.CreateField(ogr.FieldDefn(name, kind))
    for rcid, chart, mask in ((1, "US5ZZZZZ", [1, 1]), (2, "US5AAAAA", [2]), (3, "US5ZZZZZ", None)):
        feature = ogr.Feature(layer.GetLayerDefn())
        feature["rcid"], feature["dsid_dsnm"] = rcid, chart
        if mask:
            feature["mask"] = mask
        feature.SetGeometry(ogr.CreateGeometryFromWkt(f"POINT ({rcid} 0)"))
        layer.CreateFeature(feature)
    del feature, layer, source  # closes and writes the file

    connection = sqlite3.connect(path)
    connection.execute("CREATE INDEX by_chart ON depare (dsid_dsnm)")
    connection.commit()
    connection.close()
    return ENCDataFactory(str(path))


@pytest.mark.parametrize("charts, expected", [
    (None, {1: [1, 1], 2: [2], 3: None}),
    (["US5ZZZZZ", "US5AAAAA"], {1: [1, 1], 2: [2], 3: None}),
    (["US5ZZZZZ"], {1: [1, 1], 3: None}),
])
def test_number_lists_are_read_from_spatialite(number_list_factory, charts, expected):
    """fiona leaves out columns with lists of numbers (``mask``, ``usag``, ...) in SpatiaLite."""
    table = number_list_factory.get_layer("depare", filter_by_enc=charts)

    assert isinstance(table, gpd.GeoDataFrame) and table.crs.to_epsg() == 4326
    assert {int(r): (m if isinstance(m, list) else None) for r, m in zip(table["rcid"], table["mask"])} == expected
    assert table["usag"].isna().all()
    assert (table.geometry.x == table["rcid"]).all()


def test_reading_number_lists_does_not_change_the_file(number_list_factory):
    import hashlib

    path = number_list_factory.manager.db_path
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    number_list_factory.get_layer("depare", filter_by_enc=["US5ZZZZZ"])

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("chart", ["US5NOONE", "x') OR ('1'='1"])
def test_number_lists_of_an_unknown_chart_are_empty(number_list_factory, chart):
    assert number_list_factory.get_layer("depare", filter_by_enc=[chart]).empty
