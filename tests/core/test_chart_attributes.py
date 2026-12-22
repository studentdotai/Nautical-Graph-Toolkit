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
# You should have received in the LICENSE file at the root of this repository.
"""Chart attributes stored as text give the same result with every pandas text type.

pandas 2 stores text as ``object`` and pandas 3 as ``str``. Both are tested here with whichever
pandas is installed, because the column types are set explicitly.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from osgeo import gdal, ogr, osr
from shapely.geometry import LineString, Point, box

from nautical_graph_toolkit.core.s57_data import ENCDataFactory
from nautical_graph_toolkit.core.weights import Weights

# The type of a text column on pandas 2, on pandas 3, and when the user asks for "string".
TEXT_TYPES = {
    "object": object,
    "str": pd.StringDtype("python", na_value=np.nan),
    "string": pd.StringDtype("python", na_value=pd.NA),
}
text_types = pytest.mark.parametrize("dtype", TEXT_TYPES.values(), ids=TEXT_TYPES.keys())


# ─── List attributes ──────────────────────────────────────────────────────────

def load_colour(values, dtype):
    """COLOUR values after loading, in the original order."""
    layer = gpd.GeoDataFrame(
        {"RCID": range(len(values)), "COLOUR": pd.Series(values, dtype=dtype)},
        geometry=[Point(0, 0)] * len(values), crs=4326,
    )
    factory = ENCDataFactory.__new__(ENCDataFactory)  # the method uses no instance state
    return factory._unify_dataframe(layer)["colour"].tolist()


@text_types
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA], ids=["None", "NaN", "NA"])
def test_list_text_is_parsed_and_missing_becomes_empty(dtype, missing):
    assert load_colour(['["1","3"]', missing, "[4, null]"], dtype) == [["1", "3"], [], ["4"]]


@text_types
def test_column_with_only_missing_values(dtype):
    assert load_colour([None, None], dtype) == [[], []]


@text_types
@pytest.mark.parametrize("bad", [
    "[bad",
    "[__import__('os').getcwd()]",
    "[" * 200_000,
    "[" + "9" * 5_000 + "]",
    "3",
], ids=["malformed", "code", "deep-nesting", "long-number", "plain-text"])
def test_text_that_is_not_a_list_stays_text(dtype, bad):
    assert load_colour([bad, '["1"]'], dtype) == [bad, ["1"]]


def test_real_lists_are_kept():
    assert load_colour([["1", "3"], None, [2]], object) == [["1", "3"], [], ["2"]]


def test_other_types_are_left_alone():
    assert load_colour([7, '["1"]'], object) == [7, '["1"]']


LIST_VALUES = [["1", "3"], None, ["4"]]


def list_layer():
    """A layer with a native list field, as the S-57 driver delivers it."""
    source = ogr.GetDriverByName("Memory").CreateDataSource("chart")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    layer = source.CreateLayer("lights", srs, ogr.wkbPoint)
    layer.CreateField(ogr.FieldDefn("RCID", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("COLOUR", ogr.OFTStringList))
    for rcid, values in enumerate(LIST_VALUES):
        feature = ogr.Feature(layer.GetLayerDefn())
        feature["RCID"] = rcid
        if values is not None:
            feature["COLOUR"] = values
        feature.SetGeometry(ogr.CreateGeometryFromWkt("POINT (0 0)"))
        layer.CreateFeature(feature)
    return source


@pytest.mark.parametrize("name, options", [
    ("chart.gpkg", {"format": "GPKG"}),
    ("chart.sqlite", {"format": "SQLite", "datasetCreationOptions": ["SPATIALITE=YES"]}),
])
def test_file_backends_return_lists(tmp_path, spatialite_available, name, options):
    written = gdal.VectorTranslate(str(tmp_path / name), list_layer(), **options)
    assert written is not None
    del written  # closes the file

    colour = ENCDataFactory(tmp_path / name).get_layer("lights")["colour"].tolist()
    assert colour == [["1", "3"], [], ["4"]]


# ─── Numeric attributes ───────────────────────────────────────────────────────

CLEARANCE = {"bridge": {"column": "ft_hor_clearance", "attributes": ["horclr"],
                        "aggregation": "min", "dtype": float}}


def text(values, dtype):
    return pd.Series(values, dtype=dtype)


def enrich(config, attributes, stored=None, names=True):
    """Enrich two edges. All features lie on the first edge; nothing lies on the second."""
    edges = gpd.GeoDataFrame(
        {"id": [1, 2]}, geometry=[LineString([(0, 0), (1, 1)]), LineString([(5, 5), (6, 6)])],
        crs=4326,
    )
    if stored is not None:
        edges[next(iter(config.values()))["column"]] = stored
    count = len(next(iter(attributes.values())))
    features = gpd.GeoDataFrame(attributes, geometry=[box(-1, -1, 2, 2)] * count, crs=4326)
    if names:
        features["dsid_dsnm"] = "US5AAAAA"
    before = features.copy()
    result, _ = Weights(None)._enrich_edges_core_gdf(
        edges, config, box(-9, -9, 9, 9), ["US5AAAAA"], feature_loader=lambda _: features,
        soundg_buffer_meters=0,
    )
    pd.testing.assert_frame_equal(features, before)  # the loader's table is not changed
    return result[next(iter(config.values()))["column"]]


def assert_numbers(column, expected):
    assert column.dtype == np.float64
    np.testing.assert_array_equal(column.to_numpy(), expected)


@text_types
@pytest.mark.parametrize("names", [True, False], ids=["with-chart-name", "without"])
def test_smallest_number_is_chosen_not_first_in_the_alphabet(dtype, names):
    assert_numbers(enrich(CLEARANCE, {"horclr": text(["9", "10"], dtype)}, names=names), [9, np.nan])


@text_types
def test_largest_number_is_chosen_for_max(dtype):
    config = {"bridge": {**CLEARANCE["bridge"], "aggregation": "max"}}
    assert_numbers(enrich(config, {"horclr": text(["9", "10"], dtype)}), [10, np.nan])


@text_types
def test_invalid_value_does_not_hide_a_valid_one(dtype):
    assert_numbers(enrich(CLEARANCE, {"horclr": text(["10", "#x", None], dtype)}), [10, np.nan])


@text_types
def test_only_invalid_text_gives_a_missing_value(dtype):
    assert_numbers(enrich(CLEARANCE, {"horclr": text(["#x", "wide"], dtype)}), [np.nan, np.nan])


@text_types
def test_two_attributes_are_combined_as_numbers(dtype):
    config = {"bridge": {"column": "ft_ver_clearance", "attributes": ["verclr", "vercsa"],
                         "aggregation": "min", "dtype": float}}
    attributes = {"verclr": text(["10", None], dtype), "vercsa": text(["9", "#x"], dtype)}
    assert_numbers(enrich(config, attributes), [9, np.nan])


@text_types
def test_depth_layers_are_compared_as_numbers(dtype):
    config = {"depare": {"column": "ft_depth", "attributes": ["drval1"],
                         "aggregation": "min", "dtype": float}}
    assert_numbers(enrich(config, {"drval1": text(["9", "10", "#x"], dtype)}), [9, np.nan])


@text_types
def test_depth_layers_combine_two_attributes_as_numbers(dtype):
    config = {"depare": {"column": "ft_depth", "attributes": ["drval1", "drval2"],
                         "aggregation": "min", "dtype": float}}
    attributes = {"drval1": text(["10"], dtype), "drval2": text(["9"], dtype)}
    assert_numbers(enrich(config, attributes), [9, np.nan])


@text_types
def test_stored_text_column_can_be_enriched_again(dtype):
    stored = text(["12.5", "7.5"], dtype)
    assert_numbers(enrich(CLEARANCE, {"horclr": [9.0]}, stored=stored), [9, 7.5])


@text_types
def test_stored_text_that_is_not_a_number_becomes_missing(dtype):
    stored = text(["12.5", "wide"], dtype)
    assert_numbers(enrich(CLEARANCE, {"horclr": [9.0]}, stored=stored), [9, np.nan])


def test_numbers_give_the_same_result_as_before():
    assert_numbers(enrich(CLEARANCE, {"horclr": [10.0, 9.0, np.nan]}), [9, np.nan])


@text_types
def test_attributes_without_a_numeric_type_stay_text(dtype):
    config = {"bridge": {"column": "ft_note", "attributes": ["inform"], "aggregation": "min"}}
    stored = pd.Series([None, None], dtype=object)
    result = enrich(config, {"inform": text(["b", "a"], dtype)}, stored=stored)
    assert result.tolist()[0] == "a"
