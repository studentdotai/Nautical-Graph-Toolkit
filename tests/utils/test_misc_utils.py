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

"""Unit tests for utils.misc_utils (Miscellaneous, CoordinateConverter)."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

from nautical_graph_toolkit.utils.misc_utils import CoordinateConverter, Miscellaneous


class TestMiscellaneous:
    def test_perf_test_runs_function_n_times(self, capsys):
        calls = []
        Miscellaneous.perf_test(lambda: calls.append(1), name="probe", iterations=3)
        assert len(calls) == 3
        assert "'probe' executed 3 times" in capsys.readouterr().out

    def test_shp_to_gdf_reprojects(self, tmp_path):
        path = tmp_path / "pts.geojson"
        # Hand-written: GeoDataFrame.to_file trips a pyproj WktVersion enum bug under coverage tracing.
        path.write_text('{"type":"FeatureCollection","features":[{"type":"Feature",'
                        '"properties":{"a":1},"geometry":{"type":"Point","coordinates":[10,50]}}]}')
        out = Miscellaneous.shp_to_gdf(str(path), crs=3857)
        assert out.crs.to_epsg() == 3857
        assert out.geometry.iloc[0].x == pytest.approx(1113194.9, abs=1)

    def test_polygon_to_geojson(self):
        gj = Miscellaneous.shapely_polygon_to_geojson(Polygon([(0, 0), (1, 0), (1, 1)]))
        assert gj["type"] == "Polygon"
        assert len(gj["coordinates"][0]) == 4

    def test_standardize_enc_name_renames_and_copies(self):
        df = pd.DataFrame({"dsid_dsnm": ["US5CA11M"]})
        out = Miscellaneous._standardize_enc_name_column(df)
        assert list(out.columns) == ["ENC_NAME"]
        assert list(df.columns) == ["dsid_dsnm"]  # input untouched

    def test_standardize_enc_name_noop_without_column(self):
        df = pd.DataFrame({"x": [1]})
        assert list(Miscellaneous._standardize_enc_name_column(df).columns) == ["x"]

    def test_name_list_to_bands(self):
        names = ["US1AK01M", "US2AK01M", "US3AK01M", "US4AK01M", "US5CA11M", "US6CA11M", "US5CA12M"]
        bands = Miscellaneous.name_list_to_bands(names)
        assert bands == {
            "Overview": ["US1AK01M"], "General": ["US2AK01M"], "Coastal": ["US3AK01M"],
            "Approach": ["US4AK01M"], "Harbour": ["US5CA11M", "US5CA12M"], "Berthing": ["US6CA11M"],
        }

    def test_name_list_to_bands_empty_and_unknown(self):
        assert Miscellaneous.name_list_to_bands([]) == {}
        # short names and band digits outside 1-6 are dropped
        assert Miscellaneous.name_list_to_bands(["US", "US9XX"]) == {}

    def test_gdf_to_df_extracts_point_coordinates(self):
        gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(1, 2), Point(3, 4)], crs=4326)
        out = Miscellaneous.gdf_to_df(gdf)
        assert "geometry" not in out.columns
        assert out["longitude"].tolist() == [1, 3]
        assert out["latitude"].tolist() == [2, 4]

    def test_gdf_to_df_non_point_just_drops_geometry(self):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Polygon([(0, 0), (1, 0), (1, 1)])], crs=4326)
        out = Miscellaneous.gdf_to_df(gdf)
        assert list(out.columns) == ["a"]

    def test_miles_to_decimal(self):
        assert Miscellaneous.miles_to_decimal(60) == 1.0
        assert Miscellaneous.miles_to_decimal(0) == 0.0


class TestCoordinateConverter:
    @pytest.mark.parametrize("deg,mins,hemi,expected", [
        (49, 30, "N", 49.5), (49, 30, "S", -49.5),
        (16, 0, "e", 16.0), (118, 20.7, "W", -118.345),
    ])
    def test_dmh_to_decimal(self, deg, mins, hemi, expected):
        assert CoordinateConverter.dmh_to_decimal(deg, mins, hemi) == pytest.approx(expected)

    @pytest.mark.parametrize("hemi", ["X", "", None, 5])
    def test_dmh_to_decimal_bad_hemisphere(self, hemi):
        with pytest.raises(ValueError):
            CoordinateConverter.dmh_to_decimal(1, 1, hemi)

    @pytest.mark.parametrize("val,is_lat,expected", [
        (49.5, True, (49, 30.0, "N")), (-49.5, True, (49, 30.0, "S")),
        (16.25, False, (16, 15.0, "E")), (-118.5, False, (118, 30.0, "W")),
    ])
    def test_decimal_to_dmh(self, val, is_lat, expected):
        d, m, h = CoordinateConverter.decimal_to_dmh(val, is_lat)
        assert (d, h) == (expected[0], expected[2])
        assert m == pytest.approx(expected[1])

    def test_roundtrip(self):
        d, m, h = CoordinateConverter.decimal_to_dmh(-33.8675, True)
        assert CoordinateConverter.dmh_to_decimal(d, m, h) == pytest.approx(-33.8675)

    def test_string_to_float(self):
        assert CoordinateConverter.string_to_float("1.5") == 1.5
        assert CoordinateConverter.string_to_float("abc") == 0.0
        assert CoordinateConverter.string_to_float(None) == 0.0

    @pytest.mark.parametrize("s,expected", [
        ("016 55,6 E", 16 + 55.6 / 60),
        ("118 20.7 W", -(118 + 20.7 / 60)),
        ("49' 25,4 N", 49 + 25.4 / 60),
        ("10 S", -10 / 60),  # two parts: minutes only, degrees default 0
    ])
    def test_dms_string_to_decimal(self, s, expected):
        assert CoordinateConverter.dms_string_to_decimal(s) == pytest.approx(expected)

    @pytest.mark.parametrize("s", [None, "", "   ", 12, "N", "garbage text here"])
    def test_dms_string_invalid_returns_zero(self, s):
        assert CoordinateConverter.dms_string_to_decimal(s) == 0.0


class TestGdfToDfStory107:
    """STORY-107: other geometry is dropped without an error, and no coordinates are added."""

    def test_mixed_geometry_types_drop_geometry_without_coordinates(self):
        gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(1, 2), Polygon([(0, 0), (1, 0), (1, 1)])])
        out = Miscellaneous.gdf_to_df(gdf)
        assert type(out) is pd.DataFrame
        assert list(out.columns) == ["a"]

    def test_missing_geometry_drops_geometry_without_coordinates(self):
        gdf = gpd.GeoDataFrame({"a": [1, 2]}, geometry=[Point(1, 2), None])
        out = Miscellaneous.gdf_to_df(gdf)
        assert type(out) is pd.DataFrame
        assert list(out.columns) == ["a"]

    def test_table_without_rows(self):
        gdf = gpd.GeoDataFrame({"a": [1]}, geometry=[Point(1, 2)], crs="EPSG:4326").iloc[:0]
        out = Miscellaneous.gdf_to_df(gdf)
        assert type(out) is pd.DataFrame
        assert out.empty and list(out.columns) == ["a"]
