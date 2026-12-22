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


"""geometry_utils.Buffer / Slicer on real ENC features and the real route (Golden Gate snapshot).

The oracle for buffer distances is independent of the code under test: each source/buffer pair is
re-projected to a local azimuthal-equidistant projection centred on the feature (pyproj) and
measured there in metres with shapely. Fixtures: ``tests/conftest.py``.
"""

import math
import warnings

import numpy as np
import pytest
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import LineString, box
from shapely.ops import transform

from nautical_graph_toolkit.utils.geometry_utils import Buffer, Slicer

BUFFER_M = 500.0
LAYERS = ["uwtroc", "wrecks", "obstrn", "slcons", "lndare"]  # points, mixed point/polygon, lines, areas


def boundary_distances_m(source, buffered) -> np.ndarray:
    """Metres from every vertex of the buffer's outer ring to the source geometry (local aeqd)."""
    c = source.centroid
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=m")
    to_m = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    src, buf = transform(to_m, source), transform(to_m, buffered)
    poly = buf if buf.geom_type == "Polygon" else max(buf.geoms, key=lambda p: p.area)
    return np.array([src.distance(shapely.Point(x, y)) for x, y in poly.exterior.coords])


@pytest.fixture(scope="module")
def features(goldengate_enc_factory):
    """Up to 12 valid real features per layer (deterministic: first rows)."""
    out = {}
    for layer in LAYERS:
        gdf = goldengate_enc_factory.get_layer(layer)
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].head(12).reset_index(drop=True)
        assert len(gdf) > 0, layer
        out[layer] = gdf
    return out


@pytest.mark.parametrize("layer", LAYERS)
class TestBufferAccuracy:
    def test_fine_buffer_is_geodesically_accurate(self, features, layer):
        """UTM-reprojected buffer: every outer-ring vertex is 500 m from the source (<0.5 %)."""
        gdf = features[layer]
        buffered = Buffer.apply_buffer_fine_gdf(gdf, BUFFER_M)

        assert len(buffered) == len(gdf) and buffered.crs == gdf.crs
        for src, buf in zip(gdf.geometry, buffered.geometry):
            d = boundary_distances_m(src, buf)
            assert np.abs(d - BUFFER_M).max() / BUFFER_M < 0.005

    def test_fast_buffer_never_underestimates_and_is_stretched_north_south_by_1_over_cos_lat(self, features, layer):
        """The 'fast' buffer uses one latitude-corrected *degree* radius in both axes.

        Characterisation of documented behaviour (docstring: "slight N/S distortion at high latitudes"):
        at 37.8 N it is exact east-west but 1/cos(lat) ~ 1.27x too large north-south. It never
        under-buffers, which is the safe side for hazard zones.
        """
        gdf = features[layer]
        buffered = Buffer.apply_buffer_fast_gdf(gdf, BUFFER_M)

        for src, buf in zip(gdf.geometry, buffered.geometry):
            lat = src.centroid.y
            d = boundary_distances_m(src, buf)
            assert d.min() >= BUFFER_M * 0.99
            assert d.max() <= BUFFER_M / math.cos(math.radians(lat)) * 1.01


class TestBufferHelpers:
    def test_fast_buffer_degree_radius_formula(self, features):
        """Independent restatement: radius_deg = m / (111320 * max(cos(lat), 0.5)) for a point feature."""
        pt = features["uwtroc"].geometry.iloc[0]
        buffered = Buffer.apply_buffer_fast_gdf(features["uwtroc"].iloc[[0]], 1000.0).geometry.iloc[0]
        expected_deg = 1000.0 / (111320.0 * max(math.cos(math.radians(pt.y)), 0.5))

        east_extent = buffered.bounds[2] - pt.x
        assert east_extent == pytest.approx(expected_deg, rel=1e-3)

    def test_nm_to_degrees_roundtrip(self):
        assert Buffer._nm_to_degrees(60.0) == pytest.approx(1.0, rel=0.01)  # 1 NM ~ 1 arc-minute of latitude
        assert Buffer._degrees_to_nm(Buffer._nm_to_degrees(7.5), latitude=0.0) == pytest.approx(7.5, rel=0.02)

    def test_create_buffer_contains_source_and_grows_with_distance(self, features):
        geom = features["lndare"].geometry.iloc[0]
        near, far = Buffer.create_buffer(geom, 0.5), Buffer.create_buffer(geom, 2.0)

        assert near.contains(geom) and far.contains(near)

    @pytest.mark.parametrize(
        "layer, expected",
        [("uwtroc", "fine"), ("wrecks", "fine"), ("slcons", "fine"), ("lndare", "fine"), ("depcnt", "fast")],
    )
    def test_resolve_method_auto_on_real_layers(self, goldengate_enc_factory, layer, expected):
        """Point/area/mixed layers need the accurate buffer; a lines-only layer (depth contours) may use fast."""
        assert Buffer.resolve_method("auto", goldengate_enc_factory.get_layer(layer)) == expected

    def test_resolve_method_explicit_choice_wins(self, features):
        assert Buffer.resolve_method("fast", features["uwtroc"]) == "fast"


class TestSlicerOnRealRoute:
    @pytest.fixture(scope="class")
    def route(self, goldengate_routes):
        return LineString(goldengate_routes["pass2"]["coords"])

    def test_four_quadrants_reassemble_the_route(self, route):
        """Slicing at the route's mid lat/lon partitions it: piece lengths sum to the original."""
        minx, miny, maxx, maxy = route.bounds
        mx, my = (minx + maxx) / 2, (miny + maxy) / 2
        pieces = [
            Slicer.slice_by_bbox(route, north=maxy, east=mx, south=my, west=minx),
            Slicer.slice_by_bbox(route, north=maxy, east=maxx, south=my, west=mx),
            Slicer.slice_by_bbox(route, north=my, east=mx, south=miny, west=minx),
            Slicer.slice_by_bbox(route, north=my, east=maxx, south=miny, west=mx),
        ]
        assert sum(p.length for p in pieces) == pytest.approx(route.length, rel=1e-9)

    def test_slice_stays_inside_box(self, route):
        minx, miny, maxx, maxy = route.bounds
        mx = (minx + maxx) / 2
        west_half = Slicer.slice_by_bbox(route, east=mx)

        assert not west_half.is_empty
        assert west_half.bounds[2] <= mx + 1e-12
        assert west_half.length < route.length

    def test_partial_bounds_default_to_geometry_bounds(self, route):
        assert Slicer.slice_by_bbox(route, north=route.bounds[3] + 1).equals(route)

    def test_no_bounds_returns_input_unchanged(self, route):
        assert Slicer.slice_by_bbox(route) is route

    def test_disjoint_box_returns_empty(self, route):
        far = Slicer.slice_by_bbox(route, north=0.1, east=0.1, south=0.0, west=0.0)
        assert far.is_empty

    def test_rejects_non_geometry(self):
        with pytest.raises(TypeError):
            Slicer.slice_by_bbox("not a geometry", north=1.0)
