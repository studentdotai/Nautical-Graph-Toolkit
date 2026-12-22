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


"""
Shared fixtures for tests/core/weights/ (mocked ENCDataFactory — no DB or file I/O).
"""

import pytest
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString

from nautical_graph_toolkit.core.weights import Weights, WeightsOpen


@pytest.fixture
def mock_factory(mocker):
    """ENCDataFactory mock: fake GPKG path, every layer read returns an empty GeoDataFrame."""
    factory = mocker.MagicMock(name="ENCDataFactory")
    factory.db_path = "/fake/path.gpkg"
    factory.get_layer.return_value = gpd.GeoDataFrame(
        {'geometry': []}, crs="EPSG:4326"
    )
    return factory


@pytest.fixture
def weights_instance(mock_factory):
    return Weights(mock_factory)


@pytest.fixture
def sample_edges_gdf():
    lines = [
        LineString([(0.0, 0.0), (0.01, 0.0)]),    # edge 0 — near origin
        LineString([(0.1, 0.0), (0.11, 0.0)]),    # edge 1 — offset, no overlap
    ]
    return gpd.GeoDataFrame(
        {'geometry': lines, 'weight': [1000.0, 1000.0]},
        crs="EPSG:4326",
    )


@pytest.fixture
def weights_open_instance(mock_factory):
    return WeightsOpen(mock_factory)


@pytest.fixture
def dynamic_edges_gdf():
    """Edges with ft_depth, ft_sounding, ft_ver_clearance for dynamic weight testing."""
    lines = [
        LineString([(0.0, 0.0), (0.01, 0.0)]),    # edge 0 — shallow (UKC = 3m)
        LineString([(0.1, 0.0), (0.11, 0.0)]),     # edge 1 — deep (UKC = 30m)
        LineString([(0.2, 0.0), (0.21, 0.0)]),     # edge 2 — grounding (UKC = -1m)
        LineString([(0.3, 0.0), (0.31, 0.0)]),     # edge 3 — no depth
    ]
    return gpd.GeoDataFrame({
        'geometry': lines,
        'weight': [1000.0, 1000.0, 1000.0, 1000.0],
        'ft_depth': [8.0, 35.0, 4.0, np.nan],       # draft=5.0 → UKC: 3, 30, -1, NaN
        'ft_sounding': [np.nan, np.nan, np.nan, np.nan],
        'ft_ver_clearance': [np.nan, np.nan, np.nan, np.nan],
        'wt_static_blocking': [1.0, 1.0, 1.0, 1.0],
        'wt_static_penalty': [1.0, 1.0, 1.0, 1.0],
        'wt_static_bonus': [0.0, 0.0, 0.0, 0.0],
    }, crs="EPSG:4326")


@pytest.fixture
def dynamic_edges_with_tracking():
    """Edges crafted to individually trigger clearance, hazard, and anchorage tracking."""
    lines = [
        LineString([(0.0, 0.0), (0.01, 0.0)]),    # edge 0 — tight vertical clearance
        LineString([(0.1, 0.0), (0.11, 0.0)]),     # edge 1 — sounding hazard
        LineString([(0.2, 0.0), (0.21, 0.0)]),     # edge 2 — anchorage bonus
        LineString([(0.3, 0.0), (0.31, 0.0)]),     # edge 3 — neutral (no special features)
    ]
    # draft=5, height=20; default clearance_safety=3 → 21m < 20+3=23 → tight clearance
    # snd_ukc for edge 1 = 7-5=2, which is 0 < ukc ≤ draft=5 → moderate sounding risk (wrecks layer)
    return gpd.GeoDataFrame({
        'geometry': lines,
        'weight': [1000.0] * 4,
        'ft_depth': [20.0, 20.0, 20.0, 20.0],
        'ft_ver_clearance': [21.0, np.nan, np.nan, np.nan],
        'ft_sounding': [np.nan, 7.0, np.nan, np.nan],
        'ft_sounding_wrecks': [np.nan, 7.0, np.nan, np.nan],  # WeightsOpen reads per-layer columns
        'ft_sounding_obstrn': [np.nan, np.nan, np.nan, np.nan],
        'ft_anchorage': [np.nan, np.nan, 1.0, np.nan],
        'wt_static_blocking': [1.0] * 4,
        'wt_static_penalty': [1.0] * 4,
        'wt_static_bonus': [0.0] * 4,
    }, crs="EPSG:4326")


@pytest.fixture
def conn(mocker):
    """SQLAlchemy connection mock for PostgisTableManager SQL-emission tests."""
    return mocker.MagicMock(name="conn")
