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
"""One real chart gives the same list attributes from PostGIS, GeoPackage and SpatiaLite."""
from pathlib import Path

import pytest

from nautical_graph_toolkit.core.s57_data import ENCDataFactory, S57Advanced, S57AdvancedConfig
from nautical_graph_toolkit.utils.s57_utils import S57Utils

CHART = (Path(__file__).resolve().parents[2]
         / "data/test_files/ENC_SET_TEST/ENC_ROOT/US2WC05M/US2WC05M.000")
LAYERS = ("lights", "bridge", "seaare", "sbdare", "depare")


@pytest.fixture
def backends(tmp_path, pg_test_schema, postgis_db_params):
    if not CHART.exists():
        pytest.skip(f"chart not found: {CHART}")
    schema = pg_test_schema("chart_attributes")
    targets = {
        "postgis": (postgis_db_params, {"schema": schema}),
        "gpkg": (str(tmp_path / "chart.gpkg"), {}),
        "spatialite": (str(tmp_path / "chart.sqlite"), {}),
    }
    factories = {}
    for name, (target, options) in targets.items():
        S57Advanced(input_path=CHART.parent, output_dest=target, output_format=name,
                    overwrite=False, config=S57AdvancedConfig(), **options).convert_to_layers()
        factories[name] = ENCDataFactory(target, **options)
    return factories


def test_list_attributes_match(backends):
    list_attributes = {a.lower() for a in S57Utils().get_attributes_by_type("L")}
    filled = 0
    for layer_name in LAYERS:
        layers = {name: f.get_layer(layer_name) for name, f in backends.items()}
        assert all(len(layer) for layer in layers.values()), layer_name
        common = list_attributes.intersection(*(layer.columns for layer in layers.values()))
        for attribute in sorted(common):
            values = {name: dict(zip(layer["rcid"], layer[attribute], strict=True))
                      for name, layer in layers.items()}
            where = f"{layer_name}.{attribute}"
            assert all(isinstance(v, list) for v in values["postgis"].values()), where
            assert values["gpkg"] == values["postgis"], where
            assert values["spatialite"] == values["postgis"], where
            filled += sum(bool(v) for v in values["postgis"].values())
    assert filled > 0  # the comparison is not only between empty lists
