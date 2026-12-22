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


"""Every chart layer has the same content in PostGIS, GeoPackage and SpatiaLite.

The charts in ``paths.enc_root`` (config/test_config.yml) are converted with ``S57Advanced`` into a
tagged ``factory_<worker>_test`` schema and two files, and read back with ``ENCDataFactory``. All layers
are compared; one layer that differs or cannot be read fails the test. Without a database, only the two
files are compared.

    pytest -m integration -p no:randomly tests/core_integ/test_enc_factory.py -v -s
"""

import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from nautical_graph_toolkit.core.s57_data import ENCDataFactory, S57Advanced, S57AdvancedConfig

NON_SPATIAL = ["c_aggr", "c_asso", "dsid"]
# Row numbers that each backend assigns itself.
BACKEND_COLUMNS = {"ogc_fid"}


def as_text(value) -> str:
    """One text form per value, whichever type the backend returned."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ", ".join(as_text(v) for v in value) + "]"
    if pd.isna(value):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, float, np.number)):
        return f"{float(value):.9g}"
    return str(value)


def comparable(table: pd.DataFrame) -> pd.DataFrame:
    """Values as text and geometry as WKB, with rows in an order that does not depend on the backend."""
    out = {}
    for column in sorted(set(table.columns) - BACKEND_COLUMNS):
        values = table[column]
        if column == "geometry":
            out[column] = gpd.GeoSeries(values).normalize().to_wkb(hex=True)
        else:
            out[column] = [as_text(v) for v in values]
    frame = pd.DataFrame(out)
    return frame.sort_values(list(frame.columns)).reset_index(drop=True)


def differences(a: pd.DataFrame, b: pd.DataFrame) -> str:
    """Describe how two versions of one layer differ; empty text if they are equal."""
    if a.empty and b.empty:
        return ""
    if len(a) != len(b):
        return f"{len(a)} and {len(b)} rows"
    only_in_one = sorted((set(a.columns) ^ set(b.columns)) - BACKEND_COLUMNS)
    a, b = (comparable(t.drop(columns=only_in_one, errors="ignore")) for t in (a, b))
    changed = {c: int((a[c] != b[c]).sum()) for c in a.columns if (a[c] != b[c]).any()}
    return "; ".join([f"columns only in one backend: {only_in_one}"] * bool(only_in_one)
                     + [f"rows that differ per column: {changed}"] * bool(changed))


@pytest.fixture(scope="module")
def factories(request, enc_root, postgis_engine_optional, keep_test_output) -> dict[str, ENCDataFactory]:
    """The same charts converted into every available backend."""
    output_dir = Path(__file__).parent / "test_output" / "enc_factory"
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)

    def convert(destination, output_format, overwrite=True, **options):
        S57Advanced(input_path=enc_root, output_dest=destination, output_format=output_format,
                    overwrite=overwrite, config=S57AdvancedConfig(), **options).convert_to_layers()

    result = {}
    for name, output_format in (("charts.gpkg", "gpkg"), ("charts.sqlite", "spatialite")):
        convert(str(output_dir / name), output_format)
        result[output_format] = ENCDataFactory(source=str(output_dir / name))
    if postgis_engine_optional is not None:
        params = request.getfixturevalue("postgis_db_params")
        schema = request.getfixturevalue("pg_session_schema")(
            request.getfixturevalue("test_config")["integration"]["schemas"]["factory"])
        # overwrite=True would recreate the schema without its tag, and cleanup would refuse it.
        convert(params, "postgis", overwrite=False, schema=schema)
        result["postgis"] = ENCDataFactory(source=params, schema=schema)
    yield result
    if not keep_test_output:
        shutil.rmtree(output_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def layers(factories) -> list[str]:
    import fiona

    return sorted(fiona.listlayers(str(factories["gpkg"].manager.gpkg_path)))


@pytest.mark.slow
def test_every_layer_is_the_same_in_all_backends(factories, layers):
    assert len(layers) > 100
    problems, with_data = [], 0
    for layer in layers:
        reference = factories["gpkg"].get_layer(layer)
        with_data += not reference.empty
        for name, factory in factories.items():
            if name == "gpkg":
                continue
            try:
                problem = differences(reference, factory.get_layer(layer))
            except Exception as error:  # report every layer, not only the first one that fails
                problem = f"{type(error).__name__}: {error}"
            if problem:
                problems.append(f"{layer}, gpkg and {name}: {problem}")
    print(f"\n  {len(layers)} layers compared, {with_data} with data, backends: {', '.join(factories)}")
    assert not problems, "Layers differ:\n" + "\n".join(problems)
    assert with_data > 100


@pytest.mark.parametrize("layer", NON_SPATIAL)
def test_layers_without_geometry_can_be_filtered_by_chart(factories, layer):
    charts = [name.removesuffix(".000") for name in factories["gpkg"].get_layer("dsid")["dsid_dsnm"]]
    chart = "US3CA52M"
    assert chart in charts
    parts = {name: factory.get_layer(layer, filter_by_enc=[chart]) for name, factory in factories.items()}
    for name, part in parts.items():
        assert not isinstance(part, gpd.GeoDataFrame) and len(part) > 0, name
        assert {v.removesuffix(".000") for v in part["dsid_dsnm"]} == {chart}, name
        assert differences(parts["gpkg"], part) == "", name


def test_one_changed_value_is_reported(factories):
    """The comparison above would be worthless if it could not fail."""
    layer = factories["gpkg"].get_layer("depare")
    assert differences(layer, layer.sample(frac=1, random_state=0)) == ""  # row order does not matter

    value = layer.copy()
    value.loc[0, "drval1"] = 1234.5
    assert "drval1" in differences(layer, value)

    moved = layer.copy()
    moved.loc[0, "geometry"] = moved.geometry.iloc[0].buffer(0.001)
    assert "geometry" in differences(layer, moved)

    both = differences(layer, value.drop(columns="drval2"))  # a missing column does not hide the wrong value
    assert "drval1" in both and "drval2" in both

    assert "rows" in differences(layer, layer.iloc[1:])
