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


"""ENCDataFactory / GPKGManager read paths on real ENC data (no database).

Data: ``tests/data/snapshots/goldengate_enc.gpkg.gz`` -- the project's own ``S57Advanced`` output
for the two harbour-scale cells US5OAKFF + US5OAKFG (updates ``.001/.002`` applied by GDAL), in the
same layer/column schema as the pipeline's ``enc_west.gpkg``. Fixtures: ``tests/conftest.py``.

Oracles are independent of the code under test where possible: the manifest (built from the raw
files), the cell names (the S-57 usage band is the third character), the number of shipped update
files, and the graph clip box that was derived separately from the cells' M_COVR coverage.
"""

import geopandas as gpd
import pyogrio
import pytest
from shapely.geometry import Point, box
from shapely.ops import unary_union

CELLS = ["US5OAKFF", "US5OAKFG"]
NON_SPATIAL = {"dsid", "c_aggr", "c_asso"}


@pytest.fixture(scope="module")
def enc_manifest(snapshot_manifest):
    return snapshot_manifest["enc"]


class TestSnapshotManifest:
    def test_enc_file_matches_manifest_hash(self, enc_manifest):
        from tests._snapshots import SNAPSHOT_DIR, file_sha256

        assert file_sha256(SNAPSHOT_DIR / enc_manifest["file"]) == enc_manifest["sha256"]

    def test_manifest_records_both_cells_with_updates(self, enc_manifest):
        assert enc_manifest["cells"] == CELLS
        for cell in CELLS:
            names = sorted(k for k in enc_manifest["source_files"] if k.startswith(cell + "/"))
            assert names == [f"{cell}/{cell}.000", f"{cell}/{cell}.001", f"{cell}/{cell}.002"]


class TestGetLayer:
    def test_every_spatial_layer_matches_manifest_count(self, goldengate_enc_factory, enc_manifest):
        counts = {k: v for k, v in enc_manifest["layer_feature_counts"].items() if k not in NON_SPATIAL}
        got = {name: len(goldengate_enc_factory.get_layer(name)) for name in counts}
        assert got == counts

    def test_returns_geodataframe_in_wgs84_stamped_with_cell_name(self, goldengate_enc_factory):
        gdf = goldengate_enc_factory.get_layer("depare")
        assert isinstance(gdf, gpd.GeoDataFrame)
        assert gdf.crs.to_epsg() == 4326
        assert set(gdf["dsid_dsnm"].unique()) == set(CELLS)
        assert gdf.geometry.notna().all()

    @pytest.mark.parametrize("layer", ["depare", "lndare", "soundg", "slcons", "obstrn"])
    def test_filter_by_enc_partitions_the_layer(self, goldengate_enc_factory, layer):
        everything = goldengate_enc_factory.get_layer(layer)
        parts = {c: goldengate_enc_factory.get_layer(layer, filter_by_enc=[c]) for c in CELLS}

        assert sum(len(p) for p in parts.values()) == len(everything)
        for cell, part in parts.items():
            assert set(part["dsid_dsnm"]) <= {cell}

    def test_unknown_layer_returns_empty_geodataframe(self, goldengate_enc_factory):
        gdf = goldengate_enc_factory.get_layer("no_such_layer")
        assert isinstance(gdf, gpd.GeoDataFrame) and gdf.empty

    @pytest.mark.parametrize("layer", sorted(NON_SPATIAL))
    def test_converter_keeps_non_spatial_layers_as_is(self, goldengate_enc_gpkg, enc_manifest, layer):
        """dsid / c_aggr / c_asso have no geometry but belong to the S-57 schema (dsid stamps the layers).

        The converter passes them through untouched, and that is the intended behaviour: the table is in the
        GeoPackage with every source row. ``ENCDataFactory.get_layer`` is covered in
        ``test_layers_without_geometry.py``.
        """
        table = pyogrio.read_dataframe(goldengate_enc_gpkg, layer=layer, read_geometry=False)
        assert len(table) == enc_manifest["layer_feature_counts"][layer] > 0

    def test_dsid_lists_both_cells_with_edition_and_update_numbers(self, goldengate_enc_gpkg):
        dsid = pyogrio.read_dataframe(goldengate_enc_gpkg, layer="dsid", read_geometry=False)

        assert sorted(dsid["DSID_DSNM"]) == [f"{c}.000" for c in CELLS]
        assert (dsid["DSID_EDTN"].astype(int) == 1).all()
        assert (dsid["DSID_UPDN"].astype(int) == 2).all()   # both .001 and .002 applied


class TestSummaries:
    def test_enc_summary_reports_cells_and_applied_updates(self, goldengate_enc_factory, enc_manifest):
        summary = goldengate_enc_factory.get_enc_summary()
        updates = {c: sum(1 for k in enc_manifest["source_files"] if k.startswith(c + "/") and not k.endswith(".000"))
                   for c in CELLS}

        assert sorted(summary["enc_name"]) == [f"{c}.000" for c in CELLS]
        assert (summary["db_edition"].astype(int) == 1).all()
        for row in summary.itertuples():
            assert int(row.db_update) == updates[row.enc_name.removesuffix(".000")]

    def test_layers_summary_counts_match_manifest(self, goldengate_enc_factory, enc_manifest):
        counts = enc_manifest["layer_feature_counts"]
        summary = goldengate_enc_factory.get_layers_summary(include_empty=False)

        assert (summary["FeatureCount"] > 0).all()
        assert {r.Acronym: r.FeatureCount for r in summary.itertuples()} == {
            k: v for k, v in counts.items() if v > 0 and k in set(summary["Acronym"])
        }

    def test_include_empty_adds_only_empty_layers(self, goldengate_enc_factory):
        non_empty = goldengate_enc_factory.get_layers_summary(include_empty=False)
        with_empty = goldengate_enc_factory.get_layers_summary(include_empty=True)

        extra = with_empty[~with_empty["Acronym"].isin(non_empty["Acronym"])]
        assert len(extra) > 0 and (extra["FeatureCount"] == 0).all()

    @pytest.mark.parametrize("band, expected", [(5, CELLS), (4, []), (1, [])])
    def test_usage_band_is_third_character_of_cell_name(self, goldengate_enc_factory, band, expected):
        assert sorted(goldengate_enc_factory.get_encs_by_usage_band(band)) == expected


class TestGeographicSelection:
    def test_bounding_boxes_union_equals_independent_graph_clip_box(self, goldengate_enc_factory, snapshot_manifest):
        """Cell coverage (read by the factory) == the graph clip box derived separately from M_COVR."""
        boxes = goldengate_enc_factory.get_enc_bounding_boxes(CELLS)
        b = snapshot_manifest["bbox_lonlat"]

        assert sorted(boxes["dsid_dsnm"]) == CELLS
        assert unary_union(boxes.geometry).bounds == pytest.approx(
            (b["lon_min"], b["lat_min"], b["lon_max"], b["lat_max"]), abs=1e-9
        )

    def test_cells_tile_the_box_without_overlap(self, goldengate_enc_factory):
        ff, fg = (g for _, g in sorted(goldengate_enc_factory.get_enc_bounding_boxes(CELLS).set_index("dsid_dsnm").geometry.items()))
        assert ff.intersection(fg).area == pytest.approx(0.0, abs=1e-12)
        assert ff.touches(fg)

    @pytest.mark.parametrize(
        "probe, expected",
        [
            (Point(-122.50, 37.82), ["US5OAKFF"]),                   # west of -122.475
            (Point(-122.45, 37.82), ["US5OAKFG"]),                   # east of -122.475
            (box(-122.52, 37.81, -122.43, 37.83), CELLS),           # straddles the seam
            (Point(-120.0, 35.0), []),                                # nowhere near
        ],
        ids=["west_cell", "east_cell", "both_cells", "outside"],
    )
    def test_get_encs_by_boundary(self, goldengate_enc_factory, probe, expected):
        assert sorted(goldengate_enc_factory.get_encs_by_boundary(probe)) == expected
