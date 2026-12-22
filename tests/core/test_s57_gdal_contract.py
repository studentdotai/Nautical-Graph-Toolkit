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


"""GDAL / S-57 contract tests on the real raw NOAA cells US5OAKFF + US5OAKFG.

Purpose: a GDAL (or Python / library) upgrade must not silently change what the converters
produce. Everything here runs on the shipped raw ``.000/.001/.002`` files
(``tests/data/snapshots/s57/``) and needs no database.

Oracles
-------
* An independent OGR read of the raw cells with the open options written out in this file
  (not taken from the code under test). Per-layer feature counts must match it exactly.
* ``UPDATES=APPLY`` vs ``UPDATES=IGNORE``: the updates must change the data (proves the
  converters really apply them).
* ``S57Advanced.convert_to_layers`` output vs the shipped ``goldengate_enc.gpkg`` (regeneration
  check, a regression pin: it fails if a new GDAL changes the converter output).
"""

from __future__ import annotations

import geopandas as gpd
import pyogrio
import pytest
from osgeo import gdal

from nautical_graph_toolkit.core.s57_data import S57Advanced, S57Base
from tests._snapshots import SNAPSHOT_DIR, extract_enc_gpkg, file_sha256, load_manifest

CELLS = ("US5OAKFF", "US5OAKFG")
RAW_DIR = SNAPSHOT_DIR / "s57"

# Written out here on purpose: the contract is "these options give these counts".
OGR_OPTIONS = [
    "RETURN_PRIMITIVES=OFF",
    "SPLIT_MULTIPOINT=ON",
    "ADD_SOUNDG_DEPTH=ON",
    "LNAM_REFS=ON",
    "RECODE_BY_DSSI=ON",
    "LIST_AS_STRING=OFF",
]


def ogr_counts(cell: str, updates: str) -> dict[str, int]:
    """Independent OGR read: {S-57 layer name: feature count} (empty layers included)."""
    ds = gdal.OpenEx(
        str(RAW_DIR / cell / f"{cell}.000"), gdal.OF_VECTOR, open_options=OGR_OPTIONS + [f"UPDATES={updates}"]
    )
    try:
        return {ds.GetLayer(i).GetName(): ds.GetLayer(i).GetFeatureCount() for i in range(ds.GetLayerCount())}
    finally:
        ds = None


def gpkg_counts(path) -> dict[str, int]:
    return {name: pyogrio.read_info(path, layer=name)["features"] for name, _ in pyogrio.list_layers(path)}


@pytest.fixture(scope="module")
def oracle_apply():
    return {c: ogr_counts(c, "APPLY") for c in CELLS}


@pytest.fixture(scope="module")
def oracle_ignore():
    return {c: ogr_counts(c, "IGNORE") for c in CELLS}


@pytest.fixture(scope="module")
def base_out(tmp_path_factory):
    """S57Base.convert_by_enc once for both cells -> one GeoPackage per cell."""
    out = tmp_path_factory.mktemp("s57base")
    S57Base(RAW_DIR, out, "gpkg", overwrite=True).convert_by_enc()
    return out


@pytest.fixture(scope="module")
def advanced_gpkg(tmp_path_factory):
    """S57Advanced.convert_to_layers once -> one merged layer GeoPackage."""
    out = tmp_path_factory.mktemp("s57adv") / "adv.gpkg"
    S57Advanced(input_path=RAW_DIR, output_dest=str(out), output_format="gpkg", overwrite=True).convert_to_layers()
    return out


@pytest.fixture(scope="module")
def shipped_enc(tmp_path_factory):
    return extract_enc_gpkg(tmp_path_factory.mktemp("shipped_enc"))


# ---------------------------------------------------------------- shipped files


class TestRawFiles:
    def test_hashes_match_manifest(self):
        files = load_manifest()["raw_s57"]["files"]
        assert len(files) == 6
        for rel, meta in files.items():
            assert file_sha256(RAW_DIR / rel) == meta["sha256"], rel

    def test_hashes_equal_those_the_enc_snapshot_was_built_from(self):
        m = load_manifest()
        assert m["raw_s57"]["files"] == m["enc"]["source_files"]


# ---------------------------------------------------------------- GDAL driver


class TestS57Driver:
    def test_driver_registered(self):
        assert gdal.GetDriverByName("S57") is not None

    @pytest.mark.parametrize("cell", CELLS)
    def test_cell_opens_with_expected_layers(self, cell, oracle_apply):
        counts = oracle_apply[cell]
        assert {"DSID", "M_COVR", "DEPARE", "SOUNDG"} <= set(counts)
        assert counts["DSID"] == 1

    def test_total_feature_counts_pinned(self, oracle_apply):
        assert {c: sum(v.values()) for c, v in oracle_apply.items()} == {"US5OAKFF": 1221, "US5OAKFG": 2429}

    @pytest.mark.parametrize("cell", CELLS)
    def test_updates_change_the_data(self, cell, oracle_apply, oracle_ignore):
        assert sum(oracle_apply[cell].values()) > sum(oracle_ignore[cell].values())

    def test_update_deltas_pinned(self, oracle_apply, oracle_ignore):
        delta = {c: sum(oracle_apply[c].values()) - sum(oracle_ignore[c].values()) for c in CELLS}
        assert delta == {"US5OAKFF": 6, "US5OAKFG": 4}

    @pytest.mark.parametrize("cell", CELLS)
    def test_dsid_edition_and_update(self, cell):
        """Both cells ship edition 1 with updates .001 and .002 -> update number 2 when applied."""
        ds = gdal.OpenEx(
            str(RAW_DIR / cell / f"{cell}.000"), gdal.OF_VECTOR, open_options=OGR_OPTIONS + ["UPDATES=APPLY"]
        )
        feat = ds.GetLayerByName("DSID").GetNextFeature()
        assert feat.GetField("DSID_DSNM") == f"{cell}.000"
        assert (feat.GetField("DSID_EDTN"), feat.GetField("DSID_UPDN")) == ("1", "2")

    @pytest.mark.parametrize("cell", CELLS)
    def test_dsid_update_number_without_updates(self, cell):
        ds = gdal.OpenEx(
            str(RAW_DIR / cell / f"{cell}.000"), gdal.OF_VECTOR, open_options=OGR_OPTIONS + ["UPDATES=IGNORE"]
        )
        assert ds.GetLayerByName("DSID").GetNextFeature().GetField("DSID_UPDN") == "0"


class TestAttributeDecoding:
    """Invariants of decoded S-57 attributes that any correct driver must satisfy."""

    @pytest.fixture(scope="class")
    def depare(self, shipped_enc):
        return gpd.read_file(shipped_enc, layer="depare")

    def test_depth_range_ordered(self, depare):
        both = depare.dropna(subset=["DRVAL1", "DRVAL2"])
        assert len(both) > 100
        assert (both["DRVAL1"] <= both["DRVAL2"]).all()

    def test_soundg_depth_equals_point_z(self, shipped_enc):
        """ADD_SOUNDG_DEPTH=ON: DEPTH attribute is the Z of the (split) point."""
        s = gpd.read_file(shipped_enc, layer="soundg")
        assert len(s) > 1000
        assert s.geometry.has_z.all()
        assert (s["DEPTH"] - s.geometry.z).abs().max() < 1e-9

    def test_coordinates_inside_cell_region(self, shipped_enc):
        for layer in ("depare", "soundg"):
            b = gpd.read_file(shipped_enc, layer=layer).total_bounds
            assert -122.65 < b[0] and b[2] < -122.3 and 37.7 < b[1] and b[3] < 37.95


# ---------------------------------------------------------------- S57Base


class TestS57Base:
    def test_one_gpkg_per_cell(self, base_out):
        assert sorted(p.name for p in base_out.glob("*.gpkg")) == [f"{c}.gpkg" for c in CELLS]

    @pytest.mark.parametrize("cell", CELLS)
    def test_layers_and_counts_match_oracle(self, base_out, cell, oracle_apply):
        assert gpkg_counts(base_out / f"{cell}.gpkg") == oracle_apply[cell]

    def test_missing_input_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            S57Base(tmp_path / "nope", tmp_path, "gpkg")

    def test_unsupported_format_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="Unsupported"):
            S57Base(RAW_DIR, tmp_path, "shapefile")

    def test_no_s57_files_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            S57Base(tmp_path, tmp_path / "o", "gpkg").find_s57_files()


# ---------------------------------------------------------------- S57Advanced


class TestS57Advanced:
    def test_merged_counts_equal_sum_of_oracles(self, advanced_gpkg, oracle_apply):
        """Layer-wise: merged feature count == FF count + FG count (lower-case names; empty layers omitted)."""
        expected: dict[str, int] = {}
        for counts in oracle_apply.values():
            for name, n in counts.items():
                expected[name.lower()] = expected.get(name.lower(), 0) + n
        expected = {k: v for k, v in expected.items() if v > 0}
        # Pinned quirk: the unified schema also creates the four (empty) primitive layers.
        expected.update({"connectednode": 0, "edge": 0, "face": 0, "isolatednode": 0})
        assert gpkg_counts(advanced_gpkg) == expected

    def test_every_feature_stamped_with_its_cell(self, advanced_gpkg, oracle_apply):
        """DSID_DSNM stamps the cell name (no .000) on every feature; per-cell counts equal the oracle."""
        for layer in ("depare", "soundg", "m_covr"):
            gdf = gpd.read_file(advanced_gpkg, layer=layer)
            by_cell = gdf["DSID_DSNM"].value_counts().to_dict()
            expected = {c: oracle_apply[c][layer.upper()] for c in CELLS if oracle_apply[c].get(layer.upper())}
            assert by_cell == expected, layer
            assert gdf["DSID_EDTN"].eq(1).all() and gdf["DSID_UPDN"].eq(2).all()

    def test_dsid_layer_keeps_raw_name_and_versions(self, advanced_gpkg):
        d = gpd.read_file(advanced_gpkg, layer="dsid").sort_values("DSID_DSNM")
        assert d["DSID_DSNM"].tolist() == ["US5OAKFF.000", "US5OAKFG.000"]
        assert d["DSID_EDTN"].astype(int).tolist() == [1, 1]
        assert d["DSID_UPDN"].astype(int).tolist() == [2, 2]

    def test_output_equals_shipped_enc_snapshot(self, advanced_gpkg, shipped_enc):
        """Regeneration check: converter output today == the committed snapshot, layer by layer."""
        got, ref = gpkg_counts(advanced_gpkg), gpkg_counts(shipped_enc)
        assert got == ref
        for layer in ("depare", "soundg", "lndare", "dsid"):
            a = gpd.read_file(advanced_gpkg, layer=layer)
            b = gpd.read_file(shipped_enc, layer=layer)
            assert list(a.columns) == list(b.columns), layer
            key = [c for c in ("DSID_DSNM", "LNAM", "RCID") if c in a.columns]
            a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
            spatial = "geometry" in a.columns
            if spatial:
                assert a.geometry.geom_equals_exact(b.geometry, 1e-9).all(), layer
                a, b = a.drop(columns="geometry"), b.drop(columns="geometry")
            assert a.astype(str).equals(b.astype(str)), layer

    def test_overwrite_false_leaves_existing_destination_untouched(self, tmp_path, caplog):
        """Pinned behaviour: batch failures are logged as warnings, not raised, and the file is not modified.

        (Maintainer finding: a caller gets no exception when the destination already exists.)
        """
        out = tmp_path / "x.gpkg"
        out.write_bytes(b"not a geopackage")
        with caplog.at_level("WARNING"):
            S57Advanced(input_path=RAW_DIR, output_dest=str(out), output_format="gpkg", overwrite=False).convert_to_layers()
        assert out.read_bytes() == b"not a geopackage"
        assert "Error processing batch" in caplog.text

    def test_gdal_config_restored_after_conversion(self, advanced_gpkg):
        assert gdal.GetConfigOption("OGR_S57_LIST_AS_STRING") != "OFF"


# ---------------------------------------------------------------- S57Updater end-to-end (GeoPackage, OGR-only)


@pytest.fixture(scope="module")
def updated_db(tmp_path_factory):
    """DB built from the bare ``.000`` base files (edition 1, update 0), then updated from the full cells.

    Returns (db path, counts before, first report, second report, counts after the second run).
    """
    import os
    import shutil

    from nautical_graph_toolkit.core.s57_data import S57Updater

    work = tmp_path_factory.mktemp("updater")
    base = work / "base"
    for cell in CELLS:
        (base / cell).mkdir(parents=True)
        shutil.copy2(RAW_DIR / cell / f"{cell}.000", base / cell / f"{cell}.000")
    db = work / "db.gpkg"
    S57Advanced(input_path=base, output_dest=str(db), output_format="gpkg", overwrite=True).convert_to_layers()
    before = gpkg_counts(db)

    cwd = os.getcwd()
    os.chdir(work)  # update reports are written to ./update_reports
    # The updater commits per feature; without fsync the test is CPU-bound (~10 s) instead of disk-bound (~80 s).
    prev_sync = gdal.GetConfigOption("OGR_SQLITE_SYNCHRONOUS")
    gdal.SetConfigOption("OGR_SQLITE_SYNCHRONOUS", "OFF")
    try:
        first = S57Updater("gpkg", db).update_from_location(RAW_DIR)
        mid = gpkg_counts(db)
        second = S57Updater("gpkg", db).update_from_location(RAW_DIR)
    finally:
        gdal.SetConfigOption("OGR_SQLITE_SYNCHRONOUS", prev_sync)
        os.chdir(cwd)
    return db, before, first, mid, second, gpkg_counts(db)


class TestS57UpdaterEndToEnd:
    def test_base_without_updates_has_fewer_features(self, updated_db, oracle_ignore):
        _, before, *_ = updated_db
        assert sum(before.values()) == sum(sum(v.values()) for v in oracle_ignore.values()) == 3640

    def test_update_applies_both_cells(self, updated_db):
        _, _, first, *_ = updated_db
        assert len(first["updated"]) == 2 and not first["errors"] and not first["skipped"]

    def test_counts_after_update_equal_oracle_and_shipped_snapshot(self, updated_db, oracle_apply, shipped_enc):
        _, _, _, mid, *_ = updated_db
        assert sum(mid.values()) == sum(sum(v.values()) for v in oracle_apply.values()) == 3650
        ref = gpkg_counts(shipped_enc)
        assert {k: v for k, v in mid.items() if v} == {k: v for k, v in ref.items() if v}

    def test_dsid_versions_after_update(self, updated_db):
        db = updated_db[0]
        d = gpd.read_file(db, layer="dsid")
        assert sorted(zip(d["DSID_DSNM"], d["DSID_EDTN"].astype(int), d["DSID_UPDN"].astype(int))) == [
            ("US5OAKFF.000", 1, 2),
            ("US5OAKFG.000", 1, 2),
        ]

    def test_second_run_is_a_noop(self, updated_db):
        _, _, _, mid, second, after = updated_db
        assert len(second["skipped"]) == 2 and not second["updated"] and not second["errors"]
        assert after == mid  # no duplicated features

    def test_no_duplicate_features(self, updated_db):
        db = updated_db[0]
        for layer in ("depare", "soundg"):
            g = gpd.read_file(db, layer=layer)
            # SPLIT_MULTIPOINT: split soundings share RCID, so the identity is (cell, RCID, position)
            key = g[["DSID_DSNM", "RCID"]].assign(wkb=g.geometry.to_wkb())
            assert not key.duplicated().any(), layer
