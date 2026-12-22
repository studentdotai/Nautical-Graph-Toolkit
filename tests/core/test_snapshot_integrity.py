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


"""The snapshots are intact, and the project agrees with values obtained without it.

* Loading a snapshot fails, and names the file, if the file is missing or its hash differs.
* Chart features are counted from the raw bytes (ISO 8211 records), without GDAL or project code.
* One edge weight is calculated by hand.

Without these, a bug that was already present when the snapshots were recorded would go unnoticed.
"""

import shutil
import struct
from collections import Counter
from unittest.mock import MagicMock

import pyogrio
import pytest
from osgeo import gdal

from nautical_graph_toolkit.core.s57_data import S57Advanced
from nautical_graph_toolkit.core.weight_calculator import WeightCalculator
from tests import _snapshots

RAW_FILES = [f"s57/{cell}/{cell}.00{n}" for cell in ("US5OAKFF", "US5OAKFG") for n in range(3)]
DATA_FILES = [_snapshots.GRAPH_GZ, _snapshots.ROUTES, _snapshots.ENC_GZ, *RAW_FILES]


# ---------------------------------------------------------------- hash check


class TestHashCheck:
    @pytest.mark.parametrize("name", DATA_FILES)
    def test_committed_file_matches_manifest(self, name):
        assert _snapshots.verify_snapshot(name) == _snapshots.SNAPSHOT_DIR / name

    def test_every_committed_file_is_checked(self):
        found = {p.relative_to(_snapshots.SNAPSHOT_DIR).as_posix() for p in _snapshots.SNAPSHOT_DIR.rglob("*") if p.is_file()}
        assert found == {*DATA_FILES, "manifest.json", "README.md"}

    @pytest.fixture(params=[
        (_snapshots.GRAPH_GZ, _snapshots.extract_graph_gpkg),
        (_snapshots.ENC_GZ, _snapshots.extract_enc_gpkg),
        (_snapshots.ROUTES, lambda dest: _snapshots.load_routes()),
    ], ids=["graph", "enc", "routes"])
    def copied(self, request, tmp_path, monkeypatch):
        """(path of a private copy of the snapshot, function that loads it)"""
        name, load = request.param
        folder = tmp_path / "snapshots"
        folder.mkdir()
        for n in (name, "manifest.json"):
            shutil.copy2(_snapshots.SNAPSHOT_DIR / n, folder / n)
        monkeypatch.setattr(_snapshots, "SNAPSHOT_DIR", folder)
        return folder / name, load

    def test_unchanged_copy_loads(self, copied, tmp_path):
        _, load = copied
        assert load(tmp_path)

    def test_changed_file_is_named(self, copied, tmp_path):
        path, load = copied
        # A trailing newline (GeoJSON) or zero byte (gzip padding) still loads, so only the hash can notice it.
        with open(path, "ab") as f:
            f.write(b"\n" if path.suffix == ".geojson" else b"\0")
        with pytest.raises(ValueError, match=path.name):
            load(tmp_path)

    def test_missing_file_is_named(self, copied, tmp_path):
        path, load = copied
        path.unlink()
        with pytest.raises(FileNotFoundError, match=f"Snapshot file is missing: {path.name}"):
            load(tmp_path)

    def test_file_without_a_recorded_hash_is_refused(self):
        with pytest.raises(ValueError, match="README.md"):
            _snapshots.verify_snapshot("README.md")


# ---------------------------------------------------------------- chart features, counted without GDAL

DEPARE, SOUNDG = 42, 129  # object class codes, IHO S-57 Appendix A

# Counted in the .000 files, so without the updates.
EXPECTED = {
    "US5OAKFF": {"features": 1215, "soundings": 258, "depth_areas": 74},
    "US5OAKFG": {"features": 2425, "soundings": 949, "depth_areas": 179},
}


def iso8211_records(data: bytes):
    """Yield ``(is_header, [(tag, field bytes), ...])`` for each ISO 8211 record."""
    start = 0
    while start < len(data):
        leader = data[start:start + 24]
        length, base = int(leader[:5]), int(leader[12:17])
        len_size, pos_size, tag_size = int(leader[20:21]), int(leader[21:22]), int(leader[23:24])
        entry = tag_size + len_size + pos_size
        directory = data[start + 24:start + base - 1]
        fields = []
        for i in range(0, len(directory), entry):
            e = directory[i:i + entry]
            size, pos = int(e[tag_size:tag_size + len_size]), int(e[tag_size + len_size:])
            fields.append((e[:tag_size].decode("ascii"), data[start + base + pos:start + base + pos + size]))
        yield leader[6:7] == b"L", fields
        start += length


def count_raw(cell: str) -> dict[str, int]:
    """Count what GDAL should return: one feature per object, one per sounding, and one DSID row."""
    objects, soundings = Counter(), 0
    for is_header, fields in iso8211_records(_snapshots.verify_snapshot(f"s57/{cell}/{cell}.000").read_bytes()):
        if is_header:
            continue
        for tag, value in fields:
            if tag == "FRID":  # RCNM(1) RCID(4) PRIM(1) GRUP(1) OBJL(2) ...
                objects[struct.unpack_from("<H", value, 7)[0]] += 1
            elif tag == "SG3D":  # 12 bytes per sounding, then a field terminator
                assert (len(value) - 1) % 12 == 0
                soundings += (len(value) - 1) // 12
    return {
        "features": sum(objects.values()) - objects[SOUNDG] + soundings + 1,
        "soundings": soundings,
        "depth_areas": objects[DEPARE],
    }


class TestCountsWithoutGdal:
    @pytest.mark.parametrize("cell", EXPECTED)
    def test_raw_files_contain_the_expected_features(self, cell):
        assert count_raw(cell) == EXPECTED[cell]

    @pytest.mark.parametrize("cell", EXPECTED)
    def test_gdal_reads_the_same_counts(self, cell):
        ds = gdal.OpenEx(
            str(_snapshots.SNAPSHOT_DIR / f"s57/{cell}/{cell}.000"), gdal.OF_VECTOR,
            open_options=["UPDATES=IGNORE", "RETURN_PRIMITIVES=OFF", "SPLIT_MULTIPOINT=ON", "ADD_SOUNDG_DEPTH=ON"],
        )
        counts = {ds.GetLayer(i).GetName(): ds.GetLayer(i).GetFeatureCount() for i in range(ds.GetLayerCount())}
        assert {"features": sum(counts.values()), "soundings": counts["SOUNDG"],
                "depth_areas": counts["DEPARE"]} == EXPECTED[cell]

    def test_converter_writes_the_same_counts(self, tmp_path):
        for cell in EXPECTED:  # .000 files only
            (tmp_path / "in" / cell).mkdir(parents=True)
            shutil.copy2(_snapshots.SNAPSHOT_DIR / f"s57/{cell}/{cell}.000", tmp_path / "in" / cell)
        out = tmp_path / "out.gpkg"
        S57Advanced(input_path=tmp_path / "in", output_dest=str(out), output_format="gpkg",
                    overwrite=True).convert_to_layers()

        counts = {name: pyogrio.read_info(out, layer=name)["features"] for name, _ in pyogrio.list_layers(out)}
        want = {key: sum(e[key] for e in EXPECTED.values()) for key in ("features", "soundings", "depth_areas")}
        assert {"features": sum(counts.values()), "soundings": counts["soundg"], "depth_areas": counts["depare"]} == want


# ---------------------------------------------------------------- one edge weight, calculated by hand


def test_one_edge_weight_calculated_by_hand(goldengate_graph):
    """Edge 10386, near the Golden Gate, for the recorded ship with a draft of 5.4 m.

    Length:     0.000644041 deg north-south x 60 = 0.038642 NM; 0.000540256 deg east-west x 60 x cos(37.8218)
                = 0.025607 NM; together sqrt(0.038642^2 + 0.025607^2) = 0.04636 NM
    Penalty:    18.2 m deep leaves 12.8 m under the keel, more than the draft, so none for depth.
                The buffer zone adds x 2.5
    Preference: 0.8, so 2.0 x (1 - 0.8 x 0.85) = 0.64; deep water divides by 1.5 = 0.426667
    Direction:  the lane runs 245 deg, the edge 146 deg: 99 deg apart, over 95, so against traffic = 200
    Weight:     0.0463874 x 2.5 x 0.426667 x 200 = 9.89597
    """
    [edge] = [d for _, _, d in goldengate_graph.edges(data=True) if d["id"] == 10386]
    assert (edge["ft_depth"], edge["ft_orient"], edge["dir_edge_fwd"], edge["wt_static_bonus"], edge["wt_zone_penalty"]) \
        == (18.2, 245.0, 146, 0.8, 2.5)

    calc = WeightCalculator(MagicMock(name="S57Classifier"))
    vessel = {"draft": 5.4, "height": 30.0, "ukc_safety_margin": 2.0, "ver_clearance_margin": 5.0, "vessel_type": "cargo"}
    penalty = calc.calculate_penalty_factor(edge, vessel) * edge["wt_zone_penalty"]
    bonus = calc.calculate_bonus_factor(edge, vessel)
    angle = calc.calculate_angular_difference(146, 245)
    direction = calc.calculate_directional_factor_from_bands(angle, list(calc.DEFAULT_ANGLE_BANDS))

    assert edge["weight"] == pytest.approx(0.04636, rel=2e-3)  # flat-earth estimate
    assert calc.calculate_blocking_factor(edge, vessel) == 1.0
    assert penalty == pytest.approx(2.5)
    assert bonus == pytest.approx(0.426667, abs=1e-6)
    assert (angle, direction) == (pytest.approx(99.0), 200.0)
    assert edge["weight"] * penalty * bonus * direction == pytest.approx(9.89597, abs=1e-4)
    assert edge["adjusted_weight"] == pytest.approx(9.89597, abs=1e-4)
