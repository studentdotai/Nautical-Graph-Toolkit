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
"""Pure-logic unit tests for ``core/s57_data.py``: ``S57AdvancedConfig``, ``ENCDataFactory._unify_dataframe``,
``S57Updater`` version rules and ENC header extraction (on the real cells in ``tests/data/snapshots/s57``).

No database; the GDAL-dependent conversion contract is in ``test_s57_gdal_contract.py``.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from nautical_graph_toolkit.core.s57_data import ENCDataFactory, S57AdvancedConfig, S57Updater

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "s57"


@pytest.fixture
def mem_4gb(monkeypatch):
    """Deterministic available memory so batch-size maths does not depend on the test machine."""
    monkeypatch.setattr(S57AdvancedConfig, "_get_available_memory_mb", lambda self: 4096.0)


# ------------------------------------------------------------------ S57AdvancedConfig


class TestConfigBatchSize:
    def test_manual_batch_size_wins_over_auto_tune(self, mem_4gb):
        assert S57AdvancedConfig(batch_size=7).batch_size == 7

    def test_auto_tune_formula(self, mem_4gb):
        # usable = min(512, 0.6*4096) = 512 ; per file = 8*2.5 = 20 -> int(25.6) = 25
        assert S57AdvancedConfig().batch_size == 25

    def test_auto_tune_limited_by_available_memory(self, monkeypatch):
        monkeypatch.setattr(S57AdvancedConfig, "_get_available_memory_mb", lambda self: 100.0)
        # usable = min(512, 60) = 60 ; 60/20 = 3
        assert S57AdvancedConfig().batch_size == 3

    def test_auto_tune_capped_at_100(self, mem_4gb):
        c = S57AdvancedConfig(avg_file_size_mb=0.1, target_memory_usage_mb=512, memory_limit_mb=1024)
        assert c.batch_size == 100

    def test_auto_tune_off_uses_default_20(self, mem_4gb):
        assert S57AdvancedConfig(auto_tune_batch_size=False).batch_size == 20

    def test_batch_size_below_one_is_clamped(self, mem_4gb):
        assert S57AdvancedConfig(batch_size=-5).batch_size == 1

    def test_calculation_failure_falls_back_to_20(self, monkeypatch):
        def boom(self):
            raise RuntimeError("no psutil")

        monkeypatch.setattr(S57AdvancedConfig, "_get_available_memory_mb", boom)
        assert S57AdvancedConfig(validate_config=False).batch_size == 20


class TestConfigValidation:
    def test_low_memory_limit_raised_to_64(self, mem_4gb):
        assert S57AdvancedConfig(memory_limit_mb=10, target_memory_usage_mb=10).memory_limit_mb == 64

    def test_target_clipped_to_limit(self, mem_4gb):
        c = S57AdvancedConfig(memory_limit_mb=300, target_memory_usage_mb=900)
        assert c.target_memory_usage_mb == 300

    @pytest.mark.parametrize("bad", [0, -1.5])
    def test_nonpositive_file_size_reset_to_8(self, mem_4gb, bad):
        assert S57AdvancedConfig(avg_file_size_mb=bad).avg_file_size_mb == 8.0

    def test_validation_disabled_keeps_raw_values(self, mem_4gb):
        c = S57AdvancedConfig(memory_limit_mb=10, validate_config=False, batch_size=0)
        assert c.memory_limit_mb == 10 and c.batch_size == 20  # `0 or 20` default fallback

    def test_invalid_parallel_level_reset_to_strict(self, mem_4gb):
        c = S57AdvancedConfig(enable_parallel_processing=True, parallel_validation_level="yolo")
        assert c.parallel_validation_level == "strict"

    def test_parallel_workers_zero_reset_to_one(self, mem_4gb):
        assert S57AdvancedConfig(enable_parallel_processing=True, max_parallel_workers=0).max_parallel_workers == 1

    def test_sequential_mode_has_one_worker(self, mem_4gb):
        assert S57AdvancedConfig(max_parallel_workers=6).max_parallel_workers == 1

    def test_auto_worker_count_between_2_and_4(self, mem_4gb):
        assert 2 <= S57AdvancedConfig(enable_parallel_processing=True).max_parallel_workers <= 4

    def test_warnings_logged(self, mem_4gb, caplog):
        with caplog.at_level("WARNING"):
            S57AdvancedConfig(memory_limit_mb=10, target_memory_usage_mb=10)
        assert "very low" in caplog.text


class TestConfigDataset:
    def test_adjust_small_dataset(self, mem_4gb):
        c = S57AdvancedConfig()
        c.adjust_for_file_count(10)
        assert c.batch_size == 5
        c.adjust_for_file_count(2)
        assert c.batch_size == 1

    def test_adjust_noop_when_dataset_larger_or_auto_tune_off(self, mem_4gb):
        c = S57AdvancedConfig(batch_size=4)
        c.adjust_for_file_count(100)
        assert c.batch_size == 4
        off = S57AdvancedConfig(batch_size=30, auto_tune_batch_size=False)
        off.adjust_for_file_count(3)
        assert off.batch_size == 30

    def test_validate_for_dataset_metrics(self, mem_4gb):
        r = S57AdvancedConfig(batch_size=10).validate_for_dataset(25, total_size_mb=400)
        assert r["estimated_metrics"] == {"estimated_batches": 3, "estimated_peak_memory_mb": 200.0, "files_per_batch": 10}
        assert r["warnings"] == [] and len(r["recommendations"]) == 1  # 16 MB avg vs configured 8 MB

    def test_validate_for_dataset_warns_when_batch_exceeds_files(self, mem_4gb):
        r = S57AdvancedConfig(batch_size=10).validate_for_dataset(2)
        assert "exceeds file_count" in r["warnings"][0]

    def test_is_configuration_safe(self, mem_4gb):
        assert S57AdvancedConfig(batch_size=10).is_configuration_safe()
        assert not S57AdvancedConfig(batch_size=500, validate_config=False).is_configuration_safe()  # 500*20 > 0.8*4096

    def test_memory_probe_failure_falls_back_to_4gb(self, monkeypatch):
        import nautical_graph_toolkit.core.s57_data as m

        monkeypatch.setattr(m.psutil, "virtual_memory", lambda: (_ for _ in ()).throw(OSError("x")))
        assert S57AdvancedConfig(validate_config=False, batch_size=1)._get_available_memory_mb() == 4096


# ------------------------------------------------------------------ ENCDataFactory._unify_dataframe


@pytest.fixture
def unify():
    return ENCDataFactory.__new__(ENCDataFactory)._unify_dataframe  # method uses no instance state


def _raw():
    return gpd.GeoDataFrame(
        {
            "RCID": ["2", "1"],
            "OBJL": ["43", "42"],
            "DRVAL1": ["1.5", None],
            "CATWRK": ["2", "x"],
            "DSID_UPDN": ["2", "2"],
            "COLOUR": ["[1, 3]", None],
            "OBJNAM": ["a", "b"],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    ).rename_geometry("wkb_geometry")


class TestUnifyDataframe:
    def test_empty_returned_as_is(self, unify):
        e = _raw().iloc[0:0]
        assert unify(e) is e

    def test_input_not_mutated(self, unify):
        raw = _raw()
        before = raw.copy()
        unify(raw)
        pd.testing.assert_frame_equal(raw, before)

    def test_columns_lowercased_and_geometry_renamed(self, unify):
        u = unify(_raw())
        assert list(u.columns) == ["rcid", "objl", "drval1", "catwrk", "dsid_updn", "colour", "objnam", "geometry"]
        assert u.geometry.name == "geometry"

    def test_types_enforced(self, unify):
        u = unify(_raw())
        assert str(u["rcid"].dtype) == "Int32" and str(u["objl"].dtype) == "Int32"
        assert str(u["dsid_updn"].dtype) == "Int32"
        assert u["drval1"].dtype == float  # S-57 'F'
        assert str(u["catwrk"].dtype) == "Int32"  # enumerated/list-of-int -> Int32, unparsable -> <NA>
        assert u["catwrk"].isna().sum() == 1

    def test_sorted_by_rcid(self, unify):
        u = unify(_raw())
        assert u["rcid"].tolist() == [1, 2]
        assert u["objnam"].tolist() == ["b", "a"]

    def test_list_column_none_becomes_empty_list_and_json_parsed(self, unify):
        u = unify(_raw())
        by_rcid = dict(zip(u["rcid"], u["colour"]))
        assert by_rcid[1] == []
        assert [str(x) for x in by_rcid[2]] == ["1", "3"]

    def test_unparsable_numbers_become_na_not_errors(self, unify):
        g = _raw()
        g["DRVAL2"] = ["oops", "3"]
        assert unify(g)["drval2"].isna().sum() == 1


# ------------------------------------------------------------------ S57Updater (no database)


class TestShouldUpdate:
    @pytest.fixture
    def updater(self, tmp_path):
        return S57Updater("gpkg", tmp_path / "dest.gpkg")

    @pytest.mark.parametrize(
        "new, existing, force, expected",
        [
            ({"edition": 1, "update": 2}, None, False, True),  # new ENC
            ({"edition": 1, "update": 2}, {"edition": 1, "update": 2}, False, False),  # equal -> no
            ({"edition": 1, "update": 3}, {"edition": 1, "update": 2}, False, True),
            ({"edition": 1, "update": 1}, {"edition": 1, "update": 2}, False, False),
            ({"edition": 2, "update": 0}, {"edition": 1, "update": 9}, False, True),  # newer edition wins
            ({"edition": 1, "update": 9}, {"edition": 2, "update": 0}, False, False),
            ({"edition": 1, "update": 1}, {"edition": 3, "update": 0}, True, True),  # force
            ({"edition": "2", "update": "0"}, {"edition": "1", "update": "5"}, False, True),  # strings coerced
        ],
    )
    def test_version_rules(self, updater, new, existing, force, expected):
        assert updater._should_update_enc(new, existing, force) is expected


class TestUpdaterInputs:
    def test_unsupported_format(self, tmp_path):
        with pytest.raises(ValueError, match="Unsupported"):
            S57Updater("shapefile", tmp_path / "x")

    def test_postgis_requires_dict(self):
        with pytest.raises(ValueError, match="dictionary"):
            S57Updater("postgis", "not-a-dict")

    def test_file_backend_requires_path(self):
        with pytest.raises(ValueError, match="file path"):
            S57Updater("gpkg", {"a": 1})


class TestExtractEncInfo:
    @pytest.fixture
    def updater(self, tmp_path):
        return S57Updater("gpkg", tmp_path / "dest.gpkg")

    @pytest.mark.parametrize("cell", ["US5OAKFF", "US5OAKFG"])
    def test_real_cell_header(self, updater, cell):
        info = updater._extract_enc_info(RAW_DIR / cell / f"{cell}.000")
        assert info["enc_name"] == cell
        assert info["enc_name_raw"] == f"{cell}.000"
        assert info["version"] == {"edition": 1, "update": 2}  # .001/.002 applied

    def test_unreadable_file_raises(self, updater, tmp_path):
        bad = tmp_path / "BAD.000"
        bad.write_bytes(b"garbage")
        with pytest.raises(Exception):
            updater._extract_enc_info(bad)
