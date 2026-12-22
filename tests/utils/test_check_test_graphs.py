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


"""STORY-108: checks of the test graph recipe (``scripts/check_test_graphs.py``), without a database."""
import copy
import json
import sqlite3

import pytest
import yaml

from scripts import check_test_graphs as recipe
from tests import _pg_safety

ROOT = _pg_safety._PROJECT_ROOT
CONFIG = yaml.safe_load((ROOT / "config" / "test_graphs_config.yml").read_text())
STATE = {
    "tables": {"depare": [3, "abc"], "dsid": [1, "def"]}, "indexes": ["depare_idx"], "enc_gpkg": "123",
    "schemas": ["enc_west", "public"],
}


def changed(**parts) -> dict:
    return {**copy.deepcopy(STATE), **parts}


def test_recipe_writes_to_the_schemas_the_tests_read():
    test_cfg = yaml.safe_load((ROOT / "config" / "test_config.yml").read_text())["postgis"]
    for key in recipe.SCHEMA_KEYS:
        assert CONFIG["database"][key] == test_cfg[key]


def test_configured_schemas_are_accepted():
    assert recipe.schema_problems(CONFIG) == []


@pytest.mark.parametrize("name", ["graph", "enc_west", "", None, 'x"; DROP SCHEMA enc_west; --_test'])
def test_schema_names_without_test_ending_are_refused(name):
    config = {"database": {**CONFIG["database"], "graph_schema": name}}
    assert recipe.schema_problems(config)


def test_equal_schema_names_are_refused():
    config = {"database": dict.fromkeys(recipe.SCHEMA_KEYS, "same_test")}
    assert "different names" in recipe.schema_problems(config)[0]


def test_same_state_has_no_changes():
    assert recipe.protected_changes(CONFIG, STATE, changed(), during_run=True) == []


def test_new_schemas_are_accepted_between_runs_but_reported_during_a_run():
    after = changed(schemas=["enc_west", "graph", "public"])
    assert recipe.protected_changes(CONFIG, STATE, after) == []
    problems = recipe.protected_changes(CONFIG, STATE, after, during_run=True)
    assert len(problems) == 1 and "graph" in problems[0]


@pytest.mark.parametrize("during_run", [False, True])
@pytest.mark.parametrize(
    "part, value, expected",
    [
        ("tables", {"depare": [3, "other"], "dsid": [1, "def"]}, "depare"),
        ("tables", {"dsid": [1, "def"]}, "depare"),
        ("indexes", [], "indexes"),
        ("enc_gpkg", "456", recipe.ENC_GPKG),
    ],
)
def test_changed_charts_are_always_reported(part, value, expected, during_run):
    problems = recipe.protected_changes(CONFIG, STATE, changed(**{part: value}), during_run=during_run)
    assert len(problems) == 1 and expected in problems[0]


def test_schemas_of_tests_and_recipe_are_not_recorded():
    existing = {
        "enc_west": None, "graph": "my notes", "graph_main_test": _pg_safety.TEST_SCHEMA_TAG,
        "ngt_source_graph_test": recipe.TAG,
    }
    assert recipe.other_schemas(existing) == ["enc_west", "graph"]


@pytest.fixture
def project(tmp_path):
    """A project folder with a baseline but without the chart GeoPackage."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "test_config.yml").write_text((ROOT / "config" / "test_config.yml").read_text())
    (tmp_path / recipe.WORK_DIR).mkdir(parents=True)
    (tmp_path / recipe.WORK_DIR / "baseline.json").write_text(json.dumps(STATE))
    return tmp_path


def test_results_name_a_missing_chart_file(project):
    problems = recipe.results(project, CONFIG)
    assert len(problems) == 1
    assert recipe.ENC_GPKG in problems[0] and "scripts/import_s57.py" in problems[0]


def test_results_need_a_baseline(tmp_path):
    assert "prepare" in recipe.results(tmp_path, CONFIG)[0]


def test_prerequisites_name_everything_that_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_NAME", "")
    text = "\n".join(recipe.prerequisites(tmp_path, CONFIG))
    for part in (recipe.CHARTS, recipe.ENC_GPKG, *recipe.SCRIPTS, "PostGIS not available", "DB_NAME"):
        assert part in text
    assert list(tmp_path.iterdir()) == []  # nothing was written


def test_damaged_chart_file_gives_a_message(tmp_path):
    (tmp_path / "broken.gpkg").write_bytes(b"not a database")
    with pytest.raises(RuntimeError, match="cannot read"):
        recipe.gpkg_rows(tmp_path / "broken.gpkg", "SELECT 1 FROM edges")


def test_reading_does_not_create_a_file(tmp_path):
    with pytest.raises((RuntimeError, sqlite3.Error)):
        recipe.gpkg_rows(tmp_path / "missing.gpkg", "SELECT 1")
    assert not (tmp_path / "missing.gpkg").exists()
