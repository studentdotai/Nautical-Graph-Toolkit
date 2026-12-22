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

"""The check that protects the working schemas notices real changes in PostgreSQL.

Uses only a throwaway schema. ``production_schema_guard`` in ``conftest.py`` runs the same two functions
on the working schemas before the first and after the last integration test.
"""

import pytest
from sqlalchemy import text

from tests._pg_safety import content_changes, schema_content


@pytest.mark.parametrize("statement, expected", [
    ("UPDATE {s}.kept SET note = 'x' WHERE id = 2", ["{s}.kept has other content (same row count)"]),
    ("UPDATE {s}.kept SET geom = ST_Translate(geom, 0.0001, 0) WHERE id = 1",
     ["{s}.kept has other content (same row count)"]),
    ("DELETE FROM {s}.kept WHERE id = 1", ["{s}.kept has other content (2 -> 1 rows)"]),
    ("CREATE TABLE {s}.added (id int)", ["{s}.added is new"]),
    ("DROP TABLE {s}.empty", ["{s}.empty is gone"]),
    ("UPDATE {s}.kept SET note = note", []),  # rows are rewritten in another order, with the same content
])
def test_change_in_a_schema_is_reported(postgis_engine, pg_test_schema, statement, expected):
    schema = pg_test_schema("guard")
    with postgis_engine.begin() as conn:
        conn.execute(text(f"CREATE TABLE {schema}.kept (id int, note text, geom public.geometry)"))
        conn.execute(text(f"INSERT INTO {schema}.kept VALUES (1, 'a', public.ST_Point(1, 1)), (2, NULL, NULL)"))
        conn.execute(text(f"CREATE TABLE {schema}.empty (id int)"))
    before = schema_content(postgis_engine, [schema])
    assert before.keys() == {f"{schema}.kept", f"{schema}.empty"}

    with postgis_engine.begin() as conn:
        conn.execute(text(statement.format(s=schema)))

    assert content_changes(before, schema_content(postgis_engine, [schema])) == [e.format(s=schema) for e in expected]
