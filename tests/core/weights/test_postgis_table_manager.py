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
tests/core/weights/test_postgis_table_manager.py

PostgisTableManager SQL builders and name sanitising.

Shared fixtures live in tests/core/weights/conftest.py.
"""

from types import SimpleNamespace

import pytest

from nautical_graph_toolkit.utils.postgis_table_manager import (
    PostgisTableManager, _sanitize_for_name,
)


def _scalar(value):
    """Result stub whose ``.scalar()`` returns *value* (COUNT(*) queries)."""
    return SimpleNamespace(scalar=lambda: value)


class TestPostgisTableManagerInit:

    def test_valid_memory_params(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"',
                                  temp_buffers='512MB', work_mem='1GB',
                                  maintenance_work_mem='4GB')
        assert mgr.temp_buffers == '512MB'
        assert mgr.work_mem == '1GB'
        assert mgr.maintenance_work_mem == '4GB'

    def test_invalid_memory_param_raises(self, conn):
        with pytest.raises(ValueError, match="Invalid temp_buffers"):
            PostgisTableManager(conn, '"graph"."edges"', temp_buffers='invalid')

    def test_default_memory_params(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        assert mgr.temp_buffers == '256MB'
        assert mgr.work_mem == '256MB'

    def test_temp_name_derived_from_table(self, conn):
        mgr1 = PostgisTableManager(conn, '"graph"."edges"')
        mgr2 = PostgisTableManager(conn, '"graph"."other_edges"')
        assert mgr1.temp_name != mgr2.temp_name
        assert mgr1.temp_name.startswith('_tmp_bulk_')
        assert len(mgr1.temp_name) == len('_tmp_bulk_') + 8


class TestPostgisTableManagerCreateDrop:

    def test_create_emits_correct_sql(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"',
                                  temp_buffers='256MB', work_mem='256MB')
        mgr.create({'id': 'INTEGER PRIMARY KEY', 'ft_depth': 'DOUBLE PRECISION'})

        calls = [str(c.args[0]) for c in conn.execute.call_args_list]
        assert 'SET temp_buffers = \'256MB\'' in calls[0]
        assert 'SET work_mem = \'256MB\'' in calls[1]
        assert any('CREATE TEMP TABLE' in c and 'ON COMMIT DROP' in c for c in calls)
        assert mgr._created is True

    def test_create_adds_unique_index_when_no_pk(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.create({'id': 'INTEGER', 'ft_depth': 'DOUBLE PRECISION'})

        calls = [str(c.args[0]) for c in conn.execute.call_args_list]
        assert any('CREATE UNIQUE INDEX' in c for c in calls)

    def test_create_skips_index_when_pk_inline(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.create({'id': 'INTEGER PRIMARY KEY', 'ft_depth': 'DOUBLE PRECISION'})

        calls = [str(c.args[0]) for c in conn.execute.call_args_list]
        assert not any('CREATE UNIQUE INDEX' in c for c in calls)

    def test_drop_emits_sql(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.drop()
        conn.execute.assert_called_once()
        sql = str(conn.execute.call_args[0][0])
        assert 'DROP TABLE IF EXISTS' in sql
        assert mgr._temp_name in sql

    def test_drop_idempotent(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.drop()
        mgr.drop()
        assert conn.execute.call_count == 2


class TestPostgisTableManagerAddColumns:

    def test_add_columns_emits_alter_table(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr._created = True
        mgr.add_columns({'wt_depth': 'DOUBLE PRECISION', 'wt_depth_n': 'INTEGER'})

        calls = [str(c.args[0]) for c in conn.execute.call_args_list]
        assert len(calls) == 2
        assert all('ALTER TABLE' in c and 'ADD COLUMN IF NOT EXISTS' in c for c in calls)


class TestPostgisTableManagerUpsert:

    def test_upsert_from_select_returns_rowcount(self, conn):
        conn.execute.return_value = SimpleNamespace(rowcount=42)

        mgr = PostgisTableManager(conn, '"graph"."edges"')
        sql = f"INSERT INTO {mgr.temp_name} (id, ft_depth) SELECT 1, 2.5"
        count = mgr.upsert_from_select(sql, {'param': 'val'})

        assert count == 42
        conn.execute.assert_called_once()


class TestPostgisTableManagerBulkUpdate:

    def test_bulk_update_generates_correct_sql(self, conn):
        conn.execute.return_value = SimpleNamespace(rowcount=100)

        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.bulk_update_from(['ft_depth', 'ft_sounding'])

        sql = str(conn.execute.call_args[0][0])
        assert 'UPDATE' in sql
        assert 'ft_depth = COALESCE(t.ft_depth, e.ft_depth)' in sql
        assert 'ft_sounding = COALESCE(t.ft_sounding, e.ft_sounding)' in sql
        assert f'FROM {mgr.temp_name} t' in sql

    def test_bulk_update_with_source_expr(self, conn):
        conn.execute.return_value = SimpleNamespace(rowcount=50)

        mgr = PostgisTableManager(conn, '"graph"."edges"')
        mgr.bulk_update_from(
            ['ft_depth'],
            source_expr={'ft_depth': "LEAST(t.ft_depth, 0.0)"}
        )

        sql = str(conn.execute.call_args[0][0])
        assert 'LEAST(t.ft_depth, 0.0)' in sql


class TestPostgisTableManagerShouldUseCtas:

    def test_above_threshold_returns_true(self, conn):
        # temp_count=900, main_count=1000
        conn.execute.side_effect = [
            _scalar(900),
            _scalar(1000),
        ]
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        assert mgr.should_use_ctas(0.5) is True

    def test_below_threshold_returns_false(self, conn):
        conn.execute.side_effect = [
            _scalar(100),
            _scalar(1000),
        ]
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        assert mgr.should_use_ctas(0.5) is False

    def test_zero_main_count_returns_false(self, conn):
        conn.execute.side_effect = [
            _scalar(50),
            _scalar(0),
        ]
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        assert mgr.should_use_ctas(0.5) is False

    def test_null_main_count_returns_false(self, conn):
        conn.execute.side_effect = [
            _scalar(50),
            _scalar(None),
        ]
        mgr = PostgisTableManager(conn, '"graph"."edges"')
        assert mgr.should_use_ctas(0.5) is False


class TestPostgisTableManagerParseQualified:

    def test_parse_schema_table(self, conn):
        mgr = PostgisTableManager(conn, '"graph"."fine_graph_01_edges"')
        schema, table = mgr._parse_qualified_table()
        assert schema == 'graph'
        assert table == 'fine_graph_01_edges'

    def test_parse_unqualified_defaults_to_public(self, conn):
        mgr = PostgisTableManager(conn, '"edges"')
        schema, table = mgr._parse_qualified_table()
        assert schema == 'public'
        assert table == 'edges'


class TestSanitizeForName:

    def test_strips_quotes_and_dots(self):
        assert _sanitize_for_name('"graph"."edges"') == 'graph_edges'

    def test_removes_special_chars(self):
        assert _sanitize_for_name('my-schema.my$table') == 'my_schema_my_table'

    def test_deterministic(self):
        a = _sanitize_for_name('"graph"."edges"')
        b = _sanitize_for_name('"graph"."edges"')
        assert a == b
