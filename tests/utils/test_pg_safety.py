"""
Unit tests for tests/_pg_safety.py — the guard that keeps integration tests away from
production PostGIS schemas. No database: SQL execution is a stub connection.
"""

from pathlib import Path

import pytest
import yaml

from tests import _pg_safety, conftest
from tests._pg_safety import TEST_SCHEMA_TAG

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Conn:
    """Records executed SQL; ``.first()`` of the pg_namespace lookup returns *tag_row*."""

    def __init__(self, tag_row):
        self.tag_row = tag_row
        self.sql: list[str] = []

    def execute(self, stmt, params=None):
        self.sql.append(str(stmt))
        row = self.tag_row
        return type("R", (), {"first": staticmethod(lambda: row)})()

    def ran(self, fragment: str) -> bool:
        return any(fragment in s for s in self.sql)


MISSING = None                      # pg_namespace lookup: no row → schema does not exist
TAGGED = (TEST_SCHEMA_TAG,)         # exists, created by pg_test_schema
UNTAGGED = (None,)                  # exists, no comment (e.g. created by hand or by a converter)


class TestValidateTestSchema:

    @pytest.mark.parametrize("name", ["ports_main_test", "routes_gw3_test", "factory_test", "deep_1730000000_test"])
    def test_accepts_suffixed_names(self, name):
        assert _pg_safety.validate_test_schema(name) == name

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("ports", id="no-suffix"),
            pytest.param("ports_test_backup", id="suffix-not-at-end"),
            pytest.param("Ports_test", id="uppercase"),
            pytest.param("ports-test", id="dash"),
            pytest.param('x"; DROP SCHEMA public; --_test', id="injection"),
            pytest.param("", id="empty"),
            pytest.param("ports_test\n", id="trailing-newline"),
        ],
    )
    def test_rejects_malformed_names(self, name):
        with pytest.raises(ValueError, match="must match"):
            _pg_safety.validate_test_schema(name)

    def test_rejects_names_postgresql_would_shorten(self):
        """PostgreSQL cuts names after 63 bytes, so cleanup would look for the wrong schema."""
        assert _pg_safety.validate_test_schema("a" * 58 + "_test")
        with pytest.raises(ValueError, match="63"):
            _pg_safety.validate_test_schema("a" * 59 + "_test")

    def test_protected_set_includes_configured_and_system_schemas(self):
        protected = _pg_safety.protected_schemas()
        assert {"public", "information_schema", "pg_catalog"} <= protected
        # config/workflow_config.yml database.*_schema
        with open(PROJECT_ROOT / "config" / "workflow_config.yml") as f:
            database = yaml.safe_load(f)["database"]
        configured = {v for k, v in database.items() if k.endswith("_schema")}
        assert {"enc_west", "graph", "routes", "grid"} <= configured
        assert configured <= protected

    def test_integration_read_only_sources_are_protected(self):
        """The chart schema and the test graphs are only read, although some of them end in ``_test``."""
        from tests._test_config import load_test_config

        pg = load_test_config().get("postgis", {})
        sources = {pg["enc_schema"], pg["graph_schema"], pg["grid_schema"], pg["route_schema"]}
        assert {"enc_west", "ngt_source_graph_test"} <= sources
        assert sources <= _pg_safety.protected_schemas()
        for name in sources:
            with pytest.raises(ValueError):
                _pg_safety.validate_test_schema(name)

    def test_rejects_configured_schema_even_with_suffix(self, mocker):
        mocker.patch.object(_pg_safety, "protected_schemas", return_value=frozenset({"prod_test"}))
        with pytest.raises(ValueError, match="production/system schema"):
            _pg_safety.validate_test_schema("prod_test")


class TestWorkingSchemaCheck:
    """Tables of the working schemas are compared before and after an integration run."""

    BEFORE = {"enc_west.depare": (3, "aa"), "graph.base_edges": (9, "bb")}

    def test_checks_every_configured_schema(self):
        configured = _pg_safety.configured_schemas()
        assert {"enc_west", "graph", "grid", "routes", "ngt_source_graph_test"} <= configured
        assert "public" not in configured

    def test_unchanged_content_is_accepted(self):
        assert _pg_safety.content_changes(self.BEFORE, dict(self.BEFORE)) == []

    @pytest.mark.parametrize(
        "after, expected",
        [
            pytest.param({**BEFORE, "enc_west.depare": (3, "cc")}, "enc_west.depare has other content", id="value"),
            pytest.param({**BEFORE, "enc_west.depare": (2, "cc")}, "3 -> 2 rows", id="row"),
            pytest.param({**BEFORE, "graph.new": (0, "")}, "graph.new is new", id="new-table"),
            pytest.param({"enc_west.depare": (3, "aa")}, "graph.base_edges is gone", id="removed-table"),
        ],
    )
    def test_changes_name_the_table(self, after, expected):
        changes = _pg_safety.content_changes(self.BEFORE, after)
        assert len(changes) == 1 and expected in changes[0]


class TestCreateTestSchema:

    def test_fresh_schema_is_created_and_tagged(self):
        conn = _Conn(MISSING)
        _pg_safety.create_test_schema(conn, "ports_main_test")
        assert conn.ran('CREATE SCHEMA "ports_main_test"')
        assert conn.ran(f"COMMENT ON SCHEMA \"ports_main_test\" IS '{TEST_SCHEMA_TAG}'")
        assert not conn.ran("DROP SCHEMA")

    def test_leftover_tagged_schema_is_recreated(self):
        conn = _Conn(TAGGED)
        _pg_safety.create_test_schema(conn, "ports_main_test")
        assert conn.ran('DROP SCHEMA "ports_main_test" CASCADE')
        assert conn.ran('CREATE SCHEMA "ports_main_test"')

    def test_existing_untagged_schema_is_left_alone(self):
        conn = _Conn(UNTAGGED)
        with pytest.raises(RuntimeError, match="already exists without"):
            _pg_safety.create_test_schema(conn, "ports_test")
        assert not conn.ran("DROP SCHEMA")
        assert not conn.ran("CREATE SCHEMA")


class TestDropTestSchema:

    def test_drops_tagged_schema(self):
        conn = _Conn(TAGGED)
        assert _pg_safety.drop_test_schema(conn, "routes_main_test") is True
        assert conn.ran('DROP SCHEMA "routes_main_test" CASCADE')

    def test_missing_schema_is_noop(self):
        conn = _Conn(MISSING)
        assert _pg_safety.drop_test_schema(conn, "routes_main_test") is False
        assert not conn.ran("DROP SCHEMA")

    def test_refuses_untagged_schema(self):
        conn = _Conn(UNTAGGED)
        with pytest.raises(RuntimeError, match="not tagged"):
            _pg_safety.drop_test_schema(conn, "routes_test")
        assert not conn.ran("DROP SCHEMA")

    @pytest.mark.parametrize("name", ["ports", "all_enc", "graph", "public"])
    def test_never_drops_production_names(self, name):
        conn = _Conn(TAGGED)
        with pytest.raises(ValueError, match="Refusing schema"):
            _pg_safety.drop_test_schema(conn, name)
        assert conn.sql == [], "validation must happen before any SQL"


class TestSchemaFixture:
    """The generator behind ``pg_test_schema``, with a stub engine."""

    def run(self, mocker, keep: bool) -> tuple[str, _Conn]:
        """Create one schema, end the test, and return its name and the cleanup connection."""
        created, cleanup = _Conn(MISSING), _Conn(TAGGED)
        engine = mocker.MagicMock()
        engine.begin.return_value.__enter__.side_effect = [created, cleanup]
        factory = conftest._schema_factory(engine, keep, "master")
        name = next(factory)("ports")
        assert created.ran(f'CREATE SCHEMA "{name}"')
        with pytest.raises(StopIteration):
            next(factory)
        return name, cleanup

    def test_schema_is_dropped_after_the_test(self, mocker):
        name, cleanup = self.run(mocker, keep=False)
        assert name == "ports_main_test"
        assert cleanup.ran('DROP SCHEMA "ports_main_test" CASCADE')

    def test_schema_is_kept_on_request(self, mocker):
        _, cleanup = self.run(mocker, keep=True)
        assert cleanup.sql == []

    def test_name_in_use_is_refused(self, mocker):
        """A second fixture asking for the same name must not drop the first one's schema."""
        first, second = _Conn(MISSING), _Conn(TAGGED)
        engine = mocker.MagicMock()
        engine.begin.return_value.__enter__.side_effect = [first, second, _Conn(TAGGED)]
        outer = conftest._schema_factory(engine, False, "master")
        inner = conftest._schema_factory(engine, False, "master")
        next(outer)("graph")

        with pytest.raises(RuntimeError, match="already in use"):
            next(inner)("graph")

        assert second.sql == []
        with pytest.raises(StopIteration):
            next(outer)
