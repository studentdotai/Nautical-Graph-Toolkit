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
"""maritime_weights_workflow.py and other database sessions, with real PostGIS sessions and locks.

Everything is written to schemas from ``pg_test_schema``. ``terminate_all_backends`` is always
replaced, because it would close the sessions of other people who use the same database.
"""
import importlib.util
import threading
import time
from pathlib import Path

import pytest
import yaml
from pandas.errors import DatabaseError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.pool import NullPool

from nautical_graph_toolkit.utils.db_utils import PostGISConnector

ROOT = Path(__file__).resolve().parents[2]
SECRET = "do-not-show-this"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "maritime_weights_workflow", ROOT / "scripts" / "maritime_weights_workflow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def new_engine(postgis_db_params):
    """Factory for separate sessions. They are closed at the end of the test."""
    p, engines = postgis_db_params, []
    url = URL.create("postgresql+psycopg2", username=p["user"], password=p["password"],
                     host=p["host"], port=int(p["port"]), database=p["dbname"])

    def _make(name="ngt-test-session", options=""):
        engine = create_engine(url, poolclass=NullPool,
                               connect_args={"application_name": name, "options": options})
        engines.append(engine)
        return engine

    yield _make
    for engine in engines:
        engine.dispose()


@pytest.fixture
def schema(pg_test_schema, postgis_engine):
    name = pg_test_schema("weights_sessions")
    with postgis_engine.begin() as conn:
        for table in ("source_nodes", "source_edges", "target_nodes", "target_edges"):
            conn.execute(text(f'CREATE TABLE "{name}".{table} (id integer)'))
    return name


@pytest.fixture
def session(new_engine, schema):
    """Factory for an open connection in a transaction, as a forgotten session would leave it.

    Needs ``schema`` so that the sessions are closed before the schema is dropped.
    """
    opened = []

    def _open(sql, name="ngt-test-blocker"):
        conn = new_engine(name).connect()
        opened.append(conn)
        pid = conn.execute(text("SELECT pg_backend_pid()")).scalar()
        conn.execute(text(sql))
        return conn, pid

    yield _open
    for conn in opened:
        try:
            conn.close()
        except DBAPIError:
            pass  # closed by the test


@pytest.fixture
def make_workflow(script, schema, tmp_path, monkeypatch):
    """Factory for a real workflow that ends after the checks at the start."""
    def never(self, *args, **kwargs):
        pytest.fail("the workflow tried to close every session in the database")

    monkeypatch.setattr(PostGISConnector, "terminate_all_backends", never)
    # A workflow that waits for a lock fails after 2 seconds instead of hanging the test.
    monkeypatch.setenv("PGOPTIONS", "-c lock_timeout=2000")
    config = yaml.safe_load((ROOT / "config" / "workflow_config.yml").read_text())
    config["database"].update(graph_schema=schema, route_schema=schema, grid_schema=schema)
    path = tmp_path / "workflow_config.yml"
    path.write_text(yaml.safe_dump(config))

    def _make(source="source", target="target", **options):
        wf = script.MaritimeWeightsWorkflow(
            config_path=path, backend="postgis", source_graph=source, target_graph=target,
            output_dir=tmp_path / "out", log_dir=tmp_path / "logs", skip_pathfinding=True, **options)
        wf.reached_work = False

        def stop_here():
            wf.reached_work = True
            return False

        monkeypatch.setattr(wf, "_discover_encs", stop_here)
        return wf

    return _make


def log_text(tmp_path):
    return "\n".join(p.read_text() for p in (tmp_path / "logs").glob("*.log"))


def alive(conn):
    return conn.execute(text("SELECT 1")).scalar() == 1


def test_unrelated_query_finishes(make_workflow, new_engine):
    result = {}
    started = threading.Event()

    def query():
        with new_engine("ngt-test-query").connect() as conn:
            conn.execute(text("SELECT 1"))
            started.set()
            result["value"] = conn.execute(text("SELECT 42 FROM pg_sleep(3)")).scalar()

    thread = threading.Thread(target=query)
    thread.start()
    assert started.wait(10)
    wf = make_workflow(close_blocking_sessions=True)
    wf.run()
    thread.join(30)
    assert wf.reached_work
    assert result == {"value": 42}


@pytest.mark.parametrize("sql", [
    'SELECT * FROM "{s}".target_edges /* ' + SECRET + " */",
    'LOCK TABLE "{s}".target_nodes IN ACCESS EXCLUSIVE MODE',
    'LOCK TABLE "{s}".source_edges IN ACCESS EXCLUSIVE MODE',
])
def test_stops_and_names_the_blocking_session(make_workflow, session, schema, tmp_path, sql):
    conn, pid = session(sql.format(s=schema))
    wf = make_workflow()
    assert wf.run() is False
    assert not wf.reached_work
    assert alive(conn)
    log = log_text(tmp_path)
    assert str(pid) in log and "ngt-test-blocker" in log and "--close-blocking-sessions" in log
    assert SECRET not in log


def test_finds_the_lock_when_the_graph_name_has_uppercase_letters(
        make_workflow, session, schema, tmp_path):
    """The library writes such a graph to lowercase tables."""
    _, pid = session(f'LOCK TABLE "{schema}".target_edges IN ACCESS EXCLUSIVE MODE')
    wf = make_workflow(target="Target")
    assert wf.run() is False
    assert not wf.reached_work
    assert str(pid) in log_text(tmp_path)


def test_names_a_session_that_only_waits_for_a_lock(
        make_workflow, session, schema, new_engine, postgis_engine, tmp_path):
    holder, _ = session(f'SELECT * FROM "{schema}".target_edges')
    waiter = {}

    def wait():
        with new_engine("ngt-test-waiter").connect() as conn:
            waiter["pid"] = conn.execute(text("SELECT pg_backend_pid()")).scalar()
            conn.execute(text(f'LOCK TABLE "{schema}".target_edges IN ACCESS EXCLUSIVE MODE'))

    thread = threading.Thread(target=wait)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        with postgis_engine.connect() as conn:
            while not conn.execute(text("SELECT count(*) FROM pg_locks WHERE NOT granted AND pid = :pid"),
                                   {"pid": waiter.get("pid", 0)}).scalar():
                assert time.monotonic() < deadline, "the second session never waited"
                time.sleep(0.1)
        wf = make_workflow()
        assert wf.run() is False
        assert f"session {waiter['pid']}:" in log_text(tmp_path)
    finally:
        holder.close()
        thread.join(30)


def test_option_closes_only_the_blocking_session(make_workflow, session, schema):
    blocker, _ = session(f'SELECT * FROM "{schema}".target_edges')
    reader, _ = session(f'SELECT * FROM "{schema}".source_edges', name="ngt-test-reader")
    wf = make_workflow(close_blocking_sessions=True)
    wf.run()
    assert wf.reached_work
    assert alive(reader)
    with pytest.raises(OperationalError):
        alive(blocker)


def test_dry_run_closes_nothing(make_workflow, session, schema, tmp_path):
    conn, pid = session(f'LOCK TABLE "{schema}".target_edges IN ACCESS EXCLUSIVE MODE')
    wf = make_workflow(dry_run=True, close_blocking_sessions=True)
    assert wf.run() is True
    assert alive(conn)
    assert str(pid) in log_text(tmp_path)


def test_reading_the_same_source_graph_does_not_block(make_workflow, session, schema):
    """Another run reads our source graph and writes its own target graph."""
    conn, _ = session(f'CREATE TABLE "{schema}".other_edges AS SELECT * FROM "{schema}".source_edges')
    wf = make_workflow()
    wf.run()
    assert wf.reached_work
    assert alive(conn)


def test_another_run_that_locks_its_own_target_does_not_block(make_workflow, session, schema, postgis_engine):
    """The health check must not measure, and so wait for, the tables of other graphs."""
    with postgis_engine.begin() as conn:
        conn.execute(text(f'CREATE TABLE "{schema}".other_edges (id integer)'))
    session(f'LOCK TABLE "{schema}".other_edges IN ACCESS EXCLUSIVE MODE')
    wf = make_workflow()
    wf.run()
    assert wf.reached_work


def test_source_that_is_also_the_target_counts_as_written(make_workflow, session, schema):
    session(f'SELECT * FROM "{schema}".source_edges')
    wf = make_workflow(target="source")
    assert wf.run() is False
    assert not wf.reached_work


def test_same_table_names_in_another_schema_do_not_block(
        make_workflow, session, pg_test_schema, postgis_engine):
    other = pg_test_schema("weights_sessions_other")
    with postgis_engine.begin() as conn:
        conn.execute(text(f'CREATE TABLE "{other}".target_edges (id integer)'))
    session(f'LOCK TABLE "{other}".target_edges IN ACCESS EXCLUSIVE MODE')
    wf = make_workflow()
    wf.run()
    assert wf.reached_work


def test_first_run_without_target_tables(make_workflow):
    wf = make_workflow(target="not_there_yet")
    wf.run()
    assert wf.reached_work


def test_health_check_would_wait_for_an_exclusive_lock(session, schema, new_engine, postgis_db_params):
    """Why the sessions are checked first: the health check needs a lock on every table."""
    session(f'LOCK TABLE "{schema}".target_edges IN ACCESS EXCLUSIVE MODE')
    connector = PostGISConnector(postgis_db_params, schema)
    connector.engine = new_engine(options="-c lock_timeout=500")
    with pytest.raises(DatabaseError, match="lock timeout"):
        connector.check_database_health(schema, "%edges")
