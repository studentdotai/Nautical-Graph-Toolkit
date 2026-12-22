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
"""How maritime_weights_workflow.py treats other database sessions when it starts (no database used)."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "maritime_weights_workflow.py"
BLOCKER = {
    "pid": 4711, "usename": "anna", "application_name": "QGIS", "state": "idle in transaction",
    "table_name": "target_edges", "mode": "AccessShareLock",
}


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("maritime_weights_workflow", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def workflow(script, monkeypatch):
    """A workflow without its constructor. ``events`` records the order of the calls that matter."""
    wf = object.__new__(script.MaritimeWeightsWorkflow)
    wf.events, wf.messages = [], []
    wf.logger = wf.logger_debug = lambda msg, **kw: wf.messages.append(("info", msg))
    wf.logger_warning = lambda msg, **kw: wf.messages.append(("warning", msg))
    wf.logger_error = lambda msg, **kw: wf.messages.append(("error", msg))
    wf.backend, wf.dry_run, wf.close_blocking_sessions = "postgis", False, False
    wf.source_graph, wf.target_graph = "source", "target"
    wf.config = MagicMock()
    wf.config.get.side_effect = lambda key, default=None: (
        "my_graphs" if key == "database.graph_schema" else default)

    connector = MagicMock()
    connector.terminate_all_backends.side_effect = AssertionError("closes every session")
    connector.check_database_health.side_effect = (
        lambda *a, **kw: wf.events.append("health") or {"summary": "OK"})
    wf.factory = SimpleNamespace(manager=SimpleNamespace(connector=connector, engine=MagicMock()))
    wf.connector = connector

    monkeypatch.setattr(wf, "_validate_configuration", lambda: True)
    # The first step after the checks. Returning False ends the run there.
    monkeypatch.setattr(wf, "_discover_encs", lambda: bool(wf.events.append("work")))
    return wf


def blocked_by(wf, monkeypatch, *answers):
    """Give one answer per check; the last one repeats."""
    answers = list(answers)
    monkeypatch.setattr(wf, "_find_blocking_sessions", lambda: (
        wf.events.append("check") or (answers.pop(0) if len(answers) > 1 else answers[0])))
    monkeypatch.setattr(wf, "_close_session", lambda pid: wf.events.append(f"close {pid}"))


def text_of(wf, level):
    return "\n".join(msg for lvl, msg in wf.messages if lvl == level)


def test_continues_when_nothing_blocks(workflow, monkeypatch):
    blocked_by(workflow, monkeypatch, [])
    workflow.run()
    assert workflow.events == ["check", "health", "work"]


def test_start_closes_nothing(script, workflow, monkeypatch, tmp_path):
    """The old code closed every session here, before --dry-run was looked at."""
    monkeypatch.setattr(script, "ENCDataFactory", lambda **kw: workflow.factory)
    workflow._initialize_postgis(tmp_path)
    workflow.connector.terminate_all_backends.assert_not_called()


def test_check_covers_the_names_as_typed_and_in_lowercase(workflow):
    """Some steps of the library convert names to lowercase, others use them as typed."""
    workflow.source_graph, workflow.target_graph = "Source", "Target"
    workflow.config.get.side_effect = lambda key, default=None: "My_Graphs"
    conn = workflow.factory.manager.engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value = []

    assert workflow._find_blocking_sessions() == []

    names = conn.execute.call_args.args[1]
    assert set(names["schemas"]) == {"My_Graphs", "my_graphs"}
    assert set(names["written"]) == {"Target_nodes", "Target_edges", "target_nodes", "target_edges"}
    assert set(names["read"]) == {"Source_nodes", "Source_edges", "source_nodes", "source_edges"}


def test_check_never_reads_the_query_text(script):
    assert "query" not in script._BLOCKING_SESSIONS_SQL.text.lower()


def test_health_check_uses_the_lowercase_names(workflow, monkeypatch):
    blocked_by(workflow, monkeypatch, [])
    workflow.target_graph = "Target"
    workflow.config.get.side_effect = lambda key, default=None: "My_Graphs"
    workflow._check_database()
    assert workflow.connector.check_database_health.call_args.args == ("my_graphs", r"target\_edges")


def test_health_check_uses_the_configured_schema_and_the_target_graph(workflow, monkeypatch):
    blocked_by(workflow, monkeypatch, [])
    workflow.run()
    assert workflow.connector.check_database_health.call_args.args == ("my_graphs", r"target\_edges")


def test_stops_and_names_the_session_and_the_option(workflow, monkeypatch):
    blocked_by(workflow, monkeypatch, [BLOCKER])
    assert workflow.run() is False
    assert workflow.events == ["check"]
    message = text_of(workflow, "error")
    for part in ("4711", "anna", "QGIS", "idle in transaction", "target_edges", "--close-blocking-sessions"):
        assert part in message


def test_option_closes_the_blocking_session_once_and_continues(workflow, monkeypatch):
    workflow.close_blocking_sessions = True
    second_lock = {**BLOCKER, "table_name": "target_nodes"}
    blocked_by(workflow, monkeypatch, [BLOCKER, second_lock], [])
    workflow.run()
    assert workflow.events == ["check", "close 4711", "check", "health", "work"]


def test_option_stops_when_the_session_stays(script, workflow, monkeypatch):
    workflow.close_blocking_sessions = True
    monkeypatch.setattr(script, "CLOSE_TIMEOUT_S", 0)
    blocked_by(workflow, monkeypatch, [BLOCKER])
    assert workflow.run() is False
    assert "health" not in workflow.events and "work" not in workflow.events
    assert "4711" in text_of(workflow, "error")


def test_option_stops_when_the_database_refuses(workflow, monkeypatch):
    workflow.close_blocking_sessions = True
    blocked_by(workflow, monkeypatch, [BLOCKER])

    def refuse(pid):
        raise RuntimeError("must be a member of the role")

    monkeypatch.setattr(workflow, "_close_session", refuse)
    assert workflow.run() is False
    assert workflow.events == ["check"]
    assert "4711" in text_of(workflow, "error")
    assert "must be a member of the role" in text_of(workflow, "error")


@pytest.mark.parametrize("option", [False, True])
def test_dry_run_only_reports(workflow, monkeypatch, option):
    workflow.dry_run, workflow.close_blocking_sessions = True, option
    blocked_by(workflow, monkeypatch, [BLOCKER])
    assert workflow.run() is True
    assert workflow.events == ["check"]
    assert "4711" in text_of(workflow, "warning")


def test_stops_when_the_check_itself_fails(workflow, monkeypatch):
    def broken():
        raise RuntimeError("connection lost")

    monkeypatch.setattr(workflow, "_find_blocking_sessions", broken)
    assert workflow.run() is False
    assert workflow.events == []


def test_geopackage_run_says_that_the_option_has_no_effect(workflow, monkeypatch):
    workflow.backend, workflow.close_blocking_sessions = "geopackage", True
    workflow.factory = None
    workflow.run()
    assert workflow.events == ["work"]
    assert "--close-blocking-sessions" in text_of(workflow, "warning")


@pytest.mark.parametrize("arguments, expected", [([], False), (["--close-blocking-sessions"], True)])
def test_command_line_option_reaches_the_workflow(script, monkeypatch, arguments, expected):
    created = MagicMock()
    created.return_value.run.return_value = True
    monkeypatch.setattr(script, "MaritimeWeightsWorkflow", created)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--backend", "postgis", *arguments])
    with pytest.raises(SystemExit) as stopped:
        script.main()
    assert stopped.value.code == 0
    assert created.call_args.kwargs["close_blocking_sessions"] is expected
