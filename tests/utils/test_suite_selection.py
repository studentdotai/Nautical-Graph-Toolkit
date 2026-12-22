"""
Checks which tests pytest selects, so that integration tests never run by accident.

Most checks start a separate pytest that only collects or plans tests. One runs two read-only
integration files without their data, to show that they skip. The database settings are emptied as well, and an existing variable is not overridden by .env.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NO_DATABASE = {name: "" for name in ("DB_NAME", "DB_USER", "DB_PASSWORD", "DB_HOST", "DB_PORT")}


def run_pytest(*args: str, **settings: str) -> subprocess.CompletedProcess:
    """Run pytest in a separate process, without database settings or inherited options."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:randomly", *args],
        cwd=PROJECT_ROOT, env={**env, **NO_DATABASE, **settings}, capture_output=True, text=True, timeout=120,
    )


def selected(result: subprocess.CompletedProcess) -> list[str]:
    """Return the test ids listed by ``--collect-only -q``."""
    return [line for line in result.stdout.splitlines() if "::" in line]


def test_plain_pytest_selects_only_unit_tests():
    tests = selected(run_pytest("--collect-only", "-q"))

    assert tests
    assert {"/".join(t.split("/")[:2]) for t in tests} == {"tests/core", "tests/utils"}


def test_naming_the_integration_folder_is_not_enough():
    result = run_pytest("--collect-only", "-q", "tests/core_integ")

    assert selected(result) == []
    assert result.returncode == pytest.ExitCode.NO_TESTS_COLLECTED


@pytest.mark.parametrize("options", [("-m", "not slow"), ("-o", "addopts=")])
def test_replacing_the_default_options_does_not_add_integration_tests(options):
    """``-m`` on the command line replaces the ``-m "not integration"`` from pytest.ini."""
    tests = selected(run_pytest("--collect-only", "-q", *options))

    assert tests
    assert not [t for t in tests if t.startswith("tests/core_integ/")]


def test_integration_tests_are_found_when_requested():
    tests = selected(run_pytest("--collect-only", "-q", "-m", "integration"))

    assert tests
    assert all(t.split("/")[1].endswith("_integ") for t in tests)


def test_every_integration_file_is_collected():
    """No file is left out because of its name or a list of exceptions."""
    folder = PROJECT_ROOT / "tests" / "core_integ"
    helpers = {"__init__.py", "conftest.py", "data_checks.py"}
    found = selected(run_pytest("--collect-only", "-q", "-m", "integration", "tests/core_integ"))

    assert {t.split("::")[0].split("/")[-1] for t in found} == {f.name for f in folder.glob("*.py")} - helpers


def test_pytest_stops_when_a_plugin_is_missing():
    result = run_pytest("-p", "no:pytest_cov", "--collect-only", "-q")

    assert result.returncode == pytest.ExitCode.USAGE_ERROR
    assert "unrecognized arguments" in result.stderr


def test_missing_graph_file_is_skipped_and_not_created(tmp_path):
    """sqlite3.connect() creates missing files; the next module then failed on an empty graph."""
    graph = tmp_path / "missing.gpkg"
    result = run_pytest(
        "-m", "integration",
        "tests/core_integ/test_buffer_methods.py",
        "tests/core_integ/test_buffer_geometry_utils.py",
        GPKG_SOURCE_PATH=str(graph),
    )

    assert not graph.exists()
    assert result.returncode == pytest.ExitCode.OK, result.stdout[-2000:]
    assert "passed" not in result.stdout.splitlines()[-1]
    assert f"Graph GeoPackage not found: {graph}" in result.stdout


@pytest.mark.parametrize(
    "settings, reason",
    [
        pytest.param({"DB_NAME": ""}, "PostGIS not configured", id="not-configured"),
        pytest.param(
            {"DB_NAME": "x", "DB_HOST": "127.0.0.1", "DB_PORT": "1"}, "PostGIS not reachable",
            id="not-reachable",
        ),
    ],
)
def test_missing_database_is_skipped_with_a_reason(monkeypatch, settings, reason):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(pytest.skip.Exception, match=reason):
        conftest.load_postgis_params()
