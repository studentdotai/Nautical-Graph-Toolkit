"""
Shared fixtures for tests/core/ (unit tests — mocked factories, temp files only).

Fixtures for the weight tests are in tests/core/weights/conftest.py.
"""

import sqlite3

import pytest


@pytest.fixture(scope="session")
def spatialite_available() -> None:
    """Skip unless SQLite can load the SpatiaLite extension (needed by GPKG ``mode='sql'``).

    Probing up front keeps the tests themselves free of broad ``except RuntimeError``
    handlers, so a genuine failure in the code under test is reported, not skipped.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.enable_load_extension(True)
        for name in ("mod_spatialite", "libspatialite"):
            try:
                conn.load_extension(name)
                return
            except sqlite3.OperationalError:
                continue
        pytest.skip("SpatiaLite extension (mod_spatialite) not loadable")
    except AttributeError:
        pytest.skip("This Python's sqlite3 was built without extension loading")
    finally:
        conn.close()

