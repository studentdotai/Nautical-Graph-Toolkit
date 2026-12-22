"""
Shared fixtures for tests/utils/ (unit tests — no real DB or network).

Mocked PostGIS:
    pg_connector       patched ``db_utils.PostGISConnector`` class
    pg_conn            the connection yielded by ``connector.engine.connect()``
    mock_engine        bare engine mock for functions that take an engine
    engine_conn        the connection yielded by ``mock_engine.connect()``

Shared parameters:
    db_params          fake connection params (never used to connect)
"""

import pytest

FAKE_DB_PARAMS = {
    "user": "test_user",
    "password": "test_pw",
    "host": "localhost",
    "port": "5432",
    "dbname": "test_db",
}


@pytest.fixture
def db_params() -> dict:
    """Fake PostGIS connection params (a fresh copy per test)."""
    return dict(FAKE_DB_PARAMS)


@pytest.fixture
def pg_connector(mocker):
    """Patch the class at its definition site, ``db_utils.PostGISConnector``.

    Modules that import the class at the top keep the original; patch the name there instead.
    """
    return mocker.patch("nautical_graph_toolkit.utils.db_utils.PostGISConnector")


@pytest.fixture
def pg_conn(pg_connector):
    """Connection mock behind ``PostGISConnector(...).engine.connect()``."""
    return pg_connector.return_value.engine.connect.return_value.__enter__.return_value


@pytest.fixture
def mock_engine(mocker):
    """Bare SQLAlchemy engine mock for functions that take an engine directly."""
    return mocker.MagicMock(name="engine")


@pytest.fixture
def engine_conn(mock_engine):
    """Connection mock behind ``mock_engine.connect()``."""
    return mock_engine.connect.return_value.__enter__.return_value
