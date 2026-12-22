"""Regression tests for code paths that used to stop with NameError."""
import sqlite3
from unittest.mock import MagicMock

import pytest

from nautical_graph_toolkit.core import weights as weights_module
from nautical_graph_toolkit.core.graph import EdgeCleaner
from nautical_graph_toolkit.core.weights import Weights


def test_edge_cleaner_can_be_created_and_timed():
    factory = MagicMock()

    cleaner = EdgeCleaner(factory)

    assert cleaner.factory is factory
    cleaner.performance.start_timer("land_crossing_analysis_time")
    assert cleaner.performance.end_timer("land_crossing_analysis_time") >= 0.0


def test_directional_weights_report_missing_geometry_column(tmp_path):
    """A graph without geometry gets the intended message, not a NameError."""
    graph_path = tmp_path / "no_geometry.gpkg"
    with sqlite3.connect(graph_path) as conn:
        conn.execute("CREATE TABLE edges (id INTEGER PRIMARY KEY, weight REAL)")
    conn.close()

    # The library may use pysqlite3 instead of sqlite3, so compare with the one it uses.
    with pytest.raises(weights_module.sqlite3.OperationalError, match="No geometry column"):
        Weights(MagicMock()).calculate_directional_weights_sql(str(graph_path))
