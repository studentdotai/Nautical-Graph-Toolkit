"""Importable access to ``config/test_config.yml``.

``pytest.mark.parametrize`` is evaluated at import time and cannot use fixtures, so test
modules that parametrize over configured values (layers, ring distances) import from here.
Fixtures in ``tests/conftest.py`` and ``tests/core_integ/conftest.py`` use the same loader.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "test_config.yml"


@lru_cache(maxsize=1)
def load_test_config() -> dict:
    """Parsed ``config/test_config.yml``; ``{}`` when the file is missing."""
    if not CONFIG_PATH.exists():
        return {}
    import yaml

    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f) or {}


def resolve_path(raw: str) -> Path:
    """Absolute paths pass through; relative paths resolve from the project root."""
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


def integration_value(key: str, default=None):
    """``integration.<key>`` from test_config.yml."""
    return load_test_config().get("integration", {}).get(key, default)


def path_value(key: str) -> Path | None:
    """``paths.<key>`` resolved against the project root, or ``None`` if unset."""
    raw = load_test_config().get("paths", {}).get(key)
    return resolve_path(raw) if raw else None


# ─── Resolved names shared by modules that cannot use fixtures at import time ──
# Same priority as the core_integ fixtures: environment variable → test_config.yml.

import os  # noqa: E402


def graph_gpkg_path() -> Path | None:
    raw = os.getenv("GPKG_SOURCE_PATH")
    return resolve_path(raw) if raw else path_value("gpkg_graph_source")


def enc_gpkg_path() -> Path | None:
    raw = os.getenv("ENC_GPKG_PATH")
    return resolve_path(raw) if raw else path_value("enc_gpkg")


def pg_enc_schema() -> str:
    return os.getenv("POSTGIS_ENC_SCHEMA") or load_test_config().get("postgis", {}).get("enc_schema", "enc_west")


def pg_graph_schema_name() -> str:
    return os.getenv("POSTGIS_GRAPH_SCHEMA") or load_test_config().get("postgis", {}).get("graph_schema", "graph")


def pg_graph_name() -> str:
    """Undirected graph prefix in PostGIS (postgis.graph_name)."""
    return os.getenv("POSTGIS_UNDIRECTED_GRAPH_NAME") or load_test_config().get("postgis", {}).get("graph_name", "")


def pg_edges_table() -> str:
    """Quoted, schema-qualified undirected edges table: ``"graph"."<graph_name>_edges"``."""
    return f'"{pg_graph_schema_name()}"."{pg_graph_name()}_edges"'
