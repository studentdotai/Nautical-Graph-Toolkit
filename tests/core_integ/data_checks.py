"""Shared data-availability checks for real-data integration tests.

Each helper calls ``pytest.skip`` (never errors) when a resource is missing or unusable.
"""
from pathlib import Path

import pytest



def require_gpkg(path: Path, label: str, tables: tuple = ()) -> None:
    """Skip unless ``path`` is a readable, non-empty GeoPackage (optionally with ``tables``)."""
    import sqlite3

    if not path.exists():
        pytest.skip(f"{label} not found: {path}")
    if path.stat().st_size == 0:
        pytest.skip(f"{label} is empty (0 bytes): {path}")
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            present = {r[0] for r in con.execute("SELECT table_name FROM gpkg_contents")}
        finally:
            con.close()
    except sqlite3.Error as e:
        pytest.skip(f"{label} is not a valid GeoPackage ({e}): {path}")
    missing = [t for t in tables if t not in present]
    if missing:
        pytest.skip(f"{label} lacks required tables {missing}: {path}")


def require_postgis_tables(params: dict, schema: str, tables: list) -> None:
    """Skip unless every ``schema.table`` exists in the PostGIS database."""
    import psycopg2

    try:
        con = psycopg2.connect(connect_timeout=5, **params)
    except Exception as e:
        pytest.skip(f"PostGIS connection failed: {e}")
    try:
        with con.cursor() as cur:
            missing = []
            for t in tables:
                cur.execute("SELECT to_regclass(%s)", (f'"{schema}"."{t}"',))
                if cur.fetchone()[0] is None:
                    missing.append(t)
    finally:
        con.close()
    if missing:
        pytest.skip(f"PostGIS tables missing in schema '{schema}': {missing}")


def open_spatialite(path: Path):
    """Open an existing SQLite file with SpatiaLite loaded. Skips if the extension is not installed."""
    import sqlite3

    con = sqlite3.connect(f"file:{path}?mode=rw", uri=True)  # never creates the file
    con.enable_load_extension(True)
    for name in ("mod_spatialite", "spatialite"):
        try:
            con.load_extension(name)
            return con
        except sqlite3.OperationalError:
            continue
    con.close()
    pytest.skip("mod_spatialite not available")
