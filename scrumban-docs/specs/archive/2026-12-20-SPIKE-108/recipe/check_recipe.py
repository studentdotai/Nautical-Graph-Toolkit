#!/usr/bin/env python3
"""Checks for the test graph recipe (see recipe.md).

    check_recipe.py prerequisites   everything the recipe needs is there (read-only)
    check_recipe.py sessions        nobody else is using the database right now (read-only)
    check_recipe.py prepare         record the protected data, then create empty recipe schemas
    check_recipe.py results         both graphs match and the protected data is unchanged (read-only)

'prepare' stops if the protected data no longer matches the last record, because an earlier run may
have changed it. If you made the change yourself, pass --accept-changes to record the new state.

Exit code 0 when all is well; otherwise every problem is listed and the exit code is 1.
Run it from anywhere; --root names the project folder if the script was moved outside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

HERE = Path(__file__).resolve().parent
TAG = "ngt-test-graph-recipe"  # schema comment that marks a schema as created by this recipe
SCHEMA_KEYS = ("graph_schema", "grid_schema", "route_schema")
CHARTS = "data/test_files/ENC_SET_TEST"
ENC_GPKG = "data/enc_west.gpkg"
WORK_DIR = "output/test_graphs"
FREE_GB = 3
SCRIPTS = (
    "scripts/maritime_graph_postgis_workflow.py",
    "scripts/maritime_weights_workflow.py",
    "scripts/compare_graphs.py",
    "scripts/compare_weights.py",
)


def project_root() -> Path:
    for folder in HERE.parents:
        if (folder / "config" / "test_config.yml").exists():
            return folder
    raise SystemExit("Project folder not found; pass --root")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def chart_names(root: Path) -> set[str]:
    return {p.stem for p in (root / CHARTS).rglob("*.000")}


def schema_problems(config: dict) -> list[str]:
    """The recipe may write only to distinct schemas ending in ``_test``."""
    names = [config["database"].get(key) or "" for key in SCHEMA_KEYS]
    problems = [
        f"{key} is {name!r}; the recipe writes only to schemas ending in '_test'"
        for key, name in zip(SCHEMA_KEYS, names)
        if not name.endswith("_test") or not name.isidentifier()
    ]
    if len(set(names)) != len(names):
        problems.append("the three recipe schemas must have different names")
    return problems


def connect():
    """Engine from the DB_* settings. Raises if the database cannot be reached."""
    missing = [k for k in ("DB_NAME", "DB_USER", "DB_PASSWORD") if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set in .env")
    engine = create_engine(
        URL.create(
            "postgresql+psycopg2", os.environ["DB_USER"], os.environ["DB_PASSWORD"],
            os.getenv("DB_HOST", "localhost"), int(os.getenv("DB_PORT", "5432")), os.environ["DB_NAME"],
        ),
        connect_args={"connect_timeout": 5},
    )
    with engine.connect() as conn:
        conn.execute(text("SELECT PostGIS_Version()"))
    return engine


def schemas(conn) -> dict[str, str | None]:
    """All non-system schemas with their comments."""
    rows = conn.execute(text(
        "SELECT nspname, obj_description(oid, 'pg_namespace') FROM pg_namespace "
        "WHERE nspname !~ '^pg_' AND nspname <> 'information_schema'"
    ))
    return {name: comment for name, comment in rows}


def prerequisites(root: Path, config: dict) -> list[str]:
    problems = schema_problems(config)
    charts = chart_names(root)
    if not charts:
        problems.append(
            f"charts missing: {CHARTS}. Unpack data/ENC_SF_LA_SET.7z (in the repository) there"
        )
    problems += [f"script missing: {s}. Restore it from git" for s in SCRIPTS if not (root / s).exists()]
    if (root / ENC_GPKG).exists():
        in_file = {r[0].removesuffix(".000") for r in gpkg_rows(root / ENC_GPKG, "SELECT dsid_dsnm FROM dsid")}
        if charts and in_file != charts:
            problems.append(
                f"{ENC_GPKG} and {CHARTS} hold different charts: {', '.join(sorted(in_file ^ charts))}. "
                "Create the file again with scripts/import_s57.py"
            )
    else:
        problems.append(
            f"chart GeoPackage missing: {ENC_GPKG}. Create it from {CHARTS} with scripts/import_s57.py"
        )
    free = shutil.disk_usage(root).free / 1e9
    if free < FREE_GB:
        problems.append(f"only {free:.1f} GB free on disk; {FREE_GB} GB needed")

    try:
        engine = connect()
    except Exception as exc:
        first_line = str(exc).splitlines()[0]
        return problems + [
            f"PostGIS not available: {first_line}. Set DB_* in .env; see documentation/getting-started/install.md"
        ]
    enc = config["database"]["enc_schema"]
    with engine.connect() as conn:
        existing = schemas(conn)
        if enc not in existing:
            problems.append(f"chart schema missing: {enc}. Create it from {CHARTS} with scripts/import_s57.py")
        elif charts:
            loaded = {r[0].removesuffix(".000") for r in conn.execute(text(f'SELECT dsid_dsnm FROM "{enc}".dsid'))}
            if loaded != charts:
                problems.append(
                    f"schema {enc} and {CHARTS} hold different charts: {', '.join(sorted(loaded ^ charts))}. "
                    "Unpack data/ENC_SF_LA_SET.7z again and import it with scripts/import_s57.py"
                )
    for key in SCHEMA_KEYS:
        name = config["database"].get(key)
        if name in existing and existing[name] != TAG:
            problems.append(f"schema {name} exists but was not created by this recipe; remove or rename it")
    return problems


def sessions(root: Path, config: dict) -> list[str]:
    """Other active sessions. maritime_weights_workflow.py closes them when it starts."""
    with connect().connect() as conn:
        rows = conn.execute(text(
            "SELECT pid, usename, application_name FROM pg_stat_activity WHERE datname = current_database() "
            "AND pid <> pg_backend_pid() AND state <> 'idle'")).all()
    return [
        f"active session {pid} ({user}, {app or 'no name'}); the weights workflow would close it. "
        "Finish that work first" for pid, user, app in rows
    ]


def protected_state(root: Path, config: dict, conn) -> dict:
    """Content checksums of the chart schema and file, plus the list of schemas."""
    enc = config["database"]["enc_schema"]
    tables = conn.execute(text(
        "SELECT tablename FROM pg_tables WHERE schemaname = :s ORDER BY 1"), {"s": enc}).scalars().all()
    content = {}
    for table in tables:
        count, digest = conn.execute(text(
            f"SELECT count(*), md5(string_agg(h, '' ORDER BY h)) "
            f'FROM (SELECT md5(t::text) AS h FROM "{enc}"."{table}" t) x'
        )).one()
        content[table] = [count, digest]
    indexes = conn.execute(text(
        "SELECT indexname FROM pg_indexes WHERE schemaname = :s ORDER BY 1"), {"s": enc}).scalars().all()
    with open(root / ENC_GPKG, "rb") as f:
        gpkg = hashlib.file_digest(f, "sha256").hexdigest()
    return {"tables": content, "indexes": indexes, "enc_gpkg": gpkg, "schemas": sorted(schemas(conn))}


def read_baseline(path: Path) -> dict:
    try:
        state = json.loads(path.read_text())
        if {"tables", "indexes", "enc_gpkg", "schemas"} <= state.keys():
            return state
    except (ValueError, AttributeError):
        pass
    raise RuntimeError(f"{path} is damaged. Check that your charts are unchanged, then run 'prepare --accept-changes'")


def protected_changes(config: dict, before: dict, after: dict) -> list[str]:
    """Differences in the charts and the list of schemas between two recorded states."""
    problems = []
    changed = [t for t in before["tables"].keys() | after["tables"].keys()
               if before["tables"].get(t) != after["tables"].get(t)]
    if changed or before["indexes"] != after["indexes"]:
        problems.append(f"{config['database']['enc_schema']} has changed: {sorted(changed) or 'indexes'}")
    if before["enc_gpkg"] != after["enc_gpkg"]:
        problems.append(f"{ENC_GPKG} has changed")
    own = {config["database"][key] for key in SCHEMA_KEYS}
    other = (set(before["schemas"]) ^ set(after["schemas"])) - own
    if other:
        problems.append(f"schemas appeared or disappeared: {', '.join(sorted(other))}")
    return problems


def prepare(root: Path, config: dict, accept_changes: bool = False) -> list[str]:
    problems = prerequisites(root, config) or sessions(root, config)
    if problems:
        return problems
    engine = connect()
    with engine.connect() as conn:
        state = protected_state(root, config, conn)
    baseline = root / WORK_DIR / "baseline.json"
    if baseline.exists() and not accept_changes:
        changes = protected_changes(config, read_baseline(baseline), state)
        if changes:
            return [f"{c} since the last run. If you made this change yourself, pass --accept-changes"
                    for c in changes]
    baseline.parent.mkdir(parents=True, exist_ok=True)
    new = baseline.with_suffix(".tmp")
    new.write_text(json.dumps(state, indent=1))
    new.replace(baseline)  # never leave a half-written record
    with engine.begin() as conn:
        existing = schemas(conn)
        for key in SCHEMA_KEYS:
            name = config["database"][key]
            if name in existing:
                if existing[name] != TAG:
                    raise RuntimeError(f"schema {name} was not created by this recipe")
                conn.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
            conn.execute(text(f'CREATE SCHEMA "{name}"'))
            conn.execute(text(f"COMMENT ON SCHEMA \"{name}\" IS '{TAG}'"))
    print(f"Recorded {len(state['tables'])} tables of {config['database']['enc_schema']}")
    return []


def gpkg_rows(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError(f"cannot read {path}: {exc}. Create the file again") from exc
    finally:
        conn.close()


def compare_graph(conn, schema: str, name: str, path: Path) -> list[str]:
    """Same nodes and edges, under the same numbers, in GeoPackage and PostGIS."""
    if not path.exists():
        return [f"missing: {path}"]
    found = conn.execute(text("SELECT to_regclass(:a) IS NOT NULL AND to_regclass(:b) IS NOT NULL"),
                         {"a": f'"{schema}"."{name}_nodes"', "b": f'"{schema}"."{name}_edges"'}).scalar()
    if not found:
        return [f"missing: {schema}.{name}_nodes or _edges"]
    problems = []
    for layer, columns, key in (("nodes", "node_str", "id"), ("edges", "source_str, target_str", "fid")):
        file_rows = gpkg_rows(path, f"SELECT {key}, {columns} FROM {layer} ORDER BY 1")
        db_rows = [tuple(r) for r in conn.execute(
            text(f'SELECT id, {columns} FROM "{schema}"."{name}_{layer}" ORDER BY 1'))]
        print(f"{name} {layer}: GeoPackage {len(file_rows):,}, PostGIS {len(db_rows):,}")
        if not file_rows:
            problems.append(f"{name}: no {layer}")
        elif len(file_rows) != len(db_rows):
            problems.append(f"{name}: {layer} counts differ")
        elif file_rows != db_rows:
            changed = sum(a != b for a, b in zip(file_rows, db_rows))
            problems.append(f"{name}: {changed:,} {layer} have other numbers or coordinates")
    return problems


def results(root: Path, config: dict) -> list[str]:
    problems = schema_problems(config)
    baseline = root / WORK_DIR / "baseline.json"
    if problems or not baseline.exists():
        return problems or ["no baseline; run 'prepare' before building the graphs"]
    before = read_baseline(baseline)
    test_cfg = load_yaml(root / "config" / "test_config.yml")
    compare = test_cfg["compare"]
    graph_schema = config["database"]["graph_schema"]
    pairs = [
        (test_cfg["postgis"]["graph_name"], test_cfg["paths"]["gpkg_graph_source"]),
        (compare["pg_table_weights"].removesuffix("_edges"), compare["gpkg_weights"]),
        (compare["pg_table_weights_open"].removesuffix("_edges"), compare["gpkg_weights_open"]),
    ]
    with connect().connect() as conn:
        for name, path in pairs:
            problems += compare_graph(conn, graph_schema, name, root / path)
        after = protected_state(root, config, conn)
    problems += protected_changes(config, before, after)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prerequisites", "sessions", "prepare", "results"))
    parser.add_argument("--config", type=Path, default=HERE / "workflow_config.yml")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--accept-changes", action="store_true", help="with prepare: record a change you made")
    args = parser.parse_args()
    if args.accept_changes and args.command != "prepare":
        parser.error("--accept-changes works only with 'prepare'")
    root = (args.root or project_root()).resolve()
    load_dotenv(root / ".env")
    config = load_yaml(args.config)
    try:
        if args.command == "prepare":
            problems = prepare(root, config, args.accept_changes)
        else:
            problems = globals()[args.command](root, config)
    except RuntimeError as exc:
        problems = [str(exc)]
    except SQLAlchemyError as exc:
        problems = [f"database: {str(exc).splitlines()[0]}"]
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print(f"{args.command}: {'FAILED' if problems else 'OK'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
