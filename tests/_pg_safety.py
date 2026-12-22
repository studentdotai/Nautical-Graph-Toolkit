"""
Guards for PostGIS schemas created by the test suite.

Every schema a test creates must:
  * end with ``_test`` (``TEST_SCHEMA_SUFFIX``),
  * not collide with a production schema named in ``config/workflow_config.yml``
    (``database.*_schema``) or ``config/test_config.yml`` (``postgis.*_schema``),
  * carry the ``ngt-pytest`` schema comment (``TEST_SCHEMA_TAG``) when it was
    created through :func:`create_test_schema`.

:func:`drop_test_schema` re-checks all of the above before issuing
``DROP SCHEMA ... CASCADE``, so a mis-named or pre-existing production schema is
never dropped by a test.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

TEST_SCHEMA_SUFFIX = "_test"
TEST_SCHEMA_TAG = "ngt-pytest"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*_test")
_MAX_NAME_LENGTH = 63

# PostgreSQL / PostGIS system schemas — never valid test targets.
_SYSTEM_SCHEMAS = frozenset({
    "public", "information_schema", "pg_catalog", "pg_toast", "topology", "tiger", "tiger_data",
})


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def protected_schemas() -> frozenset[str]:
    """Schema names a test must never create or drop (system + configured production schemas)."""
    return _SYSTEM_SCHEMAS | configured_schemas()


@lru_cache(maxsize=1)
def configured_schemas() -> frozenset[str]:
    """Working schemas named in config/workflow_config.yml and config/test_config.yml."""
    names = set()
    workflow = _load_yaml(_PROJECT_ROOT / "config" / "workflow_config.yml")
    test_cfg = _load_yaml(_PROJECT_ROOT / "config" / "test_config.yml")
    for section in (workflow.get("database", {}), test_cfg.get("postgis", {})):
        names.update(v for k, v in section.items() if k.endswith("_schema") and isinstance(v, str))
    return frozenset(names)


def schema_content(engine, schemas) -> dict[str, tuple[int, str]]:
    """Row count and content checksum of every table in *schemas*. Read-only.

    The checksum does not depend on the order of the rows.
    """
    from sqlalchemy import text

    content = {}
    with engine.connect() as conn:
        tables = conn.execute(
            text("SELECT schemaname, tablename FROM pg_tables WHERE schemaname = ANY(:s) ORDER BY 1, 2"),
            {"s": sorted(schemas)},
        ).all()
        for schema, table in tables:
            count, digest = conn.execute(text(
                "SELECT count(*), md5(string_agg(h, '' ORDER BY h)) "
                f'FROM (SELECT md5(t::text) AS h FROM "{schema}"."{table}" t) x'
            )).one()
            content[f"{schema}.{table}"] = (count, digest or "")
    return content


def content_changes(before: dict, after: dict) -> list[str]:
    """Describe every table that was added, removed or changed between two :func:`schema_content` results."""
    changes = []
    for table in sorted(before.keys() | after.keys()):
        if table not in before:
            changes.append(f"{table} is new")
        elif table not in after:
            changes.append(f"{table} is gone")
        elif before[table] != after[table]:
            rows = f"{before[table][0]} -> {after[table][0]} rows" if before[table][0] != after[table][0] else "same row count"
            changes.append(f"{table} has other content ({rows})")
    return changes


def validate_test_schema(name: str) -> str:
    """Return *name* if it is a valid test schema name, else raise ``ValueError``."""
    if not _NAME_RE.fullmatch(name or ""):
        raise ValueError(
            f"Refusing schema {name!r}: test schemas must match {_NAME_RE.pattern} "
            f"(lowercase identifier ending in {TEST_SCHEMA_SUFFIX!r})"
        )
    if len(name) > _MAX_NAME_LENGTH:
        raise ValueError(
            f"Refusing schema {name!r}: PostgreSQL shortens names over {_MAX_NAME_LENGTH} bytes"
        )
    if name in protected_schemas():
        raise ValueError(f"Refusing schema {name!r}: it is a configured production/system schema")
    return name


_MISSING = object()


def schema_tag(conn, name: str):
    """Return the schema comment, ``None`` if uncommented, or ``_MISSING`` if the schema does not exist."""
    from sqlalchemy import text

    row = conn.execute(
        text("SELECT obj_description(oid, 'pg_namespace') FROM pg_namespace WHERE nspname = :n"),
        {"n": name},
    ).first()
    return _MISSING if row is None else row[0]


def create_test_schema(conn, name: str) -> str:
    """Create a fresh, tagged test schema.

    A leftover schema of the same name is dropped only if it carries our tag
    (e.g. kept by a previous ``--keep-test-schemas`` run). An existing *untagged*
    schema raises ``RuntimeError`` and is left untouched.
    """
    from sqlalchemy import text

    validate_test_schema(name)
    tag = schema_tag(conn, name)
    if tag is not _MISSING:
        if tag != TEST_SCHEMA_TAG:
            raise RuntimeError(
                f"Schema {name!r} already exists without the {TEST_SCHEMA_TAG!r} tag; "
                "refusing to reuse or drop it"
            )
        conn.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
    conn.execute(text(f'CREATE SCHEMA "{name}"'))
    conn.execute(text(f"COMMENT ON SCHEMA \"{name}\" IS '{TEST_SCHEMA_TAG}'"))
    return name


def drop_test_schema(conn, name: str) -> bool:
    """Drop a tagged test schema after re-validating it. Returns ``True`` if dropped."""
    from sqlalchemy import text

    validate_test_schema(name)
    tag = schema_tag(conn, name)
    if tag is _MISSING:
        return False
    if tag != TEST_SCHEMA_TAG:
        raise RuntimeError(
            f"Schema {name!r} is not tagged {TEST_SCHEMA_TAG!r}; refusing to drop it"
        )
    conn.execute(text(f'DROP SCHEMA "{name}" CASCADE'))
    return True
