# Agent Rules for Nautical Graph Toolkit

Guidelines for Claude Code's behavior and collaboration patterns when working with this project.

## File Purpose & Navigation

This file defines **HOW Claude Code should operate** and **WHEN to take action**. It focuses on:
- Behavioral guidelines and operational principles
- Error handling patterns and reliability practices
- Testing and validation workflows

**For project-specific technical knowledge** (architecture, dependencies, domain concepts), see `/dev/rules-local/CLAUDE.md`.

**Reading order**: `/dev/rules/AGENTS.md` (generic) -> this file (project overrides) -> `/dev/rules-local/CLAUDE.md` (project knowledge).

## Core Operational Principles

Generic rules (Karpathy laws, absolute paths, code citations, MemSearch recall, Scrumban lifecycle) live in `/dev/rules/AGENTS.md`. Project-specific additions:

1. **docs7-agent First**: Always use the docs7-agent (via Task tool) for GDAL, GeoPandas, SQLAlchemy, Pydantic, and other library documentation. **CRITICAL**: GDAL 3.10.3 is an exact pinned requirement (see `/dev/rules-local/CLAUDE.md`).
2. **Read-Only Exploration**: Planning tasks are read-only. Implementation tasks can modify files.
3. **Communication Style**: No emojis unless requested. Concise, professional, maritime-aware (NM, draft, clearance, soundings); correctness over validating user beliefs.
4. **Targeted Edits**: Prefer targeted edits over rewriting whole files.

## docs7-agent Integration

**Always** use the docs7-agent (via Task tool with subagent_type='docs7-agent') when working with external libraries (GDAL, GeoPandas, SQLAlchemy, Pydantic, NetworkX, H3).

**Priority**: docs7-agent real-time docs > Training data (GDAL APIs change frequently between versions)

**Full workflow details**: See `/dev/rules-local/CLAUDE.md` section "Documentation and API Accuracy"
**Detailed usage guide**: See `.claude/skills/context7-usage/SKILL.md`

**Libraries requiring docs7-agent:**
- GDAL (S-57 driver, VectorTranslate, ogr2ogr)
- GeoPandas (to_postgis, to_file, spatial operations)
- SQLAlchemy/GeoAlchemy2 (PostGIS extensions, ORM)
- Pydantic (validation models, field validators)
- NetworkX (graph algorithms, A*)
- H3 (hexagonal grid operations)

## Testing Workflows

### Running Tests

```bash
# Unit tests only (mocked, fast); never touches PostGIS
pytest -n auto

# Integration tests (real S-57 data, slow 5-15 min)
pytest -m integration -p no:randomly tests/core_integ

# With coverage
pytest --cov=nautical_graph_toolkit --cov-report=html
```

**Test structure details**: See `/dev/rules-local/CLAUDE.md` section "Testing Structure"
**Test standards and conventions**: See `/dev/rules-local/CODE_STANDARDS.md`

### Test Execution Context

- **Unit tests**: Mock GDAL dependencies, no real data required
- **Integration tests**: Require real S-57 files in `data/ENC_ROOT/`
- **Fixtures**: Defined in `tests/conftest.py`

## Task Execution

Follow `/dev/rules/AGENTS.md` section 3 (Scrumban + MemSearch). Do not create `dev/tasks/`, `dev/todo/` or `dev/progress/` entries.

## Error Handling Patterns

### GDAL Import Errors

Always check GDAL availability gracefully:

```python
try:
    from osgeo import gdal
    gdal.UseExceptions()  # Enable exception mode
except ImportError:
    raise ImportError(
        "GDAL is required but not installed. "
        "Install with: conda install -c conda-forge gdal=3.10.3"
    )
```

### SQLite RTREE Support

GeoPackage rtree queries require SQLite with RTREE support. Conda's `sqlite` package provides this on all platforms (Linux, macOS ARM/Intel, Windows):

```python
# Conda's sqlite provides RTREE support when environment is activated
import sqlite3

# Verify RTREE is available
conn = sqlite3.connect(':memory:')
conn.execute('CREATE VIRTUAL TABLE test USING rtree(id, minx, maxx)')
```

**Note:** The code still includes a `try/except ImportError` block for `pysqlite3` for backward compatibility, but Conda's `sqlite` is the recommended solution for cross-platform RTREE support.

### PostGIS Connection Errors

Always validate connection string format:

```python
# CORRECT format for PostGIS
# PG:dbname=maritime host=localhost user=user password=pass

# INCORRECT format (PostgreSQL URL style won't work with GDAL)
# postgresql://localhost/maritime

# Validate connection before use
try:
    conn = psycopg2.connect(
        host=host, port=port, dbname=dbname,
        user=user, password=password
    )
    conn.close()
except psycopg2.OperationalError as e:
    raise ConnectionError(f"Failed to connect to PostGIS: {e}")
```

## Skill Development

When encountering **reusable procedures** during work:

1. **Identify**: Recognize patterns that will be used again (environment setup, testing procedures, database operations)
2. **Document**: Create `.claude/skills/[skill-name]/SKILL.md` following skill template structure
3. **Reference**: Invoke the skill by name in future work
4. **Link**: Mention it in the card's `tasks.md` or the capability `learn/` note

**Existing skills**: environment-setup, graph-routing, s57-import, postgis-setup, integration-tests, gdal-s57-setup, backend-optimization, mock-gdal, context7-usage, and 5 dev skills

## Cross-References

- **Generic Agent Rules**: `/dev/rules/AGENTS.md`
- **Project Knowledge**: `/dev/rules-local/CLAUDE.md`
- **Code Standards**: `/dev/rules-local/CODE_STANDARDS.md`
- **Development Workflow**: `/dev/rules-local/WORKFLOW.md`
- **Skills**: `.claude/skills/`
- **Dev Hub**: `/dev/README_DEV.md` (notebook tooling, templates)
- **Tasks**: `/scrumban-docs/specs/`
