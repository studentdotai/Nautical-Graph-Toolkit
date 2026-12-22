# Code Standards

Project-specific additions to `/dev/rules/CODE_STANDARDS.md` (imports, base naming/typing, WHY-comments, exception specificity, `ruff`/`pytest` basics and secrets handling are defined there).

## Path Handling

Rule and rationale (agent cwd resets between calls): `/dev/rules/AGENTS.md` section 2.1. Project example:

```python
from pathlib import Path

# CORRECT - resolve from the file location
project_root = Path(__file__).resolve().parents[3]
data_path = project_root / "data" / "ENC_ROOT"
output_path = project_root / "tests" / "output" / "maritime.gpkg"

# INCORRECT - relative paths break in agent context
# data_path = "../../../data/ENC_ROOT"
# output_path = "tests/output/maritime.gpkg"
```

## File Headers

All Python files require AGPL-3.0 license header:

```python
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
```

## Naming Conventions

Base `snake_case` / `PascalCase` / `UPPER_SNAKE_CASE` rules: `/dev/rules/CODE_STANDARDS.md`. Project specifics:

### Notebooks

- **Notebooks**: lowercase_with_underscores.ipynb
- **Backend names**: Use proper capitalization (GeoPackage, PostGIS, SpatiaLite) instead of all lowercase
- **Example**: `graph_fine_GeoPackage_v2.ipynb`, `graph_PostGIS_v2.ipynb`, `graph_SpatiaLite_v2.ipynb`
- **Rationale**: Preserves proper brand/technology names for clarity

### Tests

- **Unit test files**: `tests/core/test_module_name.py`
- **Integration test files**: `tests/core_integ/test_module_name.py`
- **Test functions**: `test_specific_behavior()`
- **Test classes**: `TestClassName`

## Documentation

### Docstrings

Use Google style docstrings:

```python
def convert_enc(input_path: Path, output_db: str, mode: str = "by_layer") -> None:
    """
    Convert S-57 ENC files to GIS format.

    Args:
        input_path: Directory containing .000 files
        output_dest: Output GeoPackage/PostGIS path or connection string
        output_format: Output format ('gpkg', 'postgis', 'spatialite')

    Returns:
        None

    Raises:
        FileNotFoundError: If input directory doesn't exist
        ValueError: If format is invalid

    Example:
        >>> converter = S57Base("/data/ENCs", "maritime.gpkg", "gpkg")
        >>> converter.convert_by_enc()
    """
```

### Comments

- TODOs carry context: `# TODO(username): description`
- Complex algorithms: explain approach and trade-offs

## Error Handling

### Exceptions

Raise specific exceptions with actionable messages (include the expected path/format) and list them in the docstring `Raises:` section.

### GDAL Error Handling

**Always** enable GDAL exceptions at module level:

```python
from osgeo import gdal

gdal.UseExceptions()  # Enable exception mode (don't use error codes)

try:
    ds = gdal.OpenEx(str(path))
except RuntimeError as e:
    logger.error(f"Failed to open {path}: {e}")
    raise
```

## Logging

Use module-level logger with standard Python logging:

```python
import logging

logger = logging.getLogger(__name__)

# Usage
logger.info("Converting S-57 files...")
logger.debug(f"Processing {file_path}")
logger.warning("File already exists, skipping")
logger.error("Conversion failed")
logger.exception("Unhandled exception during processing")  # Includes traceback
```

**Log Levels:**
- **DEBUG**: Detailed diagnostic information
- **INFO**: General informational messages (progress, milestones)
- **WARNING**: Unexpected but recoverable situations
- **ERROR**: Errors that prevent specific operations
- **CRITICAL**: System-level failures

## Testing Structure

### Test Organization

- **tests/core/**: Unit tests with mocked GDAL dependencies
  - Fast execution (<1 minute for full suite)
  - No real S-57 files required
  - Mock fixtures for GDAL operations

- **tests/core_integ/**: Integration tests requiring actual S-57 files
  - Requires real data in `data/ENC_ROOT/`
  - Full pipeline validation
  - Slower execution (5-15 minutes)

### Test Coverage

- **Aim for >80% coverage** across all modules
- **All public methods require tests**
- **Integration tests for end-to-end workflows**
- **Edge cases and error conditions**

### Test Commands

```bash
pytest -n auto                           # unit (fast, the default selection)
pytest -m integration -p no:randomly tests/core_integ  # integration (slow)
pytest --cov=nautical_graph_toolkit --cov-report=html
```

## File Patterns

### S-57 Files

- **S-57 base files**: `*.000` (scanned recursively)
- **S-57 update files**: `*.001`, `*.002`, etc.
- **Catalog files**: `CATALOG.031`

### Output Formats

- **GeoPackage**: `.gpkg` (portable, single-file)
- **SpatiaLite**: `.sqlite` (lightweight)
- **PostGIS**: Database schemas (no file extension)
- **Route outputs**: `.geojson` (GeoJSON for visualization)

### Test Outputs

- **Unit test outputs**: Not persisted (use tmp_path pytest fixture)
- **Integration test outputs**: `tests/core_integ/test_output/*.gpkg`
- **Notebooks**: `documentation/notebooks/*.ipynb`

## Configuration Files

### YAML

Use ruamel.yaml (preserves comments and formatting):

```python
from ruamel.yaml import YAML

yaml = YAML()
yaml.preserve_quotes = True
yaml.default_flow_style = False

# Read
with open("config.yml") as f:
    config = yaml.load(f)

# Write (preserves formatting)
with open("config.yml", "w") as f:
    yaml.dump(config, f)
```

### Environment Variables

Use python-dotenv for environment configuration:

```python
from dotenv import load_dotenv
import os

load_dotenv()  # Load from .env file

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_USER = os.getenv("POSTGRES_USER")
```

## Performance Guidelines

### Large Datasets

- **Use batch processing** for >100 ENCs
- **Enable GDAL caching**: `gdal.SetCacheMax(512 * 1024 * 1024)`  # 512 MB
- **Profile critical paths** with pytest-benchmark
- **Log progress** for long-running operations

### Database Operations

- **Use transactions** for bulk inserts (PostGIS)
- **Create spatial indexes** after bulk loading (not before)
- **Vacuum/analyze** PostGIS after large updates
- **Batch operations** instead of row-by-row (use executemany)

## Code Quality Tools

### Linting

```bash
# Check for issues
ruff check

# Auto-fix safe issues
ruff check --fix

# Format code
ruff format
```

### Configuration

Ruff configuration in `pyproject.toml`:
- Line length: 100 characters
- Python version: 3.11+
- Ignore: Line too long in strings (E501 in specific contexts)

## Security

Base rules (no secrets in git, parameterized queries): `/dev/rules/CODE_STANDARDS.md`. Project-specific:

- **AGPL-3.0 compliance**: all code and dependencies must be AGPL-compatible
- Validate file paths and SQL inputs; build DB URLs from `POSTGRES_*` environment variables, never literals

## Cross-References

- **Generic Standards**: `/dev/rules/CODE_STANDARDS.md`
- **Project Knowledge**: `/dev/rules-local/CLAUDE.md`
- **Workflow**: `/dev/rules-local/WORKFLOW.md`
- **Agent Rules**: `/dev/rules-local/AGENTS.md`
