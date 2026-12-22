# Capability Specification: runtime-environment

## Active Requirements

### Requirement: Create graphs on a fresh install
The system SHALL create a base graph on PostGIS and on GeoPackage in an environment built only from the install guide.

#### Scenario: [Q1 Happy Path] Base graph on both backends
- **GIVEN** a new environment built from the install guide
- **WHEN** the San Francisco to Los Angeles base graph is created on PostGIS and on GeoPackage
- **THEN** both runs finish with a non-empty graph, and the PostGIS run builds it in the database without falling back to memory

#### Scenario: [Q2 Validation & Boundary] Recompiled versions stay compatible
- **GIVEN** `requirements.in` with `sqlalchemy>=2.0.42,<2.1`
- **WHEN** `requirements.txt` is recompiled without upgrading other packages
- **THEN** it pins an SQLAlchemy version within those limits, and every changed pin is listed in the card

#### Scenario: [Q3 Security & Authorization] Working data is not touched
- **GIVEN** the working schemas `graph`, `grid`, `routes` and `enc_west`, and the file `data/enc_west.gpkg`
- **WHEN** the fresh-install check runs with a config whose write schemas end in `_test`
- **THEN** the working schemas and the file are unchanged afterwards

#### Scenario: [Q4 Failure & Resilience] Existing behaviour is kept
- **GIVEN** the 348 unit tests that passed before this change
- **WHEN** the unit tests run in the new environment and in the existing one
- **THEN** all 348 still pass

### Requirement: Detect incompatible library versions
The unit tests SHALL fail when an installed package is older than the minimum that the installed pandas declares.

#### Scenario: [Q1 Happy Path] Compatible versions
- **GIVEN** SQLAlchemy 2.0.42 or later with pandas 3.1
- **WHEN** the unit tests run
- **THEN** a table is read through a SQLAlchemy engine, and the version check reports no problems

#### Scenario: [Q2 Validation & Boundary] SQLAlchemy is too old
- **GIVEN** SQLAlchemy 2.0.41 with pandas 3.1
- **WHEN** the unit tests run
- **THEN** both checks fail, and the version check names the package, the installed version and the required version

#### Scenario: [Q3 Security & Authorization] No credentials or network
- **GIVEN** an environment without database credentials
- **WHEN** the two checks run
- **THEN** they use only in-memory SQLite and open no network connection

#### Scenario: [Q4 Failure & Resilience] A required package is missing
- **GIVEN** a package that the check covers is not installed
- **WHEN** the version check runs
- **THEN** it reports the package as missing instead of stopping with an unhandled error

### Requirement: Report failures without undefined names
The library SHALL NOT raise `NameError` because of a name that was never defined or imported.

#### Scenario: [Q1 Happy Path] EdgeCleaner can be created
- **GIVEN** a data factory
- **WHEN** an `EdgeCleaner` is created
- **THEN** it is ready to use and its timers work

#### Scenario: [Q2 Validation & Boundary] Edges table without geometry
- **GIVEN** a GeoPackage whose `edges` table has no `geom` or `geometry` column
- **WHEN** directional weights are calculated
- **THEN** `sqlite3.OperationalError` is raised and says that no geometry column was found

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary
- **GIVEN** this requirement only corrects names inside the library
- **WHEN** the change is reviewed
- **THEN** no new input, credential or permission is involved

#### Scenario: [Q4 Failure & Resilience] New undefined names are caught
- **GIVEN** code that uses an undefined name
- **WHEN** the board's quality check runs
- **THEN** it fails and names the file and line

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
