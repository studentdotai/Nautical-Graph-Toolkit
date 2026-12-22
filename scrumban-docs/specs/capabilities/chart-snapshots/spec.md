# Capability Specification: chart-snapshots

## Active Requirements

### Requirement: Verify upgrades against real chart data
The unit tests SHALL compare chart conversion, chart reading, edge weights and buffers with recorded results from real NOAA charts, without a database.

#### Scenario: [Q1 Happy Path] Results are unchanged
- **GIVEN** the committed snapshots
- **WHEN** the unit tests run on the current code without PostGIS
- **THEN** all snapshot tests pass, and none is skipped

#### Scenario: [Q2 Validation & Boundary] A snapshot file is changed or missing
- **GIVEN** a snapshot file that is missing or whose hash differs from `manifest.json`
- **WHEN** the snapshots are loaded
- **THEN** the test fails and names the file

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary
- **GIVEN** the tests read only committed files with known hashes
- **WHEN** they run
- **THEN** no credential, permission or outside input is involved; packaging is covered by the next requirement

#### Scenario: [Q4 Failure & Resilience] A copied bug is noticed
- **GIVEN** chart counts read from the raw files without GDAL or project code, and one edge weight calculated by hand
- **WHEN** the tests run
- **THEN** the project's results match these values

### Requirement: Ship the snapshots with the source distribution
The source distribution SHALL contain the snapshots, their licence note and everything the unit tests need, and no private data.

#### Scenario: [Q1 Happy Path] Test from a source download
- **GIVEN** an unpacked source distribution and an environment with the project's dependencies
- **WHEN** the unit tests run in it
- **THEN** all pass

#### Scenario: [Q2 Validation & Boundary] Only the expected data is included
- **GIVEN** the list of files in `manifest.json`
- **WHEN** the source distribution is built
- **THEN** its snapshot folder contains exactly those files, `manifest.json` and `README.md`

#### Scenario: [Q3 Security & Authorization] Private files stay out
- **GIVEN** a working folder that also contains a `.env` file and an S-63 permit file
- **WHEN** the source distribution is built
- **THEN** it contains the NOAA licence note, and no S-63 data, permits or credentials

#### Scenario: [Q4 Failure & Resilience] Snapshot source is missing
- **GIVEN** a missing graph, route or chart input
- **WHEN** a Maintainer runs `make_snapshots.py`
- **THEN** it exits with code 1, names the missing path and leaves the existing snapshots unchanged

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
