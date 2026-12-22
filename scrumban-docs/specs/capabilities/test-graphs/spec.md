# Capability Specification: test-graphs

## Active Requirements

### Requirement: Generate matching test graphs
The project SHALL have a documented command that creates the same small graph in GeoPackage and PostGIS, and the weighted graphs that the integration tests expect, without changing working data.

#### Scenario: [Q1 Happy Path] Both backends hold the same graph
- **GIVEN** PostGIS with the chart schema `enc_west`, made from the 47 charts in `data/test_files/ENC_SET_TEST`
- **WHEN** a Maintainer follows the steps in `tests/TESTS_GUIDE.md`
- **THEN** both backends hold the same small graph with equal node and edge counts, and the weighted graphs exist under the names in `config/test_config.yml`

#### Scenario: [Q1 Happy Path] The generated files do not exist
- **GIVEN** the generated GeoPackages do not exist
- **WHEN** a Maintainer follows the steps in `tests/TESTS_GUIDE.md`
- **THEN** they are created without undocumented steps

#### Scenario: [Q2 Validation & Boundary] Something the command needs is missing
- **GIVEN** a missing chart set, chart file, script or database
- **WHEN** the prerequisites or the results are checked
- **THEN** the check fails before anything is written, names what is missing and says where to get it

#### Scenario: [Q3 Security & Authorization] Working data stays unchanged
- **GIVEN** the chart schema `enc_west` and the file `data/enc_west.gpkg`
- **WHEN** the command runs
- **THEN** it writes only to schemas whose names end in `_test`, both are unchanged, and no other schema appears or disappears

#### Scenario: [Q4 Failure & Resilience] The command is run again
- **GIVEN** the command has already been run, and since then a workflow has created new schemas or an interrupted test run has left test schemas behind
- **WHEN** it is run again from the start
- **THEN** it finishes without manual cleanup and gives the same counts
## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
