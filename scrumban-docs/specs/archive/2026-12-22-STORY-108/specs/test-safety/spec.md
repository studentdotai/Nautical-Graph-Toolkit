# Delta Specification: test-safety (STORY-108)

## ADDED Requirements

### Requirement: Check a release against real PostGIS
The project SHALL have one documented command that runs all integration tests against real PostGIS and real charts, and SHALL report a failed or missing PostGIS comparison instead of leaving it out.

#### Scenario: [Q1 Happy Path] Check a release
- **GIVEN** PostGIS with the chart schema `enc_west`, the charts in `data/test_files/` and the generated test graphs
- **WHEN** a Maintainer runs the documented integration command
- **THEN** all tests pass, no test is skipped because of missing data or a missing database, and the result is saved in a file that can be attached to the release

#### Scenario: [Q2 Validation & Boundary] A PostGIS query fails
- **GIVEN** PostGIS is configured and can be reached
- **WHEN** a query or conversion in PostGIS fails during a test that compares backends
- **THEN** that test fails and shows the database error, instead of comparing only the other backends

#### Scenario: [Q2 Validation & Boundary] One chart layer differs
- **GIVEN** one chart layer whose content differs between the backends
- **WHEN** the chart layers are compared
- **THEN** the test fails and names the layer, even if all other layers match

#### Scenario: [Q3 Security & Authorization] Working data stays unchanged
- **GIVEN** the schemas named in `config/workflow_config.yml` and `config/test_config.yml`, such as `enc_west`, `graph` and `ngt_source_graph_test`
- **WHEN** the integration tests run
- **THEN** the tables in these schemas and their content are the same afterwards; otherwise the run fails and names the changed tables

#### Scenario: [Q4 Failure & Resilience] A run is interrupted
- **GIVEN** a run that was stopped and left test schemas behind
- **WHEN** the integration tests run again
- **THEN** the leftover schemas are replaced, and the tests pass without manual cleanup

## MODIFIED Requirements

### Requirement: Integration tests skip safely
Integration tests SHALL skip with a reason when their data or database is missing, and SHALL write to PostGIS only in schemas created with the test schema rules.

#### Scenario: [Q1 Happy Path] Requested integration tests are found
- **GIVEN** the folder `tests/core_integ`
- **WHEN** `pytest -m integration` collects the tests
- **THEN** the tests of every file in the folder are found, including the chart conversion tests

#### Scenario: [Q2 Validation & Boundary] Database or data missing
- **GIVEN** no database configured, a database that cannot be reached, or a missing or empty test file
- **WHEN** a test that needs it is requested
- **THEN** it skips and says what is missing

#### Scenario: [Q3 Security & Authorization] Chart conversion into PostGIS
- **GIVEN** a test that converts charts into PostGIS
- **WHEN** it runs
- **THEN** it writes to a tagged test schema, which keeps its tag and is dropped by the normal cleanup

#### Scenario: [Q4 Failure & Resilience] Options are missing
- **GIVEN** an environment without the pytest plugins from `requirements.txt`
- **WHEN** `pytest` starts
- **THEN** it stops with a message about the unrecognized option, and runs no test
