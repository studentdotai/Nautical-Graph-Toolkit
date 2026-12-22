# Capability Specification: test-safety

## Active Requirements

### Requirement: Plain pytest runs only the unit tests
The test suite SHALL run only the tests in `tests/core` and `tests/utils` unless integration tests are requested with `-m integration`.

#### Scenario: [Q1 Happy Path] Plain pytest
- **GIVEN** the repository with both kinds of tests
- **WHEN** `pytest` runs without options
- **THEN** only unit tests run, and all pass

#### Scenario: [Q2 Validation & Boundary] Integration tests not named
- **GIVEN** a user who names `tests/core_integ`, or uses another marker option such as `-m "not slow"`
- **WHEN** pytest runs without `integration` in the `-m` option
- **THEN** no integration test runs

#### Scenario: [Q3 Security & Authorization] No connection from unit tests
- **GIVEN** a `.env` file with valid database credentials and networking disabled
- **WHEN** the unit tests run
- **THEN** all pass, so none of them needs a database or network connection

#### Scenario: [Q4 Failure & Resilience] Parallel and random order
- **GIVEN** 16 CPU cores
- **WHEN** the unit tests run with `-n auto` in random order
- **THEN** they pass in about 45 seconds or less

### Requirement: Tests drop only their own schemas
Test cleanup SHALL drop a PostGIS schema only if its name ends in `_test`, it is not a configured or system schema, and the tests created it.

#### Scenario: [Q1 Happy Path] Own schema is removed
- **GIVEN** a schema that a test created through the shared fixture
- **WHEN** the test ends
- **THEN** the schema is dropped, unless the user asked to keep it

#### Scenario: [Q2 Validation & Boundary] Invalid schema name
- **GIVEN** a name without the `_test` ending, with uppercase letters, containing SQL or a line break, or longer than 63 characters
- **WHEN** a test asks to create or drop it
- **THEN** it is refused before any SQL runs

#### Scenario: [Q3 Security & Authorization] Schema the tests did not create
- **GIVEN** an existing schema without the test tag, or one named in the config files
- **WHEN** cleanup runs
- **THEN** it is never dropped

#### Scenario: [Q4 Failure & Resilience] Leftover from an interrupted run
- **GIVEN** a tagged test schema left over from an earlier run
- **WHEN** a test creates the same schema again
- **THEN** the leftover is replaced, and the test starts with an empty schema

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

### Requirement: Find the failing weight step quickly
The unit tests for weights SHALL be grouped in one file per weight step, so that a step that stops working fails its own file.

#### Scenario: [Q1 Happy Path] All weight tests pass
- **GIVEN** the test package `tests/core/weights/`
- **WHEN** the unit tests run
- **THEN** all its tests pass

#### Scenario: [Q2 Validation & Boundary] The old file is replaced
- **GIVEN** the old file `tests/core/test_weights.py`, which is about to be deleted
- **WHEN** its tests are compared with the new package
- **THEN** every test has a counterpart, no covered line or branch is lost, and the mapping is in the card

#### Scenario: [Q3 Security & Authorization] No credentials
- **GIVEN** an environment without database credentials and without network access
- **WHEN** the weight tests run
- **THEN** all pass, so none of them opens a database connection

#### Scenario: [Q4 Failure & Resilience] One step is broken
- **GIVEN** the result of one of these steps is missing: the layer list (empty), tier rules, enrichment, static weights, dynamic weights, zone penalties, the extra columns of `WeightsOpen`, or the SQL of the PostGIS table manager
- **WHEN** the weight tests run
- **THEN** the file for that step fails; another file fails only if its tests use that step

#### Scenario: [Q4 Failure & Resilience] Only one kind of static weight is broken
- **GIVEN** static blocking, static penalties or static bonuses stay neutral
- **WHEN** the weight tests run
- **THEN** `test_static_weights.py` fails

#### Scenario: [Q4 Failure & Resilience] A configuration value is wrong
- **GIVEN** a wrong zone penalty or a too low `blocking_threshold` in the configuration
- **WHEN** the weight tests run
- **THEN** the file of the step that uses the value fails

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
