# Delta Specification: test-safety (STORY-102)

## ADDED Requirements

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
Integration tests SHALL skip with a reason when their data or database is missing, or when they write to PostGIS without using the test schema rules.

#### Scenario: [Q1 Happy Path] Requested integration tests are found
- **GIVEN** the renamed folder `tests/core_integ`
- **WHEN** `pytest -m integration` collects the tests
- **THEN** all 126 existing integration tests are found

#### Scenario: [Q2 Validation & Boundary] Database or data missing
- **GIVEN** no database configured, a database that cannot be reached, or a missing test file
- **WHEN** a test that needs it is requested
- **THEN** it skips and says what is missing

#### Scenario: [Q3 Security & Authorization] Old tests that write to PostGIS
- **GIVEN** the five old test files that can replace or drop tables
- **WHEN** they are requested with `-m integration`
- **THEN** every test in them is skipped before any setup runs, and the reason names STORY-108

#### Scenario: [Q4 Failure & Resilience] Options are missing
- **GIVEN** an environment without the pytest plugins from `requirements.txt`
- **WHEN** `pytest` starts
- **THEN** it stops with a message about the unrecognized option, and runs no test
