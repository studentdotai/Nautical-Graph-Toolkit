# Delta Specification: test-safety (STORY-109)

## ADDED Requirements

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
