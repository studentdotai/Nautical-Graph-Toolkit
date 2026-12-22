# Capability Specification: weights-workflow

## Active Requirements

### Requirement: Weigh a graph without closing other database sessions
The weights workflow SHALL close another database session only if that session blocks the graph tables and the user asked for it with `--close-blocking-sessions`.

#### Scenario: [Q1 Happy Path] Other work continues
- **GIVEN** another session is running a query in the same database that does not block the graph tables
- **WHEN** the weights workflow starts
- **THEN** the workflow continues, and that query finishes normally

#### Scenario: [Q2 Validation & Boundary] A session blocks the graph tables
- **GIVEN** a session holds a lock on the target graph tables
- **WHEN** the workflow starts without `--close-blocking-sessions`
- **THEN** it names the session and the option, stops with exit code 1, and changes no table

#### Scenario: [Q2 Validation & Boundary] Uppercase letters in a name
- **GIVEN** a graph or schema name with uppercase letters, and a session that blocks the lowercase tables the workflow writes
- **WHEN** the workflow starts
- **THEN** it finds and names that session

#### Scenario: [Q2 Validation & Boundary] The user asks to close blocking sessions
- **GIVEN** one session blocks the target graph tables and another session is running an unrelated query
- **WHEN** the workflow starts with `--close-blocking-sessions`
- **THEN** it closes only the blocking session and continues

#### Scenario: [Q2 Validation & Boundary] Dry run
- **GIVEN** a session blocks the target graph tables
- **WHEN** the workflow starts with `--dry-run`, with or without `--close-blocking-sessions`
- **THEN** it reports the session, closes nothing and ends with exit code 0

#### Scenario: [Q3 Security & Authorization] Shared database
- **GIVEN** a database shared with other users
- **WHEN** the workflow reports or closes blocking sessions
- **THEN** it closes none without the option, stops if the database refuses to close one, and never shows the text of another user's query

#### Scenario: [Q4 Failure & Resilience] Two runs at the same time
- **GIVEN** two weights workflows that read the same source graph and write different target graphs
- **WHEN** they run at the same time
- **THEN** both finish

### Requirement: Check the configured graph schema
The weights workflow SHALL run its database health check on the target graph in the schema `database.graph_schema`, after it has checked for blocking sessions.

#### Scenario: [Q1 Happy Path] Configured schema
- **GIVEN** `database.graph_schema` is set to a schema other than `graph`
- **WHEN** the workflow starts
- **THEN** the health check reports on the target graph in the configured schema

#### Scenario: [Q2 Validation & Boundary] First run
- **GIVEN** the target graph tables do not exist yet
- **WHEN** the workflow starts
- **THEN** both checks pass and the workflow continues

#### Scenario: [Q2 Validation & Boundary] Another graph is locked
- **GIVEN** another run holds an exclusive lock on the tables of a different graph in the same schema
- **WHEN** the workflow starts
- **THEN** it continues without waiting for that lock

#### Scenario: [Q3 Security & Authorization] N/A
- N/A - the health check only reads database statistics with the user's own permissions

#### Scenario: [Q4 Failure & Resilience] A table is locked exclusively
- **GIVEN** a session holds an exclusive lock on a target graph table
- **WHEN** the workflow starts
- **THEN** it reports the session and stops, instead of waiting without a message

### Requirement: Report how many edges each layer changed
Static weighting in the GeoPackage `sql` mode SHALL report the number of edges that each chart layer changed, and the number of layers that changed at least one edge.

#### Scenario: [Q1 Happy Path] Layers change edges
- **GIVEN** a graph and charts where at least one layer affects the weights
- **WHEN** static weights are applied in `sql` mode
- **THEN** the summary and the log give the number of changed edges per layer, and `layers_applied` counts these layers

#### Scenario: [Q2 Validation & Boundary] A layer changes nothing
- **GIVEN** a layer that touches no edge
- **WHEN** static weights are applied in `sql` mode
- **THEN** its counts are 0, never negative, and it does not count as applied

#### Scenario: [Q3 Security & Authorization] N/A
- N/A - the counts are read from the user's own graph file; there is no trust boundary

#### Scenario: [Q4 Failure & Resilience] A layer fails
- **GIVEN** the update for one layer fails
- **WHEN** static weights are applied in `sql` mode
- **THEN** the error is logged as today, that layer reports 0, and the counts of the other layers are correct

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
