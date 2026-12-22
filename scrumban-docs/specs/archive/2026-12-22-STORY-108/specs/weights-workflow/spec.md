# Delta Specification: weights-workflow (STORY-108)

## ADDED Requirements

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
