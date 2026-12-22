# Capability Specification: route-search

## Active Requirements

### Requirement: Respect one-way edges when searching for a route
On a directed graph, the first and second search pass of a maritime route SHALL use edges only in their permitted direction and with the weight of that direction.

#### Scenario: [Q1 Happy Path] Take the permitted detour
- **GIVEN** a directed graph whose direct edge is one-way against me, and a permitted detour outside the search corridor of that edge
- **WHEN** a maritime route is calculated
- **THEN** the route follows the detour and uses only permitted directions

#### Scenario: [Q2 Validation & Boundary] No permitted path exists
- **GIVEN** a directed graph in which the destination can be reached only against a one-way edge
- **WHEN** a maritime route is calculated, with or without smoothing
- **THEN** no route is returned

#### Scenario: [Q3 Security & Authorization] N/A - no trust boundary; undirected graphs keep working
- **GIVEN** an undirected graph, already in memory, so that no permission or outside input is involved
- **WHEN** a maritime route is calculated
- **THEN** edges can be used in both directions, and the result is the same as before the change

#### Scenario: [Q4 Failure & Resilience] A narrow corridor still contains the cheapest route
- **GIVEN** the recorded Golden Gate graph, where opposite edges have different weights
- **WHEN** the recorded test routes are calculated with a 0.5 NM corridor
- **THEN** each route costs the same as the cheapest path found independently by `networkx`

## Technical Guardrails & Lessons Learned (Progressive Disclosure)

| Guardrail Rule (1-Line Summary) | Read Detailed `learn/` File When... | Reference File |
| :--- | :--- | :--- |
