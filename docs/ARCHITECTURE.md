# Architecture

The [README diagram](../README.md#architecture-and-stack) shows the implemented flow. Training is offline; requests never trigger training. Startup loads compatible trusted pipelines and creates missing database tables. Liveness checks the process; readiness checks both models and database connectivity.

## Offline boundary

Original CSV files feed shared preparation and chronological partitions. Model comparison selects configurations using forward validation before the held-out 2023-2024 evaluation. Both selected estimators use crop medians fitted through 2020. Pipeline artifacts contain fitted encoding and estimator; JSON metadata records source hashes, versions and evaluation. Retraining follows the saved selection recipe and refuses changed source data until comparison is rerun. Version/checksum checks detect incompatibility or corruption, not malicious artifacts.

## Request boundary

Pydantic validates crop/season, area and year. Routes coordinate requirement and yield pipelines, SQLAlchemy storage and the pure scenario calculator. Production equals hectares times tonnes/hectare. The balance engine compares projected tonnes converted to million tonnes against the requirement target. Zero requirements and nonfinite output have explicit handling.

Simulation makes one parameterized grouped SELECT for all alternatives and the resolved year. Every candidate receives the full area and its own registered supply, preserving input order without ranking or accumulating other alternatives. The request does not insert, commit or train. Later confirmations may change future reads; this is not a reserved planting allocation.

## Persistence boundary

`farmers` stores confirmed production by crop, season and year. Confirmations predict production and insert a record; previews do not. With `Idempotency-Key`, a confirmation-request record stores hashed key/payload and the farmer reference in the same transaction. A unique constraint resolves competing retries and the losing transaction rolls back. Identical retries reuse the stored result; conflicting payloads return 409. No header means a new registration on every call.

SQLite is the tested development backend. PostgreSQL configuration and legacy enum migration instructions are in the README; no remote deployment or migration was performed. Keys are global and retained, and the API has no authentication or region identity. Registered totals cannot be treated as complete national or regional supply.

## Code map

| Responsibility | Source |
|---|---|
| Lifecycle and health | [main.py](../app/main.py) |
| Routes, validation and persistence | [balance.py](../app/routers/balance.py) |
| Shared scenario calculation | [scenarios.py](../app/services/scenarios.py) |
| Pipeline preparation and artifacts | [pipeline.py](../app/models/pipeline.py) |
| Selected estimator | [baseline.py](../app/models/baseline.py) |
| Classification | [balance_system.py](../app/models/balance_system.py) |
