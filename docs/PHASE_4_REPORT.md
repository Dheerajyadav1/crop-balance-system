# Phase 4: Read-only crop scenario simulation

Completed on 2026-12-15 after Phase 4 approval. Phase 5 has not started.

## Phase summary

Added `POST /simulate` to compare 1-10 independent crop/season alternatives using a shared land area
and forecast year. Responses include predicted yield, proposed production, estimated requirement,
existing registered supply, projected total, ratio, balance classification, recommendation, urgency,
and explanation. Request order is preserved; no profitability ranking or land-allocation optimization
is implied. The response explicitly states supply scope and prediction limitations.

Both the existing `/predict` endpoint and simulation now share a pure scenario calculator and the
same inference helpers. Supply totals for all candidates come from one grouped, parameterized SELECT.
Simulation never calls confirmation, writes a record, commits, changes model state or trains.

## Files changed

| Files | Purpose |
|---|---|
| `app/utils/schema.py` | Shared crop/season validation plus bounded simulation request and documented response schemas. |
| `app/services/__init__.py`, `app/services/scenarios.py` | Pure arithmetic and balance orchestration shared by previews and simulations. |
| `app/routers/balance.py` | New endpoint, grouped supply lookup, shared scenario helper and reusable yield inference; existing response contracts retained. |
| `app/main.py` | Remove duplicate OpenAPI operation IDs by documenting GET health/readiness routes separately from unchanged HEAD support. |
| `tests/test_simulation.py` | Multi-crop behavior, single-preview agreement, invalid inputs, precision, storage failures, no-write guards and OpenAPI coverage. |
| `scripts/smoke_pipelines.py` | Add actual-artifact simulation checks and an executed three-crop example to the smoke report. |
| `reports/phase4_tests.xml`, `phase4_results.json` | Final automated test and integrity evidence. |
| `reports/phase4_api_smoke.json` | Executed selected-model scenarios and storage-invariance checks using local SQLite. |
| `README.md`, `docs/SCENARIO_SIMULATION.md`, this report | API contract, worked example, shared calculation design, limitations and phase results. |

No files were deleted. No dependencies, database schema, model artifacts or original datasets were
changed. Original CSV hashes match Phase 0; both model binaries and sidecars are unchanged from Phase 3.

## Technical decisions

Each candidate explicitly specifies crop and season, while area and year are shared. This supports
the requested Wheat/Maize/Rice example by representing Wheat/Rabi, Maize/Kharif and Rice/Kharif as
different growing-period alternatives. Treating Wheat as a Kharif option would conflict with the
existing dataset-backed validation. Every result uses the full available area, not a fraction of it;
there is no summed production total across alternatives.

One grouped SELECT filters by the resolved year and the requested crop/season pairs, then sums stored
production for each pair. All alternatives therefore use a common statement-level view of registered
supply. Missing pairs default to zero; unrelated crop/year/season records are excluded. A concurrent
confirmation can change a subsequent request, but proposed production from one alternative never
changes another alternative's existing supply.

The pure service calls the existing seven-band balance engine and exposes detailed, unrounded numeric
results alongside the unchanged legacy balance shape. `/predict` retains its original rounding and
fields. Full precision in simulation prevents tiny nonzero requirement values from appearing to be
zero when ratios are computed. Zero requirement produces a null ratio; invalid or overflowed numbers
return 503 instead of non-JSON infinities.

The endpoint accepts 1-10 unique candidates and rejects duplicate normalized crop/season pairs,
unsupported pairs, out-of-range years, invalid areas and unknown environment/region fields with 422.
No environmental or regional inputs are introduced because current selected models do not support
them. Candidate-level year/area overrides are also rejected so the comparison contract stays explicit.
An invalid request performs no inference; any inference/storage failure returns one 503 error without
a partial result or write. Existing POST request contracts remain unchanged.

Results preserve request order and expose `ranked: false`. The models use historical crop medians,
not farm-specific environmental data. Forecast year scopes registered supply but does not change those
median predictions. Requirement target provenance and population/geographic coverage are unknown;
registered supply is not national or regional total supply. These limits are returned with each
comparison and reinforced by the recommendation explanation. No financial claim is made.

## Verification

Commands executed:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase4_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py --report reports/phase4_api_smoke.json
git diff --check
```

Final test result: **117 passed plus 5 subtests, zero failed**, in **12.82 seconds**. JUnit counts 122
cases including subtests. The suite adds 29 simulation cases to the prior 88 tests, including
parameterized invalid-input cases. One upstream Starlette/httpx TestClient deprecation warning remains.
The new OpenAPI check initially revealed duplicate health/readiness operation IDs; these were fixed,
and GET/HEAD behavior and unique OpenAPI IDs now pass.

Read-only verification is executable: a SQL listener rejects any non-SELECT statement, a session
listener forbids commits, and the test asserts exactly one registered-supply query for a multi-crop
request. Complete farmer/confirmation snapshots remain unchanged on success and on failure in a
later candidate. Tests also verify mixed-season and all-10-crop inputs, same-result agreement with
`/predict`, explicit/default years, unrelated stored-record exclusion, duplicate/unknown inputs,
model unavailability, database failure sanitization, overflow, zero requirement, numeric precision
and request/response OpenAPI schemas.

The real-artifact smoke run loaded unchanged Phase 3 models and verified all 10 supported crop
scenarios, read-only simulation, readiness and confirmation retry behavior in isolated SQLite. It also
executed the three-crop 10-hectare example, returning model-estimated production of 32 T for Wheat,
30 T for Maize and 34.9 T for Rice. These are model outputs, not observed harvests or accuracy metrics.
The example starts with empty registered supply and is not evidence of a real market shortage.

Source parsing, whitespace checks, original CSV checksums and unchanged-artifact checks passed.
No remote database was contacted, no models were retrained, and no new dependencies were installed.

## Verified metrics

- Seven explicit application paths, including the new `/simulate` (framework docs excluded).
- Up to 10 independent alternatives per simulation; all 10 supported crops verified with real artifacts.
- One grouped registered-supply SELECT per simulation, enforced in an integration test.
- Zero farmer/confirmation changes during simulation, verified by snapshots and write guards.
- 117 passing tests plus 5 passing subtests; measured run time 12.82 seconds, not API latency.
- Both original datasets and both selected model artifacts/sidecars unchanged.

Sources: `reports/phase4_tests.xml`, `reports/phase4_api_smoke.json`, `reports/phase4_results.json`.
No throughput, latency percentile, code-coverage or production scalability claim is made here.

## Outstanding issues and next phase

Simulation is illustrative decision support with historical crop medians and unknown target/supply
scope. It does not optimize land allocation, rank profitability or personalize agronomic estimates.
Read-only tests use SQLite; PostgreSQL behavior has not been executed against the remote service.
Startup still creates missing tables as before; the read-only guarantee applies to requests, not
initial database setup. Earlier credential rotation, PostgreSQL enum migration and demo-security
limitations remain relevant.

Phase 5 should measure meaningful code coverage and locally benchmark prediction versus multi-crop
simulation, with request counts, error rate, throughput and latency percentiles backed by execution.
Use local storage, document hardware/configuration and warm-up, and make no production-scalability
claim from a local benchmark. **Phase 5 has not started and requires approval under the supplied plan.**
