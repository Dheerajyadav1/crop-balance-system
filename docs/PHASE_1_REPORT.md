# Phase 1: Security, configuration and backend correctness

Completed locally on 2026-12-15 after approval of Phase 0. Phase 2 has not started.

## Phase summary

Preserved the three existing POST routes and their response fields while correcting numerical
edge cases, initialization, validation and safe retry behavior. Registered supply is aggregated
by crop, season and the selected year. The API now describes comparisons as illustrative:
requirement provenance and geographic/population compatibility remain unverified.

## Files changed

| File | Purpose |
|---|---|
| `.env.example`, `.gitignore` | Sanitized configuration example; ignore environment variants while allowing the example. |
| `app/utils/schema.py` | Dataset-backed crop/season combinations, optional forecast year, finite numeric validation. |
| `app/routers/balance.py` | Atomic retry-key storage, scoped aggregation, safe failures, model readiness, predictable initialization. |
| `app/models/balance_system.py` | Seven explicit intervals, zero-demand behavior, finite input checks, consistent recommendations. |
| `app/models/demand_model.py` | Reject negative/nonfinite model output instead of silently clamping it. |
| `app/models/supply_model.py` | Reject unsupported crop/season reference encodings and invalid model output. |
| `app/main.py` | Remove startup training; add GET/HEAD readiness endpoint; dispose engine on shutdown. |
| `requirements-dev.txt` | Add pytest for parameterized business-logic and integration tests. |
| `tests/test_api.py` | Adapt original tests to full model readiness checks. |
| `tests/conftest.py` | Force isolated SQLite configuration before app imports. |
| `tests/test_phase1.py` | Business boundaries, validation, retries, concurrent requests, rollback, startup and readiness. |
| `README.md` | Contracts, limits, retry examples, enum migration, secret rotation and explicit training instructions. |
| `reports/phase1_tests.xml` | Raw JUnit test results (includes subtests). |
| `reports/phase1_results.json` | Test summary, dependency versions, unchanged-data checks and limitations. |
| `docs/PHASE_1_REPORT.md` | This implementation report. |

No files were deleted. Original datasets and persisted model artifacts are byte-for-byte unchanged.
No database credentials were rotated and no Git history was rewritten.

## Technical decisions and contract changes

- Supported combinations come from the intersection of demand crops and observed yield crop/season
  pairs: 10 crops, 3 seasons. No guessed Bajra/Millets mapping. Unsupported combinations now return
  422 rather than silently encoding a different crop. Annual Sugarcane is newly accepted; Zaid is
  retained as an enum label but has no supported pair. This is an intentional validation tightening.
- Optional `year` preserves current-year requests. Historical overlap is 2010-2024; 2025-2027 is a
  bounded, explicitly unvalidated demonstration horizon. No forecasting accuracy is implied.
  An omitted year is rejected once the server date falls outside the supported range.
- `Idempotency-Key` is optional to preserve the existing request contract. Supplied keys are hashed,
  unique, and globally scoped in a separate `confirmation_requests` table. Same key/same normalized
  payload returns the saved result, including when models later become unavailable. A different
  payload gives 409. Distinct keys mean distinct registrations. No-key clients retain the legacy
  insert-per-request behavior and must adopt keys to get duplicate protection. Keys have no expiry;
  this is a demo policy, not an authentication or account identity mechanism.
- Farmer and retry records are committed atomically. A concurrent uniqueness conflict rolls back
  the losing farmer insert and returns the winning record. This was executed with two synchronized
  threads against a temporary SQLite database, not just simulated with mocks.
- A separate table avoids changing existing farmer columns. PostgreSQL's existing `seasonenum`
  requires a manual `annual` label migration, documented in README; `create_all` does not alter enums.
  No remote migration was performed. SQLite upgrade preservation was tested.
- Seven positive-demand thresholds remain unchanged. Results add `balance_ratio` and `classification`.
  Zero requirement yields a null ratio: zero supply maintains; positive supply suggests reduction/review.
  Negative, nonfinite and overflowed values are rejected. Financial incentive calculations and guessed
  alternative-crop rankings were removed from the unused recommendation helper; it now groups the
  actual emitted action strings and cannot fail on an absent incentive field.
- Startup never trains. It loads trusted artifacts once, clears partial state on failure and logs only
  sanitized messages. `/health` is liveness; `/ready` combines storage connectivity and model component
  availability. Readiness does not prove model accuracy or full PostgreSQL schema migration readiness.
- Database and inference failures produce generic 503 responses without embedding exception details.
  Existing data-preprocessing and model-training design are intentionally deferred to Phase 2.

## Verification

Commands executed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase1_tests.xml
git diff --check
```

The first restricted installation attempt could not resolve pytest. The authorized installation
succeeded. A test collection attempt while installation was still finishing failed on missing
FastAPI; after installation completed, the suite passed. The final run: **59 passed, 5 subtests
passed, 0 failed**, in **6.93 seconds**, with one upstream Starlette warning about the current httpx
TestClient integration. JUnit counts subtests separately, so it reports 64 successful cases and
6.948 seconds including its reporting overhead. These are test-run durations, not API latency.

Tests cover all seven interval boundaries, zero/invalid demand and supply, unsupported inputs,
explicit years, empty supply, read-only previews, successful confirmation, sequential and concurrent
retries, key conflicts, database failure sanitization, rollback, partial model availability, success
and failure startup, liveness/readiness, and preservation of existing farmer rows when adding the
retry table. Original aggregation tests still cover unrelated crop, season and year records.

Model predictions and loads are stubbed: no existing pickle files were deserialized. Tests set
SQLite before app import and never connect to remote PostgreSQL. Checksums were compared against
Phase 0 for both datasets and both model artifacts; all match. Whitespace checks passed.

Installed dependency versions are recorded in `reports/phase1_results.json`. Pip also warned about
missing dependencies of pre-existing, unrelated pyspark-client/pyspark-connect packages in the
environment. Spark was not added to this project's requirements or implementation. Do not interpret
this environment as a clean, fully locked dependency baseline. No coverage or ML metrics were measured.

## Verified metrics

- 59 passing pytest tests plus 5 passing unittest subtests, from `reports/phase1_tests.xml`.
- Seven positive-demand classification intervals, exercised at boundaries.
- One persisted registration for two concurrent equal-key submissions, asserted against SQLite.
- Six explicit application paths: `/`, `/health`, `/ready`, `/predict`, `/demand`, `/confirm`.
- Two original datasets and two original artifacts unchanged, verified by SHA-256 comparison.

## Outstanding issues and next phase

Credential rotation still requires the database owner's action. PostgreSQL integration and the
existing enum migration are documented but unexecuted. Legacy artifact compatibility with the
installed library versions is unverified; only trusted regenerated artifacts should be loaded.
Requirements are not locked. The service has no authentication, geographic identity or bounded
storage retention policy. Duplicate protection requires client retry keys. `/ready` checks model
components and connectivity, not full semantic validity of the training data.

Phase 2 should replace leakage-prone preprocessing with fitted pipelines, audit feature availability,
establish chronological partitions and persist complete model metadata. Demand target provenance
remains unresolved; it must not be relabelled verified market demand. No Phase 2 changes or model
retraining were performed. Proceed only after the user reviews and approves this phase report.
