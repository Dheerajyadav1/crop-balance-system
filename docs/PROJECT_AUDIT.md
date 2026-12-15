# Phase 0: Repository audit and baseline assessment

Audit date: 2026-12-15. Baseline: `cd094d48d363797e5b44c8d591bb022d4971bdd7`, branch `main`.
The working tree was clean at the start. Earlier reliability changes are already in that commit.
This phase changes no application code, datasets, model artifacts, or database records.

## Summary and architecture

This is an individual KisanMitra portfolio backend with two Random Forest regression tasks.
`train_models.py` reads two CSVs, prepares features, trains models if artifacts are missing,
and otherwise deserializes existing artifacts. Demand uses 100 trees; yield uses 80 trees;
both use depth 10, minimum split 5 and seed 42. Both use a random 80/20 split after fitting
preprocessing to the entire dataset. Those legacy scores would not be valid chronological
forecast evaluations even if execution were available.

`app/main.py` creates FastAPI and a startup lifespan. Outside Render it checks/trains models;
then `initialize_resources` creates tables and loads artifacts. `balance.py` combines routing,
SQLAlchemy storage, model instances and feature defaults. Storage defaults to SQLite and
supports PostgreSQL through `DATABASE_URL`. Farmer fields: id, year, area, production,
yield_per_ha, irrigation, crop and season. There is no geographic or registration identity.

```mermaid
flowchart LR
  CSV[Two CSV datasets] --> Train[Feature preparation and Random Forest training]
  Train --> Artifacts[Joblib artifacts]
  Artifacts --> API[FastAPI demand and yield inference]
  DB[(SQLite or PostgreSQL farmer records)] --> API
  API --> Balance[Supply-demand recommendations]
  API -->|confirm writes| DB
```

Five explicit application paths exist: GET `/`, GET/HEAD `/health`, POST `/demand`,
POST `/predict`, and POST `/confirm`. Framework documentation routes are excluded.
Predict previews production without writing; confirm inserts a new record on every request.
Aggregation is already scoped by crop, season and current server year. No `/simulate` exists.
Demand is labelled million tonnes, yield tonnes/hectare, and registered supply tonnes.

## Inspection scope

Reviewed all tracked Python files, README, requirements, dev requirements, ignore rules,
tests, repository inventory and commit subjects; read every row of both CSVs. Model binaries
were hashed and sized only, not deserialized. Data history lists `963639e` (initial commit)
and `a3c6290` (some major changes); no maintained source citation, data dictionary or
`optimal_requirements` generation code was found. Remote database access was not attempted.
The GitHub remote is `https://github.com/Dheerajyadav1/crop-balance-system.git`.

## Dataset evidence

| Dataset | Rows | Columns | Bytes | Years | Crops | Seasons | Regions |
|---|---:|---:|---:|---|---:|---|---|
| final_data.csv | 50,000 | 10 | 3,142,701 | 2000-2024 | 12 | Not recorded | Not recorded |
| production_data.csv | 100,000 | 14 | 19,766,076 | 2010-2024 | 11 | Annual, Kharif, Rabi | 20 states |

Both have zero exact duplicates, zero detected missing cells, and zero violations of the
implemented numerical range screens. This is not proof of agronomic validity. There are
150,000 raw records and 13 distinct crop labels across both files; only 10 labels overlap.
Demand-only labels: Bajra and Potato. Yield-only label: Millets. Mapping these labels without
source evidence would be unsafe. Zaid is accepted by the API but absent from yield data;
Annual is present in yield data but rejected by the API.

Demand target `optimal_requirements`: min 0.0042, median 0.94115, max 88.308, mean
5.178955542 (units interpreted as million tonnes by code, not independently verified).
Yield target: min 0.87, median 2.29, max 84.31, mean 8.46243 tonnes/hectare.
The full report records inferred types, distributions, IQR flags, categories and counts,
per-column missingness, full numerical correlation matrices, validity screens and SHA-256 hashes.
Pooled outliers should be inspected by crop: high sugarcane yield can be legitimate.

The requirement-to-production ratio ranges from 1.048387 to 1.154930, with median
1.100044; Pearson correlation is 0.9995945444. This is consistent with a derived target,
but does not establish how it was generated. Treat it as an **unverified requirement target**,
not observed market demand. Dataset authorship, source, geographic scope, sampling method,
license and generation process remain unknown. Do not claim national forecasts.

The yield CSV contains neither production nor cultivated area as predictors: the specific
production/area algebraic leakage suspected in the plan is absent. Other leakage exists
because preprocessing is fitted before splitting. Yield environmental variables have very
small pooled linear correlations with the target; this alone does not prove irrelevance or
synthetic origin. Demand engineered economic variables are arbitrary year formulas/constants,
not independently observed economic data. Demand seasons are inferred from crop names.

## Findings by priority

| Priority | Finding and evidence | Recommended action |
|---|---|---|
| Critical | A database credential was previously committed; current maintained source removes it, but rotation is unverified. | Owner rotates credential; never reproduce it or rewrite history automatically. |
| High | Registered farmer supply has no defined geographic/population scope; demand target scope is unknown. | Label scenario comparisons as illustrative until compatible scopes are established. |
| High | Preprocessors fit all rows before random splitting in both model modules. | Split chronologically before fitting pipelines; reserve latest periods. |
| High | Demand imputer is not saved; inference fits a fresh imputer on one row. | Persist complete fitted preprocessing and model pipeline. |
| High | Unsupported yield crops/seasons silently become the dropped reference category; demand validation cannot catch mismatched vocabularies. | Validate shared supported crop/season combinations explicitly. |
| High | Zero demand forces ratio zero, producing Increase Cultivation even with positive supply (reproduced). Negative/nonfinite model outputs are not validated in balance logic. | Define explicit edge-case behavior and test boundaries. |
| High | `generate_recommendations` reads an omitted incentive key and compares action strings that do not match emitted values (KeyError reproduced). | Restore a consistent internal result contract. |
| High | Repeated `/confirm` calls inflate registered supply; no idempotency or unique registration identity. | Add a simple request key backed by a database uniqueness constraint. |
| High | Model validity/readiness is inferred from partial fields, startup catches load exceptions, and health always returns ok. | Separate liveness/readiness, explicit training, actionable load failures. |
| Medium | API uses current server year (now beyond training coverage) with no forecast horizon validation. | Explicit supported year policy and forecast-year input. |
| Medium | Environmental inference defaults are fixed, economic features unsupported, state discarded. | Document feature sources and availability; remove unsupported features. |
| Medium | No authentication or identity on registration; database failure responses are uncontrolled. | Document demo limitations; define safe error handling before public use. |
| Medium | Artifacts have no data checksum, library version or evaluation metadata; Joblib is executable serialization. | Generate trusted artifacts with metadata; load only trusted artifacts. |
| Medium | Four unittest methods cover mocked API behavior but no lifecycle, actual models, balance edges, coverage or benchmarks. | Extend meaningful tests and use isolated storage. |
| Medium | Dependencies are unpinned; several are unused by maintained code (imbalanced-learn, python-multipart). | Establish tested dependency versions and remove unjustified packages. |
| Low | `app/__init.py__` is misnamed; namespace imports work but it is not a normal package marker. | Rename deliberately during implementation. |
| Low | Unused preprocessing wrapper, imports, sys.path mutation, incentive computation and misleading predict/save comments. | Remove dead code after regression tests. |
| Low | README still describes unverified requirements as demand and omits root endpoint; no data provenance/evaluation limitations. | Correct terminology and document evidence. |

### Existing thresholds

The implementation has four message branches and seven numerical intervals when urgency
and the two disconnected GOOD intervals are counted. It does not expose seven named classes.
Preserve boundaries initially and make the distinction explicit:

| Ratio (supply tonnes / 1,000,000 / demand MT) | Action | Urgency/message |
|---|---|---|
| less than 0.70 | Increase Cultivation | High / UNDERSUPPLY |
| 0.70 to less than 0.85 | Increase Cultivation | Medium / UNDERSUPPLY |
| 0.85 to less than 0.95 | Maintain Current | Low / GOOD |
| 0.95 through 1.05 | Maintain Current | Low / BALANCED |
| above 1.05 through 1.20 | Maintain Current | Low / GOOD |
| above 1.20 to less than 1.50 | Change/Reduce Cultivation | Medium / OVERSUPPLY |
| 1.50 and above | Change/Reduce Cultivation | High / OVERSUPPLY |

Negative supply and nonpositive demand require separate handling, not ordinary bands.

## Baseline execution and verification

Commands executed:

```powershell
python scripts/profile_datasets.py
python scripts/audit_baseline.py
git diff --check
```

The profiling script reads all rows with CSV and NumPy without changing sources.
Baseline probes run separate `python -I` processes with SQLite-only configuration and
Render mode; no application startup, remote database, installation or pickle loading occurs.
This isolates imports/configuration but is not a fully provisioned virtual environment.

- Nine application/training/test Python files parsed successfully with AST.
- Training preflight failed: `ModuleNotFoundError: No module named 'pandas'`.
- Prediction preflight and test discovery failed: `ModuleNotFoundError: No module named 'fastapi'`.
- Scikit-learn and SQLAlchemy are also absent. Four actual test methods therefore did not run;
  the loader reports one failed import, not one executed application test.
- Direct balance checks executed successfully and reproduced the two logic bugs above.
- Demand artifact: 6,803,770 bytes; yield artifact: 5,034,913 bytes. Hashes are in the baseline report.
- No MAE, RMSE, R2, training time, inference latency, coverage or throughput is established.
  JSON metrics are null, not zero. Probe durations are not ML performance measurements.
- Runtime API behavior, PostgreSQL integration and artifact compatibility remain unverified.

## Deliverables and technical decisions

Created `scripts/profile_datasets.py` (reproducible full-file profiling),
`scripts/audit_baseline.py` (safe dependency and baseline probes),
`reports/dataset_profile.json` (measured dataset evidence),
`reports/baseline_metrics.json` (execution results and explicit missing metrics), and this report.
No application file was modified or deleted. No dependencies were installed. Existing
NumPy was enough to profile data; training was stopped at failed preflight rather than loading
untrusted artifacts. No external provenance claim was made from an unrelated online dataset.

## Next phase and review gate

Phase 1 proposal: idempotent confirmation, compatible crop/season/year validation, explicit
zero/invalid-demand behavior, repair recommendation contracts, predictable startup/readiness,
sanitized configuration example and safe database errors. Provision a local environment with
required dependencies and run isolated integration tests before calling these fixes verified.
Later phases should establish source provenance, chronological splits and inference-available
features before benchmarking or adding multi-crop simulation. Dataset year coverage permits
candidate train-through-2020, validation-2021/2022, test-2023/2024 partitions; suitability and
per-crop coverage still require review. These partitions have not been implemented or evaluated.

**Phase 1 is not started.** The supplied plan explicitly requires audit review and approval.
The latest chat instruction authorizes meaningful milestone commits and pushes; it supersedes
the plan's no-push instruction for completed audit deliverables. It does not remove the phase gate.
