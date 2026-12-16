# Crop Balance System

FastAPI portfolio service for estimated crop requirements, yield estimates, and illustrative supply-demand comparisons. The requirement target has unverified provenance; registered farmer supply does not represent total market production.
Demand is measured in **million tonnes (MT)**, production in **tonnes**, and area in **hectares**.


This repository implements the crop-balance backend contribution to the KisanMitra college project. It explores how proposed planting area changes a registered-supply comparison. Farmers need understandable planning information, but a registration database alone cannot establish market demand or regional shortages.

Implemented features include two persisted prediction pipelines, seven balance bands, read-only comparisons of up to ten alternatives, transactional confirmations with optional retry protection, readiness checks, and reproducible model/API benchmarks.

## Architecture and stack

```mermaid
flowchart TD
  CSV[Agricultural CSV datasets] --> Prep[Validation and chronological partitions]
  Prep --> Train[Offline model comparison and training]
  Train --> Artifacts[Pipeline artifacts and metadata]
  Client[API client or Swagger UI] --> API[FastAPI and Pydantic validation]
  Artifacts --> Models[Requirement and yield inference]
  API --> Models
  API --> DB[(SQLAlchemy: SQLite or PostgreSQL)]
  Models --> Engine[Shared scenario and balance calculations]
  DB -->|Grouped registered supply| Engine
  Engine --> Results[Prediction or ordered simulation response]
  API -->|Confirm transaction only| DB
```

Python, FastAPI, Pydantic, SQLAlchemy and Uvicorn serve the API. pandas/NumPy and scikit-learn handle data and pipelines; Random Forest and XGBoost are comparison candidates. Joblib persists trusted artifacts. pytest/coverage and HTTPX support verification. SQLite is locally tested; PostgreSQL is configurable but has not been remotely validated. See [architecture details](docs/ARCHITECTURE.md).

```text
app/
  data/                Original CSV datasets
  models/              Fitted pipelines, estimators, balance rules
  routers/             API contracts, storage and endpoint coordination
  services/            Shared scenario calculations
  persisted_models/    Selected artifacts and metadata
scripts/               Profiling, comparisons, smoke and HTTP benchmarks
tests/                 Isolated application tests
docs/                  Design, phase reports and interview preparation
reports/               Machine-readable evidence and figures
train_models.py        Explicit training/reuse command
```

## Data and preprocessing

| Dataset | Rows / columns | Years | Categories |
|---|---:|---|---|
| `final_data.csv` | 50,000 / 10 | 2000-2024 | 12 crops; no season or region |
| `production_data.csv` | 100,000 / 14 | 2010-2024 | 11 crops, 3 seasons, 20 state labels |

All 150,000 rows remain usable under implemented checks: no exact duplicates, missing values or invalid targets were removed. These checks do not establish agronomic validity. There are 13 distinct crop labels across files and 10 shared API crops. Dataset authorship, collection method, licensing and target provenance remain unverified. State labels are dataset coverage, not validated geographical service coverage. The requirement target is highly correlated with production and must not be described as observed market demand. See [dataset audit](docs/PROJECT_AUDIT.md) and [full profile](reports/dataset_profile.json).

Preprocessing validates required predictors, splits by year, removes exact duplicate records and invalid targets within each partition, and fits one-hot encoding on training data only. No imputation or scaling is needed by the implemented estimators. Requirement inputs are crop/year; yield inputs are crop/season/year. Missing required predictors and unknown categories are rejected. Environmental columns are excluded because the API does not collect them. Complete fitted pipelines prevent separate training/serving encodings.

## Local setup

Verified environment: Python 3.11.9 on Windows. Use Python 3.11 and the model constraints below; other versions have not been validated.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -c constraints-models.txt
python train_models.py
uvicorn app.main:app --reload
```

On macOS/Linux, activate with `source .venv/bin/activate`.
Open http://127.0.0.1:8000/docs for interactive API documentation.
Training uses `app/data/final_data.csv` and `app/data/production_data.csv`.
Train models explicitly before serving. Startup only loads existing trusted artifacts; it never trains, on any platform. Missing or incompatible models leave `/ready` unavailable with actionable endpoint errors. Joblib files must come from a trusted source.

## Database configuration

Local development defaults to SQLite (`crop_balance.db`). For PostgreSQL, set
`DATABASE_URL` in the process environment before starting the application:

```powershell
$env:DATABASE_URL = "postgresql+psycopg2://USER:PASSWORD@HOST/DATABASE?sslmode=require"
```

Tables are created during application startup. Credentials must not be committed.
Any credentials previously committed to repository history must be rotated.
A `.env` file is not automatically loaded.

## Endpoints

- `POST /predict`: preview balance including the proposed area; does not save a record.
- `POST /simulate`: compare 1-10 independent crop/season alternatives using the same available area; read-only and unranked.
- `POST /demand`: forecast demand and total confirmed supply for the current year, crop, and season.
- `POST /confirm`: predict production and save a farmer record. Send an `Idempotency-Key` header for safe retries (see below).
- `GET /health` or `HEAD /health`: process liveness.
- `GET /ready` or `HEAD /ready`: database connectivity and loaded model readiness; returns 503 if unavailable.
- `GET /`: service description.

Example payload for `/predict` and `/confirm`:

```json
{"crop": "Rice", "season": "kharif", "area": 2.5}
```

`/demand` requires `crop` and `season`. All POST endpoints accept an optional integer
`year` (2010-2027); omission uses the current server year, rejected if outside this range.
2010-2024 is historical coverage shared by the datasets; 2025-2027 is a deliberately limited
**unvalidated demonstration horizon**, not an accuracy guarantee. Forecast validation is future work.

| Season | Supported crops |
|---|---|
| kharif | Cotton, Groundnut, Maize, Rice, Soybean |
| rabi | Barley, Mustard, Pulses, Wheat |
| annual | Sugarcane |

Names are case-sensitive; surrounding whitespace is stripped. Zaid, Bajra, Potato, and Millets
are rejected because no compatible pair exists across both datasets. This intentionally tightens
validation of previously accepted but incorrectly encoded requests. Annual is newly supported.
Area must be finite and positive; overflow in estimated production is rejected. Legacy `production`
is accepted as finite/nonnegative for compatibility, but estimated yield determines stored production.
Invalid requests return 422, conflicting retry keys 409, and unavailable models/storage or invalid
model output 503. Existing response fields remain; balance results add ratio and classification.
Both models now use complete fitted preprocessing pipelines: requirement uses crop/year; yield uses crop/season/year. No synthetic economic or fixed environmental inputs are used. New records store unknown irrigation as NULL.

## Multi-crop what-if simulation

`POST /simulate` compares independent alternatives. Every candidate uses the full `area` in hectares;
this is not a land-allocation plan. Each candidate supplies its season, making cross-season comparisons
explicit. For example:

```json
{
  "area": 10,
  "year": 2026,
  "scenarios": [
    {"crop": "Wheat", "season": "rabi"},
    {"crop": "Maize", "season": "kharif"},
    {"crop": "Rice", "season": "kharif"}
  ]
}
```

For this request with empty isolated storage, the executed example returns estimated production of 32.00 T for Wheat, 30.00 T for Maize and 34.90 T for Rice. The [full request/response evidence](reports/phase4_api_smoke.json) and [response field reference](docs/SCENARIO_SIMULATION.md) provide the complete result.

Results preserve input order and include yield, proposed production, estimated requirement, registered
supply, projected total, ratio, classification, recommendation, urgency and explanation. The response
states the supply scope and model limitations. No profitability ranking is made. Duplicate scenarios,
invalid crop/season pairs and unsupported environment/region fields return 422. No records are saved,
including when a later scenario fails. All registered totals are fetched in one grouped query.

See [the simulation contract and worked example](docs/SCENARIO_SIMULATION.md) and
[Phase 4 report](docs/PHASE_4_REPORT.md). `/docs` includes request and response schemas.

## Safe confirmation retries

```sh
curl -X POST http://127.0.0.1:8000/confirm -H "Content-Type: application/json" -H "Idempotency-Key: registration-unique-id" -d '{"crop":"Rice","season":"kharif","area":2.5,"year":2026}'
```

Use a unique, opaque key for each intended registration and reuse it for retries. The same key and
normalized request return the original response without adding supply. The same key with different
inputs returns 409. A unique database constraint handles concurrent retries; failed transactions
roll back both records. Keys are global to this demonstration service, stored as SHA-256 hashes,
and retained indefinitely. This is not authentication. Use unpredictable keys and explicit years
for retries spanning a year boundary. Different keys represent distinct registrations even when
payloads match. Omitting the optional header preserves legacy behavior: every call creates a record.
Clients must supply keys to receive duplicate protection.

## Existing PostgreSQL databases

Startup creates the new `confirmation_requests` table but does not change existing enum types.
For a database created by the original app, an authorized database owner must add the new label
before using annual crops (verify the type/schema name in your installation):

```sql
ALTER TYPE seasonenum ADD VALUE IF NOT EXISTS 'annual';
```

Commit that migration before serving annual requests. No remote migration is run automatically.
Fresh PostgreSQL databases and SQLite databases receive the supported schema at startup.
Rotate any previously exposed password in your database provider, update `DATABASE_URL` in your
hosting environment, restart, and revoke the old credential. Removing source text does not revoke
credentials in Git history. This application does not rotate credentials or rewrite history.

## Balance rules and limits

For positive requirements, ratio = total supply tonnes / 1,000,000 / requirement MT. Prediction/simulation total includes the proposed production; demand-only totals include confirmed records only.
The seven bands preserve the prior boundaries:

| Ratio | Classification | Action / urgency |
|---|---|---|
| < 0.70 | severe_shortage | Increase / High |
| [0.70, 0.85) | shortage | Increase / Medium |
| [0.85, 0.95) | slightly_below | Maintain / Low |
| [0.95, 1.05] | balanced | Maintain / Low |
| (1.05, 1.20] | slightly_above | Maintain / Low |
| (1.20, 1.50) | surplus | Reduce / Medium |
| >= 1.50 | large_surplus | Reduce / High |

Zero requirement has a null ratio: zero supply maintains; positive supply recommends review/reduction.
Negative or nonfinite values are rejected. No financial incentive or profitability claims are made.
These are illustrative registered-supply comparisons with unverified demand/population scope.
There is no region field or authentication; this remains a college demonstration, not a public
production registration service. See [the audit](docs/PROJECT_AUDIT.md) and
[Phase 1 report](docs/PHASE_1_REPORT.md) for evidence and remaining limitations.

## Tests

```powershell
pip install -r requirements-dev.txt -c constraints-models.txt
python -m pytest --cov=app --cov-branch --cov-report=xml:reports/coverage.xml --cov-report=json:reports/coverage.json --junitxml=reports/phase5_tests.xml -q
```

Tests use isolated SQLite databases, mocked API predictions, and small explicitly synthetic pipeline fixtures. They never load the repository artifacts or connect to the remote database. The concurrency test uses a temporary SQLite file. An opt-in real-artifact check, including simulation, is available with `python scripts/smoke_pipelines.py --report reports/phase4_api_smoke.json` after local training.

## Measured software quality and API performance

The Phase 5 suite passes **128 tests plus 5 subtests**. Application statement coverage is **95.64%**,
branch coverage **87.84%**, and combined coverage **94.04%**. The unused preprocessing helper is included;
there are no application omissions. An 80% combined threshold is configured. Coverage does not measure
model accuracy or include third-party estimator internals.

Run the isolated local HTTP benchmark:

```powershell
python scripts/benchmark_api.py --requests 100 --concurrency 1 4 8 --warmup 5
```

It starts its own loopback server with temporary SQLite storage and selected model artifacts, then
stops the owned server and removes temporary data. It never uses the configured remote database.
On Windows, the process must be allowed to stop its own server process tree. Workloads compare
single-crop prediction with 1/3/10-crop simulation; reports include errors, throughput, mean/P50/P95/P99
latency, hardware and payloads. These are local diagnostics, not production capacity claims.

The recorded run completed 1,200 measured requests with zero failures. At concurrency 1, `/predict` achieved 47.80 requests/s with 25.63 ms P95; ten-alternative simulation achieved 8.22 requests/s with 154.71 ms P95. Each case contains only 100 requests on one local Windows machine, one worker and temporary SQLite.

See [testing and benchmark methods](docs/TESTING_AND_BENCHMARKING.md),
[Phase 5 results](docs/PHASE_5_REPORT.md), [coverage evidence](reports/coverage.xml),
and [executed API benchmark](reports/api_benchmark.json).

## Machine learning methodology

Complete fitted pipelines use only inference-available inputs. Phase 3 compared historical crop
medians, Random Forest and XGBoost using two forward-validation folds, then froze selection before
evaluating 2023-2024. **Historical crop medians were selected for both tasks.** Tree models remain
implemented and reproducibly benchmarked; the evidence did not justify their extra complexity.
All compared/serving models train through 2020 only, with no final-test fitting or tuning.

| Selected model task | Test MAE | Test RMSE | Test R^2 |
|---|---:|---:|---:|
| Unverified requirement (million tonnes) | 2.619498 | 6.587069 | 0.677819 |
| Yield (tonnes/hectare) | 0.843105 | 2.468644 | 0.984138 |

Requirement test WAPE is 51.51%. High pooled yield R^2 does not establish individual-farm accuracy:
within-crop R^2 is negative for the selected models. Predictions are historical crop-level constants;
year still scopes stored supply but does not change the selected model's prediction. No verified market
accuracy or improvement over legacy random-split scores is claimed.

Run the full comparison with `python scripts/benchmark_models.py`. Run ordinary selected-model
retraining with `python train_models.py --force`; it follows the frozen selection recipe and does not
re-evaluate the test. Model metadata includes source hashes, features, versions and evaluation evidence.
Load only trusted artifacts; checksums are not security signatures.

See [model comparison and figures](docs/MODEL_COMPARISON.md), [full metrics](reports/model_metrics.json),
[comparison CSV](reports/model_comparison.csv), and [Phase 3 report](docs/PHASE_3_REPORT.md).
The [Phase 2 methodology](docs/ML_PIPELINE.md) remains available as a historical record.

## Evidence and next steps

[Verified metrics and three resume bullets](docs/RESUME_METRICS.md) trace claims to saved reports and code. [Interview guide](docs/INTERVIEW_GUIDE.md) covers design decisions and limitations. [Phase 6 report](docs/PHASE_6_REPORT.md) records final documentation checks.

Future work: establish licensed, traceable datasets and comparable demand/supply populations; collect region and farm-level predictors; validate future years and within-crop accuracy; add authentication and user-scoped retry keys; introduce migrations, deployment monitoring and PostgreSQL integration/load tests. These are proposed improvements, not implemented capabilities.

## Deployment

Install requirements, provide trained model files and `DATABASE_URL`, then run:

```sh
uvicorn app.main:app --host 0.0.0.0 --port 10000
```
