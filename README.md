# Crop Balance System

FastAPI portfolio service for estimated crop requirements, yield estimates, and illustrative supply-demand comparisons. The requirement target has unverified provenance; registered farmer supply does not represent total market production.
Demand is measured in **million tonnes (MT)**, production in **tonnes**, and area in **hectares**.

## Local setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -c constraints-models.txt
python train_models.py --force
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
- `POST /demand`: forecast demand and total confirmed supply for the current year, crop, and season.
- `POST /confirm`: predict production and save a farmer record. Send an `Idempotency-Key` header for safe retries (see below).
- `GET /health` or `HEAD /health`: process liveness.
- `GET /ready` or `HEAD /ready`: database connectivity and loaded model readiness; returns 503 if unavailable.
- `GET /`: service description.

Example payload for `/predict` and `/confirm`:

```json
{"crop": "Rice", "season": "kharif", "area": 2.5}
```

`/demand` requires `crop` and `season`. All three POST endpoints accept an optional integer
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

For positive requirements, ratio = registered supply tonnes / 1,000,000 / requirement MT.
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
python -m pytest -q --junitxml=reports/phase2_tests.xml
```

Tests use isolated SQLite databases, mocked API predictions, and small explicitly synthetic pipeline fixtures. They never load the repository artifacts or connect to the remote database. The concurrency test uses a temporary SQLite file. An opt-in real-artifact check is available with `python scripts/smoke_pipelines.py` after local training.

## Machine learning methodology

Training fits complete scikit-learn pipelines on data through 2020, evaluates 2021-2022,
and reserves 2023-2024 for Phase 3. The saved models are not refitted on validation/test data.
Versioned artifacts include feature contracts, data checksums, partition counts, metrics and
library versions. Load only trusted artifacts; a checksum is not a security signature.
Legacy artifacts require `python train_models.py --force`; no legacy pickle is loaded for migration.

| Validation task | MAE | RMSE | R? |
|---|---:|---:|---:|
| Unverified requirement (million tonnes) | 2.633616 | 6.588136 | 0.700042 |
| Yield (tonnes/hectare) | 0.851190 | 2.472500 | 0.984181 |

These are chronological **validation** results, not final test or verified market accuracy.
Requirement WAPE is 50.64%; yield's pooled R? does not establish within-crop accuracy.
Baselines and algorithm comparison are Phase 3 work. See [ML methodology](docs/ML_PIPELINE.md),
[training evidence](reports/phase2_training.json), and [Phase 2 report](docs/PHASE_2_REPORT.md).
The three-field yield model cannot personalize predictions using soil/weather observations.

## Deployment

Install requirements, provide trained model files and `DATABASE_URL`, then run:

```sh
uvicorn app.main:app --host 0.0.0.0 --port 10000
```
