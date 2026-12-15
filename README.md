# Crop Balance System

FastAPI service for crop demand forecasts, yield estimates, and supply-demand balance recommendations.
Demand is measured in **million tonnes (MT)**, production in **tonnes**, and area in **hectares**.

## Local setup

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_models.py
uvicorn app.main:app --reload
```

On macOS/Linux, activate with `source .venv/bin/activate`.
Open http://127.0.0.1:8000/docs for interactive API documentation.
Training uses `app/data/final_data.csv` and `app/data/production_data.csv`.
Local startup trains missing models before loading them. On Render (`RENDER=true`),
train models beforehand; startup only loads persisted models.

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
- `POST /confirm`: predict production and save a farmer record. Each call creates a new record.
- `GET /health` or `HEAD /health`: process liveness (not model/database readiness).

Example payload for `/predict` and `/confirm`:

```json
{"crop": "Rice", "season": "kharif", "area": 2.5}
```

`/demand` requires only `crop` and `season`. Seasons: `kharif`, `rabi`, `zaid`.
Crop names must match the demand model training labels (for example `Rice`).
Area must be finite and positive. Invalid input or unsupported crops return 422;
unavailable models return 503. Demand features use the same defaults across routes
and the same derived-feature formulas as training.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Tests use an isolated in-memory SQLite database and stubbed model predictions.

## Deployment

Install requirements, provide trained model files and `DATABASE_URL`, then run:

```sh
uvicorn app.main:app --host 0.0.0.0 --port 10000
```
