# Read-only crop scenario simulation

## Request contract

`POST /simulate` accepts:

- `area`: finite positive hectares, used in full by **each independent alternative**.
- `year`: optional strict integer, 2010-2027. Omission uses the current server year once per request; rejected when outside the supported range.
- `scenarios`: 1-10 unique `{crop, season}` objects, in the desired output order.

Only the same crop/season pairs as `/predict` are allowed. Wheat/Rabi and Rice/Kharif represent different growing-period alternatives. This does not imply that all candidates suit the same season, location or farm. Area is not allocated among candidates. There is no profitability ranking, optimization or combined production total across alternatives.

Example body for `/docs` or an HTTP client:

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

Environment, geography, candidate-level area/year and other unknown fields are rejected on this new endpoint rather than ignored. Existing POST contracts are unchanged. Duplicate scenarios, including duplicates after crop whitespace trimming, return 422. An invalid candidate rejects the whole request before inference. There is no partial success response: model/storage failures return 503 without saving anything.

## Response contract

The envelope contains resolved `year`, `area_hectares`, `comparison_mode: independent_alternatives`, `ranked: false`, `supply_scope`, `limitations`, and the ordered `scenarios` list.

| Field | Meaning / units |
|---|---|
| `crop`, `season`, `year` | Candidate and registered-supply aggregation scope. |
| `area_hectares` | Full proposed area for this alternative. |
| `predicted_yield_T_per_ha` | Model-estimated tonnes per hectare. |
| `estimated_production_T` | Yield multiplied by area, in tonnes. |
| `requirement_forecast_MT` | Unverified target in million tonnes; not observed market demand. |
| `existing_registered_supply_T` | Stored farmer production for this crop/season/year only. |
| `projected_total_supply_T` | Existing registered supply plus proposed production. |
| `supply_demand_ratio` | Projected tonnes / 1,000,000 / requirement; null when requirement is zero. |
| `surplus_deficit_MT` | Projected tonnes / 1,000,000 minus requirement. |
| `classification` | Existing seven-band rule, or an explicit zero-requirement classification. |
| `recommendation`, `urgency`, `explanation` | Existing illustrative balance decision and explanation. |

Calculation fields retain floating-point precision. Clients may round for display, but should not recompute ratios from rounded demand values. `/predict` retains its rounded legacy balance fields; both routes use the same unrounded calculation and classification. Zero demand does not produce infinity; overflow and invalid model estimates return 503.

## Worked example from the selected artifacts

The example was executed against Phase 3 models with empty isolated SQLite storage. These are **model outputs**, not measured harvests or validated future outcomes:

| Candidate | Yield (T/ha) | Proposed production (T) | Registered supply (T) | Requirement target (MT) |
|---|---:|---:|---:|---:|
| Wheat / Rabi | 3.20 | 32.00 | 0 | 2.26715 |
| Maize / Kharif | 3.00 | 30.00 | 0 | 2.80630 |
| Rice / Kharif | 3.49 | 34.90 | 0 | 4.80970 |

All three produce the illustrative `severe_shortage` classification because the empty demo registry is tiny relative to the requirement target. **This does not establish a real market shortage.** Population/geographic scopes are unverified, and registered supply is not total regional or national production. Selected models use historical crop medians: year changes stored-supply scope but not the predicted crop median. They do not personalize estimates using location, weather or soil.

The full executed request/response is in `reports/phase4_api_smoke.json` under `simulation_example`. Floating-point values such as 34.900000000000006 remain in JSON; the table is rounded for display.

## Read-only design

`existing_supplies` performs one parameterized grouped SELECT for all requested crop/season pairs and the resolved year. This gives alternatives the same statement-level view of registered totals. Different-year/season rows are excluded; absent groups become zero. Results do not accumulate each other's proposed production. Concurrent confirmations after the query can change a later request's totals.

`app/services/scenarios.py` is a pure calculator without storage access. Both `/predict` and `/simulate` use it through the same helper, calling existing model inference and the existing balance system. Simulation never calls confirmation, adds a record, commits or trains. Startup may create missing tables as before; the read-only guarantee applies to the request, not initialization of an empty application database.

```mermaid
flowchart LR
  Request[Area, year, ordered crop/season alternatives] --> Validate[Shared validation]
  Validate --> Query[One grouped supply SELECT]
  Query --> Models[Existing requirement and yield pipelines]
  Models --> Calculation[Shared scenario and balance calculations]
  Calculation --> Response[Ordered results with scope and limitations]
```

## Verify locally

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase4_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py --report reports/phase4_api_smoke.json
```

Tests enforce SELECT-only SQL and forbid commits during simulation, compare full table snapshots, check one query for multiple candidates, verify `/predict` agreement, and cover invalid input, model failure, zero requirement, overflow and OpenAPI schemas. The optional smoke run uses trusted local artifacts and isolated SQLite, never a remote database.
