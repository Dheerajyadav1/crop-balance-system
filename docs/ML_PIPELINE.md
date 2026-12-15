# Phase 2 ML pipeline and feature contract

> Historical Phase 2 record. Phase 3 has now evaluated the reserved holdout and selected crop-median pipelines. See [current model comparison](MODEL_COMPARISON.md). Shared input/preprocessing rules below still apply; Phase 2 scores and RF artifacts are historical.

## Scope and provenance

Two Random Forest regressors remain. The demand-named API estimates `optimal_requirements`,
an **unverified requirement target**, not observed market demand. The source has no provenance
or target-generation code; its strong relationship to production remains a warning. The yield
CSV also lacks source documentation. Time-separated evaluation improves the procedure, but does
not establish that either dataset represents real-world forecasting conditions.

The original CSV files are unchanged. Original model artifacts are replaced by locally trained
version-2 pipelines; previous binaries remain in Git history. Legacy pickles are not loaded during
migration. The public POST payload and response fields remain compatible with Phase 1.

## Retained inputs

| Task | Input | Source | Available at inference | Transformation |
|---|---|---|---|---|
| Requirement | crop | `final_data.csv:crop` | Required API crop | Training-fitted one-hot encoding, no dropped category |
| Requirement | year | `final_data.csv:year` | Selected API year | Numeric passthrough |
| Yield | crop | `production_data.csv:crop` | Required API crop | Training-fitted one-hot encoding, no dropped category |
| Yield | season | `production_data.csv:season` | Required API season | Lowercase normalization; training-fitted one-hot encoding |
| Yield | year | `production_data.csv:year` | Selected API year | Numeric passthrough |

The full demand dataset contains 12 crops (13 encoded inputs including year). Yield contains 11
crops and 3 seasons (15 encoded inputs including year). The API still restricts requests to the
10 supported crop/season pairs shared by both tasks. Models can have a broader training vocabulary
than the application contract. Yield season is redundant with crop in the supplied dataset but is
retained to preserve the explicit request contract; it is not evidence of independent seasonal effects.

Both use `Pipeline(ColumnTransformer(...), RandomForestRegressor(...))`. Categories are learned
only from training rows. Unknown categories fail explicitly in both the wrapper and encoder.
Named columns guarantee feature ordering. Trees do not need scaling. The model wrapper, CLI and
API use the same fitted transform at prediction time; there is no inference-time fit.

All retained predictors are required and complete in the actual datasets. Missing year prevents
chronological assignment, so it is rejected rather than imputed. Missing/blank categorical values
are also rejected. There is no imputer to fit: inserting invented years or crop labels would be
misleading. Missing, negative or nonfinite targets are excluded within each partition and counted;
none were present in these supplied files. Exact full-record duplicates are removed per partition;
none were present. Repeated feature vectors are not deduplicated because they may describe distinct
observations with different yields/requirements. Numeric columns must be parseable.

## Removed inputs and rationale

| Prior input | Decision |
|---|---|
| Population growth, GDP, urbanization, inflation, export demand | Remove arbitrary year formulas/constants; no observed sources exist. |
| Demand crop-derived season indicators | Remove inferred labels; the demand CSV has no season field. |
| Demand temperature, rainfall, irrigation | Remove: current API supplies none of them; fixed fallback values did not match observed training rows. |
| Yield rainfall, temperature, rainy days | Remove: completed-season observations are not supplied as forecast-time inputs. |
| Yield soil pH, N/P/K, fertilizer, irrigation | Remove from this model version: potentially useful if measured/planned, but the API provides none and provenance is unknown. |
| Yield state | Not retained: the API and registered supply have no geographic scope. |
| Demand area, production, yield, fertilizer | Not included. Production is strongly associated with the unverified target and would be unavailable for a future outcome. |

The yield CSV has no production or area predictors, so no production/area identity is used to
predict yield. Proposed cultivation area remains outside the model: production = yield × area.
The old hard-coded environmental overrides were removed from the router. New farmer records store
irrigation as NULL (unknown), not an invented 60 percent. Existing database values are not rewritten.
The internal `predict_yield(..., custom_defaults=...)` now rejects nonempty environmental overrides
instead of silently ignoring them. Legacy scaler/encoder attributes are replaced by `pipeline`,
`metadata`, and `feature_cols`; external callers of internal model APIs must adopt this contract.

This deliberate reduction makes training match the current inference interface. Predictions are
coarse crop/year estimates, not personalized farm-level forecasts. Adding measured environmental
inputs later requires a documented source, request validation and a new evaluated model contract.

## Chronological validation

| Partition | Years | Requirement rows | Yield rows | Use |
|---|---|---:|---:|---|
| Training | 2000-2020 requirement; 2010-2020 yield | 41,892 | 73,401 | Fit encoder and regressor |
| Validation | 2021-2022 | 4,157 | 13,462 | Report diagnostic metrics |
| Reserved test | 2023-2024 | 3,951 | 13,137 | No fitting, tuning, predictions or metrics on held-out records in Phase 2 |

All records of a year stay together. Partition counts, year lists, per-crop counts and cleaning
counts are stored in metadata. Both tasks retain the prior tree counts (100/80), depth 10, minimum
split 5, seed 42, with one worker for deterministic local execution. No hyperparameter search was
performed. Phase 3 should select candidates using historical/time-aware validation and evaluate the
reserved test only after selection. Validation scores below are not final test scores.

The saved models are exactly those fitted through 2020, not refitted on validation/test rows.
Random Forest cannot extrapolate a continuous year trend beyond training coverage. API years
2025-2027 remain an unvalidated demonstration horizon. A chronological holdout is feasible from
year coverage, but unknown record provenance and population scope limit its real-world meaning.

## Measured Phase 2 validation results

| Task | MAE | RMSE | R² | WAPE |
|---|---:|---:|---:|---:|
| Requirement (million tonnes) | 2.633616 | 6.588136 | 0.700042 | 50.639835% |
| Yield (tonnes/hectare) | 0.851190 | 2.472500 | 0.984181 | 10.072704% |

Source: `reports/phase2_training.json`, produced by execution. The requirement error is substantial.
Yield's high pooled R² can be dominated by differences between crops (especially sugarcane);
it does not prove accurate within-crop predictions. Phase 3 must compare simple crop-based baselines
and inspect disaggregated errors. No improvement over legacy random-split scores is claimed, and
no algorithm winner has been selected.

## Artifacts and safe loading

Each `.pkl` contains the entire fitted sklearn pipeline and its metadata. Its matching JSON sidecar
records format/task, original-data SHA-256, input-frame checksum, feature vocabulary, hyperparameters,
partition details, validation metrics, timestamp, Python/library versions, artifact checksum and size.

Loading requires format 2, matching task/features, exact recorded sklearn/NumPy/pandas/joblib versions,
a matching artifact checksum, matching embedded/sidecar metadata and a fitted Pipeline. Missing legacy
sidecars are rejected before deserialization. These checks detect accidental mismatch, **not malicious
pickle content**. Only load artifacts from trusted sources. The bundled artifacts were generated locally
from the unchanged CSVs during this phase. Atomic per-file replacement avoids truncated artifacts;
a failure between artifact and sidecar writes fails closed on the next load. It is not an atomic
multi-model deployment; train offline and restart after both artifacts are ready.

`constraints-models.txt` records the exact ML library versions for the supplied artifacts. It is not
a complete application dependency lock. Models can be regenerated in a different compatible environment;
the resulting sidecars will record that environment instead. Python used here: 3.11.9.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-models.txt
.\.venv\Scripts\python.exe train_models.py --force
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase2_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py
```

`--force` regenerates from CSV without loading old binaries. Without it, existing versioned artifacts
are checked and reused; missing artifacts are trained. A changed data checksum requires `--force`.
Use `--output-dir` and `--report` to write an independent run without replacing serving artifacts.
Startup still never trains. The smoke script always overrides storage to in-memory SQLite and checks
only the locally trusted artifacts; it is not a throughput or latency benchmark.
