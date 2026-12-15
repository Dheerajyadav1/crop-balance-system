# Phase 2: ML pipeline improvement report

Completed on 2026-12-15 following Phase 2 approval. Phase 3 has not started.

## Phase summary

Replaced disconnected encoders/scalers and inference-time imputation with complete fitted
scikit-learn Pipelines for the existing Random Forest requirement and yield tasks. Preprocessing
fits historical training rows only, and uses the same named-column transformations at inference.
Removed invented economic inputs and unavailable environmental defaults. Added chronological
validation, metadata-backed artifact checks, reproducibility evidence and real-pipeline API tests.

The final 2023-2024 holdout is reserved: no fitting, tuning or predictions on those held-out records
were performed. The models served by the API are exactly those trained through 2020. No baseline,
XGBoost comparison or model-selection result is claimed; those belong to Phase 3.

## Files changed

| Files | Purpose |
|---|---|
| `app/models/pipeline.py` | Shared input validation, chronological partitions, training-only encoding, Random Forest pipelines, metrics and versioned persistence. |
| `app/models/demand_model.py`, `app/models/supply_model.py` | Thin task wrappers sharing the fitted-pipeline contract. |
| `app/routers/balance.py` | Raw feature inputs and pipeline readiness; remove fixed environmental overrides; store unknown irrigation as NULL. |
| `train_models.py` | Explicit training CLI with force, output-directory and report options; verify reload predictions and unchanged sources. |
| `app/persisted_models/demand.pkl`, `yield.pkl` | Newly trained complete pipelines replacing legacy binary artifacts. |
| `app/persisted_models/demand.json`, `yield.json` | Full metadata, input vocabulary, checksums, partitions, evaluation and package versions. |
| `constraints-models.txt` | Exact ML-library versions used by the supplied artifacts; not a full application lock. |
| `tests/test_api.py`, `tests/test_phase1.py` | Preserve Phase 1 behavioral tests while adapting mocks to the complete-pipeline interface. |
| `tests/test_pipeline.py` | Training leakage, input handling, artifact integrity, deterministic inference and actual pipeline/API integration tests. |
| `scripts/smoke_pipelines.py` | Opt-in verification of freshly generated artifacts with isolated SQLite and all supported crops. |
| `reports/phase2_training.json` | Executed chronological validation, timing, split and reload evidence. |
| `reports/phase2_tests.xml`, `phase2_results.json` | Test evidence and concise phase verification results. |
| `reports/phase2_reproducibility.json` | Independently repeated training reproduced validation scores and sample predictions. |
| `reports/phase2_api_smoke.json` | Actual artifact readiness, 10 crop scenarios, preview and confirmation-retry evidence. |
| `docs/ML_PIPELINE.md`, `README.md`, this report | Feature sources/availability, evaluation methodology, limits, migration and reproducibility instructions. |

No files were deleted. Both original datasets retain their Phase 0 SHA-256 values. Legacy binaries
remain recoverable from Git history; none were deserialized during replacement.

## Technical decisions and trade-offs

Requirement inputs are crop/year; yield inputs are crop/season/year. The current API cannot provide
measured soil, weather, nutrient or regional inputs, so training on those while using fixed defaults
at inference would preserve a mismatch. Economic variables were unsupported formulas/constants.
All feature decisions and sources are documented in `docs/ML_PIPELINE.md`.

The supplied data has complete retained inputs. Missing years or categories are rejected rather than
imputed; a missing year cannot be safely assigned to a chronological partition. Invalid targets and
full-record duplicates are excluded/countable per partition; zero such records were found in this run.
There is no imputer or scaler. A `ColumnTransformer` fits a non-dropping one-hot encoder only on training
rows and passes year through. Unknown categories fail explicitly. Tests mutate held-out labels and
categories and verify that predictions from the fitted training model do not change.

The prior Random Forest tree count, depth, minimum split and seed remain; one worker is used for
repeatable execution. No hyperparameter tuning was performed. Both pipelines use the same transformations
for training and inference; no model fitting occurs in API requests or application startup.

The API's supported crop/season pairs, request fields and response fields remain unchanged from Phase 1.
Internally, pipelines replace legacy scaler/encoder attributes. Nonempty environmental overrides to
`predict_yield` are now rejected. New confirmations store NULL irrigation because it was not supplied;
existing rows are not modified. Proposed area multiplies predicted yield after inference.

Model sidecars record data/input-frame hashes, training/evaluation years and counts, categorical vocabulary,
hyperparameters, validation metrics, training timestamp, Python/library versions and artifact hashes/sizes.
The loader rejects mismatched formats, features, package versions and checksums before deserialization,
then checks embedded metadata and fitted pipeline state. These are integrity/compatibility checks, not
proof that pickle files are safe; trusted provenance is still required. Atomic file replacement fails
closed on artifact/sidecar mismatch, but does not provide an atomic multi-model deployment.

## Verification

Commands executed:

```powershell
.\.venv\Scripts\python.exe train_models.py --force
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase2_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py
git diff --check
```

A second independent training run called `train_models_if_needed(force=True, output_dir=<temporary>,
report_path=<temporary report>)`. Both validation metric sets and saved/reloaded Rice sample predictions
matched exactly. `--output-dir`/`--report` allow the same independent run without replacing serving models.
Final generated artifacts also passed exact prediction matching after reload. SHA-256 checks verified
unchanged CSVs and matching artifact sidecars. Python source parsing and whitespace checks passed.

The final test run passed **81 tests plus 5 subtests**, with zero failures, in **12.23 seconds**. JUnit
reports 86 cases because it includes subtests. One upstream Starlette/httpx TestClient deprecation warning
remains. No dependencies were installed during Phase 2. Existing Phase 1 behavior, including concurrent
idempotent confirmations, continues to pass.

New tests cover disjoint periods, nonmutation, invalid partition keys/targets, duplicate handling,
unseen categories, held-out-data perturbations, full-pipeline persistence, exact column ordering,
no inference-time fitting, rejection of incompatible/corrupt artifacts before loading, and FastAPI
requests using pipelines fitted from explicitly synthetic test fixtures. Fixture scores are not reported
as project performance. The separate smoke run uses actual locally trained artifacts, verifies `/ready`,
all 10 supported crop scenarios, read-only previews and duplicate confirmation handling. Storage was
always isolated SQLite; no remote PostgreSQL access occurred.

## Verified metrics

| Measure | Requirement | Yield |
|---|---:|---:|
| Training rows | 41,892 | 73,401 |
| Validation rows (2021-2022) | 4,157 | 13,462 |
| Reserved test rows (2023-2024) | 3,951 | 13,137 |
| Raw / encoded input features | 2 / 13 | 3 / 15 |
| Validation MAE | 2.633616 million tonnes | 0.851190 tonnes/hectare |
| Validation RMSE | 6.588136 million tonnes | 2.472500 tonnes/hectare |
| Validation R² | 0.700042 | 0.984181 |
| Validation WAPE | 50.639835% | 10.072704% |
| Final recorded fit duration | 4.004460 seconds | 5.962720 seconds |
| Full validation-batch prediction duration | 0.049118 seconds | 0.095242 seconds |
| Compressed artifact size | 604,838 bytes | 303,670 bytes |

Sources: `reports/phase2_training.json` and artifact sidecars. Training duration measures pipeline fit;
validation duration measures one batch prediction call. Neither is an API latency benchmark. Timings
vary across runs. Smaller artifacts also reflect compression and fewer features; they are not evidence
of better predictive performance.

Requirement error remains substantial. Yield pooled R² may largely reflect crop differences and does
not establish within-crop accuracy. No comparison with legacy random-split scores or error-reduction claim
is valid here. The final test metrics remain null by design, not zero.

## Outstanding issues and next phase

Dataset provenance and requirement-target meaning remain unresolved. Inputs provide coarse estimates,
not personalized farm guidance. The API's 2025-2027 demo horizon is unvalidated; trees cannot extrapolate
year trends. Region/population scope is still incompatible with any claim of national market balance.
PostgreSQL integration remains untested. The constraints file pins ML libraries only, and the existing
upstream TestClient warning remains. Prior credential rotation and PostgreSQL enum migration instructions
still apply. Version-2 models require the recorded ML environment or explicit trusted retraining.

Phase 3 should compare an appropriate crop-based baseline, Random Forest and XGBoost using historical
selection data and lightweight time-aware tuning, then evaluate the untouched final holdout. Report
per-crop errors alongside pooled metrics, keep requirement provenance explicit, and avoid assuming XGBoost
wins. **Phase 3 has not started and requires user approval under the supplied enhancement plan.**
