# Phase 3: Model comparison and evaluation report

Completed on 2026-12-15 following approval to start Phase 3. Phase 4 has not started.

## Phase summary

Implemented and executed a reproducible comparison of historical crop medians, Random Forest and
XGBoost for both estimated requirement and yield. Used identical chronological partitions, fitted
preprocessors within each training fold, and froze selection before evaluating the final holdout.
Generated eight evaluation figures, complete per-crop/year metrics, performance/size measurements,
selected serving artifacts, and automated tests. The result supports the simple baseline for both
current tasks; the advanced algorithms remain available for reproducible comparison.

## Files changed

| Files | Purpose |
|---|---|
| `app/models/baseline.py` | Scikit-learn-compatible historical crop-median estimator. |
| `app/models/pipeline.py` | Configurable baseline/RF/XGBoost pipelines; algorithm-aware metadata and library-version checks. |
| `scripts/benchmark_models.py` | Two-fold chronological tuning, pre-test selection freeze, six test comparisons, per-crop/year errors, latency/size measurements and plots. |
| `train_models.py` | Rebuild the frozen selected configuration; refuse stale data recipes; preserve historical phase reports. |
| `scripts/smoke_pipelines.py` | Configurable report destination for real-artifact API checks. |
| `app/persisted_models/demand.pkl`, `yield.pkl`, corresponding JSON files | Selected crop-median pipelines with test metrics, source hashes and selection evidence. |
| `requirements.txt`, `requirements-dev.txt`, `constraints-models.txt` | XGBoost 3.2.0 for algorithm comparison; Matplotlib 3.11.2 for figures; recorded versions for reproducibility. |
| `tests/test_benchmark_models.py` | Baseline fitting, future-data exclusion, fold weighting, tie policy, and persistence of all three algorithm families. |
| `reports/model_selection.json` | Frozen candidates, scores, partitions, chosen configurations, timestamp and decision policy. |
| `reports/model_metrics.json`, `model_comparison.csv` | Full-precision test/validation metrics, hyperparameters, timings, sizes, environment and baseline-relative errors. |
| `reports/figures/` | Eight PNGs: metric comparisons, actual/predicted, residuals/year performance and model-specific feature importance. |
| `reports/phase3_tests.xml`, `phase3_results.json` | Test and integrity evidence. |
| `reports/phase3_api_smoke.json`, `phase3_retrain_check.json` | Actual selected-model API behavior and selected-recipe retraining evidence. |
| `docs/MODEL_COMPARISON.md`, this report, `README.md`, `docs/ML_PIPELINE.md` | Current findings, reproduction steps, limitations and clear historical labeling of Phase 2 results. |

No files were deleted. Original datasets are unchanged, verified against Phase 0 SHA-256 hashes.
No API payload/response or database schema changes were introduced.

## Technical decisions

The baseline uses each historical crop's median target because MAE is the primary loss. It does not
infer weather, economics or trends. The common fitted encoder retains crop categories; year/season
remain accepted inputs, but the selected baseline does not use them after grouping by crop.

Each task compares five configurations: one baseline, RF depths 10 and 4, XGBoost depth 3/150 trees
and depth 5/200 trees. RF retains 100 requirement trees / 80 yield trees. XGBoost uses learning rate
0.05, histogram trees and squared-error objective. All stochastic estimators use seed 42 and one worker.
The intentionally small search avoids excessive tuning; a median baseline is not an extra unapproved
algorithm but the explicitly requested statistical comparator.

Two expanding chronological folds train through 2018 then 2020 and validate 2019-2020 then 2021-2022.
Scores are validation-row-weighted MAE. Within each family, select its lowest score. Among families
within 1% of the best score, prefer baseline, then RF, then XGBoost. This policy was declared before
execution. The selection JSON is written for both tasks before any final-test predictions; its hash
is embedded in reports and selected artifacts. Test scores do not change model selection.

All three family finalists are then fitted through 2020 and tested on identical 2023-2024 rows. There
are 20 tuning fits plus six finalist fits per complete benchmark run. There is no fitting on test rows,
test-based early stopping, or tuning after test results. The benchmark was repeated after metadata and
plot-cache handling were finalized, with the same candidates and policy; reported scores reproduced.

Historical medians win CV MAE outright for both tasks, not just through the 1% tie rule. They are far
smaller than the tree artifacts. Warm prediction timings are comparable at millisecond scale, with
variation between runs; they are not used to claim statistically significant speed advantages. RF and
XGBoost remain implemented instead of being removed. `train_models.py --force` respects the frozen
selection recipe and does not reset deployed models to RF or re-evaluate the final test.

## Verification

Commands executed:

```powershell
.\.venv\Scripts\python.exe -m pip install xgboost matplotlib -c constraints-models.txt
.\.venv\Scripts\python.exe scripts/benchmark_models.py
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase3_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py --report reports/phase3_api_smoke.json
git diff --check
```

Final suite: **88 passed plus 5 subtests, zero failed**, in **12.73 seconds**; JUnit counts 93 cases
including subtests. One existing Starlette/httpx TestClient deprecation warning remains. All three
algorithm families passed save/load roundtrips; six benchmark pipelines reproduced every held-out
prediction exactly after reload. Only the two selected serving artifacts are retained; nonselected
benchmark artifacts are temporary, with their measured sizes and configurations recorded.

The real-artifact smoke run verified readiness, all 10 supported crop scenarios, read-only previews,
and idempotent confirmation. It uses isolated in-memory SQLite. A separate forced retrain into a
temporary directory preserved both chosen algorithms and matched the serving Rice sample predictions
without re-evaluating test labels. No remote database was contacted and no legacy untrusted artifacts
were loaded. Dataset hashes, selection-file hash, selected artifact hashes, source syntax and whitespace
checks passed. Key figure templates were visually inspected for readable axes, labels and layout.

An initial Matplotlib font-cache write was denied outside the workspace; figures still rendered. The
final script uses an authorized temporary cache directory and the repeated run completed without that
warning. No dependency upgrades to the pinned Phase 2 ML libraries were needed.

## Verified results

| Task | Algorithm | CV MAE | Final test MAE | Final test RMSE | Final test R² |
|---|---|---:|---:|---:|---:|
| Requirement | Crop median (selected) | 2.691920 | 2.619498 | 6.587069 | 0.677819 |
| Requirement | Random Forest | 2.704747 | 2.629729 | 6.608414 | 0.675727 |
| Requirement | XGBoost | 2.704338 | 2.630187 | 6.612452 | 0.675331 |
| Yield | Crop median (selected) | 0.853785 | 0.843105 | 2.468644 | 0.984138 |
| Yield | Random Forest | 0.853794 | 0.843200 | 2.468730 | 0.984137 |
| Yield | XGBoost | 0.853867 | 0.843062 | 2.468471 | 0.984140 |

Requirement error units are million tonnes of the unverified target; yield error units are tonnes per
hectare. Test rows: requirement 3,951; yield 13,137. Selected-model test WAPE: 51.505715% and 10.041749%.

Relative test MAE changes versus baseline: RF requirement **-0.390566%**, XGBoost requirement
**-0.408030%**, RF yield **-0.011304%**, XGBoost yield **+0.005133%** (positive means reduction).
The tiny XGBoost yield holdout advantage does not overturn the frozen validation decision. The chosen
baseline has zero reduction against itself. No improved-accuracy claim over the baseline or legacy
random split is justified for the selected models.

Full metrics, per-crop/year errors, sample counts, hyperparameters, exact timing methodology and
artifact sizes are in `reports/model_metrics.json` and `docs/MODEL_COMPARISON.md`. Fit durations are
pipeline fit time; inference timings are warm in-process calls, not an API benchmark. Selected artifacts
are 2,758 bytes (requirement) and 2,749 bytes (yield), including compressed metadata. Sizes vary slightly
with metadata timestamps/timings on reruns; prior Phase 2 artifacts remain in Git history.

## Outstanding limitations and next phase

Pooled yield R² mainly distinguishes crops; selected-model within-crop R² is negative for every crop.
Requirement errors are substantial and target provenance remains unverified. The benchmark covers all
dataset crops, whereas the API permits only the 10 common crop/season pairs. Predictions are coarse
historical constants, not individualized or verified market forecasts. Changing forecast year changes
registered-supply aggregation but not the selected baseline predictions. Geographic/population scope
still prevents treating this system as national market forecasting.

PostgreSQL remains untested; prior credential-rotation and enum-migration instructions remain relevant.
No API throughput, code coverage or production scalability claim is made in this phase. The original
CSV files must remain unchanged. Existing security and demo-scope limits remain documented.

Next: Phase 4 should add read-only multi-crop what-if simulation, reusing the selected models and
existing balance/storage functions, with clear input/scope limitations and tests proving no database
writes. **Phase 4 has not started and requires approval under the supplied plan.**
