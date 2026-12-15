# Phase 3 model comparison and selection

## Outcome

The historical crop-median baseline was selected for both tasks by forward-validation MAE and the predeclared simplicity rule. Random Forest and XGBoost remain implemented and reproducibly benchmarked; neither justified replacing the baseline under this policy. This is an evidence-based result, not an algorithm-accuracy claim.

## Selection protocol

- First fold: train through 2018, validate 2019-2020. Second fold: train through 2020, validate 2021-2022. Each fold fits its own complete preprocessing pipeline.
- Baseline: median target within each training crop, chosen because the primary loss is MAE. It ignores year/season after grouping by crop; no future observations enter its medians.
- Random Forest: compare depths 10 and 4; retain 100 requirement trees / 80 yield trees, minimum split 5, seed 42, one worker.
- XGBoost: compare depth 3 / 150 trees and depth 5 / 200 trees; learning rate 0.05, squared-error objective, histogram trees, seed 42, one worker. No test-based early stopping.
- Weight fold MAE by validation row count. Select the best configuration in each family; among families within 1% of the lowest score, prefer crop median, then Random Forest, then XGBoost.
- Freeze both tasks in `reports/model_selection.json` before any reserved-test prediction. Its SHA-256 is embedded in the report and selected artifacts. The final test never changes that selection.
- Refit each family configuration on identical data through 2020 and evaluate the same 2023-2024 test rows. Do not refit on validation/test data. Baseline, RF and XGBoost all use the Phase 2 raw feature contract.
- Five configurations per task, two forward folds: 20 tuning fits total; six final family fits. One trained configuration per family is evaluated on the final holdout.

Data/partition counts are unchanged from Phase 2: requirement 41,892 training / 4,157 validation / 3,951 test; yield 73,401 / 13,462 / 13,137. Earlier-fold counts are recorded separately in the selection report.

## Results on the reserved 2023-2024 test set

| Task | Algorithm | CV MAE | Test MAE | Test RMSE | Test R? | Test WAPE | Selected |
|---|---|---:|---:|---:|---:|---:|---|
| demand | crop_median | 2.691920 | 2.619498 | 6.587069 | 0.677819 | 51.505715% | Yes |
| demand | random_forest | 2.704747 | 2.629729 | 6.608414 | 0.675727 | 51.706879% | No |
| demand | xgboost | 2.704338 | 2.630187 | 6.612452 | 0.675331 | 51.715874% | No |
| yield | crop_median | 0.853785 | 0.843105 | 2.468644 | 0.984138 | 10.041749% | Yes |
| yield | random_forest | 0.853794 | 0.843200 | 2.468730 | 0.984137 | 10.042884% | No |
| yield | xgboost | 0.853867 | 0.843062 | 2.468471 | 0.984140 | 10.041233% | No |

Requirement MAE/RMSE are in million tonnes of an unverified target; yield MAE/RMSE are in tonnes/hectare. CV MAE aggregates both forward folds and is not just the 2021-2022 score. Full precision, per-crop/per-year metrics and training counts are in `reports/model_metrics.json`.

### Error reduction against the baseline

Formula: `(baseline error - candidate error) / baseline error * 100`. Negative values mean worse error. There is no valid comparison to the legacy random-split evaluation.

| Task | Algorithm | Test MAE reduction | Test RMSE reduction |
|---|---|---:|---:|
| demand | crop_median | 0.000000% | 0.000000% |
| demand | random_forest | -0.390566% | -0.324052% |
| demand | xgboost | -0.408030% | -0.385351% |
| yield | crop_median | 0.000000% | 0.000000% |
| yield | random_forest | -0.011304% | -0.003490% |
| yield | xgboost | 0.005133% | 0.006990% |

XGBoost has marginally lower yield test MAE (about 0.0051% reduction), but selection was already frozen and its forward-validation score did not beat the baseline. Requirement tree models have slightly worse final-test MAE than the baseline. The selected baseline has 0% reduction against itself; do not turn this into an improvement claim.

## Within-crop limitations

High pooled yield R? mostly distinguishes high-yield crops such as sugarcane from lower-yield crops. The selected baseline predicts one constant per crop. Its within-crop test R? is negative for every crop in both datasets: it cannot explain individual-record variation. This is evidence that the coarse available inputs are insufficient for personalized forecasts, not evidence of near-perfect agronomic prediction.

| Task | Crop | Test rows | Selected-model MAE | Within-crop R? |
|---|---|---:|---:|---:|
| demand | Bajra | 301 | 0.266500 | -0.001277 |
| demand | Barley | 317 | 0.313590 | -0.033786 |
| demand | Cotton | 318 | 0.361241 | -0.049034 |
| demand | Groundnut | 313 | 0.290282 | -0.001618 |
| demand | Maize | 358 | 1.618251 | -0.031267 |
| demand | Mustard | 298 | 0.191116 | -0.011975 |
| demand | Potato | 323 | 4.334366 | -0.000051 |
| demand | Pulses | 332 | 0.181202 | -0.012136 |
| demand | Rice | 362 | 2.351066 | -0.002121 |
| demand | Soybean | 296 | 0.535172 | -0.014472 |
| demand | Sugarcane | 372 | 17.318663 | -0.008323 |
| demand | Wheat | 361 | 1.151787 | -0.000080 |
| yield | Barley | 1143 | 0.288565 | -0.000062 |
| yield | Cotton | 1190 | 0.176538 | -0.000940 |
| yield | Groundnut | 1192 | 0.203096 | -0.000000 |
| yield | Maize | 1216 | 0.304178 | -0.001023 |
| yield | Millets | 1211 | 0.218522 | -0.000666 |
| yield | Mustard | 1206 | 0.167015 | -0.001140 |
| yield | Pulses | 1171 | 0.107028 | -0.000180 |
| yield | Rice | 1211 | 0.350661 | -0.004465 |
| yield | Soybean | 1190 | 0.147277 | -0.000810 |
| yield | Sugarcane | 1180 | 7.074975 | -0.000236 |
| yield | Wheat | 1227 | 0.313146 | -0.003635 |

The benchmark includes all raw dataset crops (12 requirement / 11 yield); the application still allows only the 10 shared supported crop/season pairs. Overall scores therefore describe each full dataset, not exclusively the API subset. Requirement provenance and geographic/population scope remain unknown. Do not describe these scores as market forecasting accuracy.

## Runtime and artifact measurements

| Task | Algorithm | Fit seconds | Warm single-row median ms | Compressed artifact bytes |
|---|---|---:|---:|---:|
| demand | crop_median | 0.025394 | 3.783550 | 2758 |
| demand | random_forest | 3.014905 | 12.346400 | 605154 |
| demand | xgboost | 0.626936 | 3.277050 | 98124 |
| yield | crop_median | 0.064462 | 3.915550 | 2749 |
| yield | random_forest | 4.572057 | 9.778400 | 303982 |
| yield | xgboost | 1.125227 | 4.103300 | 73338 |

Measurements include complete pipeline transforms. Single-row latency uses one warm-up then 30 calls; full-test batch latency uses one warm-up then five calls and is recorded in JSON. Runs are local, sequential and single-worker; timings fluctuate and are not HTTP throughput or production scalability measurements. Python/OS/processor/package versions are recorded under `environment`. The median baseline is substantially smaller; in-process millisecond timing differences are not treated as statistically significant.

## Figures

Generated under `reports/figures/`, four PNGs per task:

- `*_error_comparison.png`: MAE and RMSE, zero-based bar axes.
- `*_actual_vs_predicted.png`: deterministic visual sample of up to 2,000 held-out rows; metrics use every held-out row.
- `*_residuals_and_years.png`: all-row residual distribution and MAE for 2023 versus 2024.
- `*_feature_importance.png`: RF impurity importance and XGBoost normalized gain. These model-specific scales are not causal or directly comparable; no fabricated importance is supplied for the baseline. Crop and season are redundant in the yield data.

## Reproduce and serve

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-models.txt
.\.venv\Scripts\python.exe scripts/benchmark_models.py
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports/phase3_tests.xml
.\.venv\Scripts\python.exe scripts/smoke_pipelines.py --report reports/phase3_api_smoke.json
```

The benchmark overwrites selected serving artifacts and evidence; use `--output-dir` and `--artifact-dir` for an isolated reproduction. It loads no old pickles to train. Current serving artifacts are complete median-baseline pipelines with metadata and test metrics. All six compared fitted pipelines were saved/reloaded and their held-out predictions matched exactly; only the two selected pipelines are retained as serving artifacts.

`python train_models.py --force` now follows the frozen `model_selection.json` recipe and refuses a changed source checksum. It retrains without re-evaluating the test and writes `reports/training_run.json`, preserving historical phase reports. A subsequent force-retrain artifact does not claim fresh test scores; the benchmark report remains the test evidence. If no selection file exists, the CLI falls back to the Phase 2 RF configuration. Rerun the benchmark deliberately when data or model selection changes.

No API contract or database schema changed in Phase 3. As selected models ignore year, changing the request year changes scoped registered supply but not predicted crop yield/requirement. This limitation must remain visible in future scenario analysis. Phase 4 multi-crop simulation is not implemented yet.
