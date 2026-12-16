# Verified resume metrics

Evidence snapshot: 16 December 2026. These are repository dataset, held-out model and local software measurements, not agricultural impact or production capacity claims. Historical phase reports retain their original experiments; the sources below identify the final selected-model and Phase 5 results.

## Data

Method: full CSV profiling with [profile_datasets.py](../scripts/profile_datasets.py); source: [dataset_profile.json](../reports/dataset_profile.json), `datasets[*]` row/column counts, categories, year ranges, duplicate counts and column missing counts. Usable counts come from `tasks.*.results.crop_median.partitions` in [model_metrics.json](../reports/model_metrics.json).

| Metric | Verified value |
|---|---|
| Raw and usable records | 150,000 each: 50,000 requirement + 100,000 yield |
| Columns | 10 requirement; 14 yield |
| Crop categories | 12 requirement; 11 yield; union 13; intersection/API 10 |
| Seasons | 3 in yield: Annual, Kharif, Rabi; absent from requirement data |
| Years | Requirement 2000-2024; yield 2010-2024 |
| Geography | 20 state labels in yield; none in requirement; API has no region |
| Exact duplicate / invalid target removals | 0 / 0 in every partition |
| Missing cells | 0 across both profiled files; no imputation performed |
| Train / validation / test rows: requirement | 41,892 / 4,157 / 3,951 |
| Train / validation / test rows: yield | 73,401 / 13,462 / 13,137 |
| Raw model inputs | Requirement 2 (crop/year); yield 3 (crop/season/year) |
| Encoded columns | Requirement 13; yield 15 (one-hot categories plus year) |

Input definitions and fitted categories are in [pipeline.py](../app/models/pipeline.py) and [artifact metadata](../app/persisted_models/demand.json) / [yield metadata](../app/persisted_models/yield.json). Encoded counts sum fitted category cardinalities plus one numeric year. The selected baseline uses crop categories only. Usable means passing implemented checks, not verified real-world observations. Dataset provenance and licensing remain unresolved.

## Machine learning

Method: [benchmark_models.py](../scripts/benchmark_models.py), two forward folds (train through 2018/test validation 2019-2020; train through 2020/validation 2021-2022), row-weighted validation MAE. Final held-out years 2023-2024 are evaluated after selection; all final models train through 2020. Source: [model_metrics.json](../reports/model_metrics.json), `selection_policy` and `tasks.*.results`; configurations: [model_selection.json](../reports/model_selection.json).

Two tasks compare three algorithm families each: crop median, Random Forest and XGBoost. Five configurations per task yield 20 tuning fits across two folds and six final comparison fits. Crop medians are selected for both tasks. Baseline and selected-model errors are therefore identical; selected relative MAE/RMSE reduction is **0%**, computed as 100 x (baseline error - selected error) / baseline error.

| Selected / baseline task | MAE | RMSE | R^2 | WAPE |
|---|---:|---:|---:|---:|
| Requirement (million tonnes) | 2.619498 | 6.587069 | 0.677819 | 51.51% |
| Yield (tonnes/hectare) | 0.843105 | 2.468644 | 0.984138 | 10.04% |

High pooled yield R^2 reflects between-crop variation; all selected within-crop test R^2 values are negative. Requirement WAPE is substantial. No improvement against the legacy random split or verified future forecasting accuracy is claimed. Full candidate comparisons and per-crop results: [MODEL_COMPARISON.md](MODEL_COMPARISON.md).

| Selected task | Fit seconds | Warm single-row median ms | Artifact bytes |
|---|---:|---:|---:|
| demand | 0.025394 | 3.783550 | 2758 |
| yield | 0.064462 | 3.915550 | 2749 |

Source keys: `training_seconds`, `inference`, `artifact_bytes`. Fit time measures the fitted pipeline, excluding the entire tuning run. Inference is warm in-process pipeline prediction (30 single-row repetitions, median); it excludes HTTP and storage. Artifact bytes exclude JSON sidecars. These timings are machine-specific, not improvements or service latency promises.

## Backend and load measurements

Source inspection of [main.py](../app/main.py) and [balance.py](../app/routers/balance.py) gives **7 unique application paths / 9 method-path operations**, counting GET/HEAD separately and excluding framework documentation routes. [balance_system.py](../app/models/balance_system.py) implements **7 positive-requirement bands**, plus two zero-requirement cases. [Simulation contract](SCENARIO_SIMULATION.md) and [executed smoke report](../reports/phase4_api_smoke.json) verify **1-10 independent alternatives**, one grouped supply query and no registration writes.

Method: [benchmark_api.py](../scripts/benchmark_api.py); source: [api_benchmark.json](../reports/api_benchmark.json), `results`, `totals`, `hardware`, `server`, `database`, `method`. One local Uvicorn worker, temporary SQLite with 1,000 synthetic records, shared client/server CPU; Ryzen 9 8945H, 16 logical CPUs, 15.29 GiB RAM, Windows, Python 3.11.9. Each case uses 100 measured requests after 5 excluded warmups. Closed-loop concurrency is 1, 4 or 8, with no retries. Percentiles use linear interpolation; throughput is measured requests / elapsed seconds.

**1,200 measured requests; 1,200 successes; 0 failures; 0% error rate**, over 12 cases (60 warmups excluded). Full table prevents cherry-picking concurrency results:

| Workload | Concurrency | Requests/s | P95 ms |
|---|---:|---:|---:|
| predict | 1 | 47.80 | 25.63 |
| predict | 4 | 73.81 | 68.93 |
| predict | 8 | 67.91 | 171.41 |
| simulate_1 | 1 | 46.22 | 26.88 |
| simulate_1 | 4 | 56.34 | 100.95 |
| simulate_1 | 8 | 59.08 | 193.47 |
| simulate_3 | 1 | 21.35 | 59.97 |
| simulate_3 | 4 | 24.59 | 234.26 |
| simulate_3 | 8 | 26.91 | 422.36 |
| simulate_10 | 1 | 8.22 | 154.71 |
| simulate_10 | 4 | 8.52 | 650.55 |
| simulate_10 | 8 | 8.04 | 1389.32 |

P95 is not maximum latency. Small samples, one run and shared hardware limit inference; PostgreSQL and production capacity were not tested. Database contents remained unchanged and server cleanup passed; see [cleanup evidence](../reports/benchmark_cleanup_check.json).

## Software quality and security scope

Source: [phase5_results.json](../reports/phase5_results.json), [test_results.json](../reports/test_results.json), [JUnit](../reports/phase5_tests.xml), [coverage.json](../reports/coverage.json). Method: pytest with branch-enabled coverage over application Python files, including unimported modules; commands in [testing guide](TESTING_AND_BENCHMARKING.md).

- 128 tests plus 5 passing subtests (133 JUnit cases), zero failures.
- Statement coverage: 548/573 = 95.64%; branch coverage: 130/148 = 87.84%; combined: 678/721 = 94.04%. Configured minimum is 80% combined.
- Coverage excludes scripts, tests and third-party internals; no application omissions. It does not measure model accuracy.
- A hardcoded database credential was removed from maintained source and environment configuration is used; see [audit](PROJECT_AUDIT.md) and [Phase 1 report](PHASE_1_REPORT.md). Rotation/revocation and Git-history cleanup are unverified. **No count of fully resolved critical security incidents is claimed.** Parameterized queries and validation are controls, not evidence of a completed security audit.

## Three ATS-friendly resume bullets

- Processed 150,000 agricultural records with pandas and scikit-learn, implementing chronological partitions and persisted preprocessing pipelines for requirement and yield estimation across 10 shared API crops.
- Benchmarked crop-median, Random Forest and XGBoost models using two forward-validation folds; selected reproducible baselines with held-out MAE of 2.6195 million tonnes for requirements and 0.8431 tonnes/hectare for yield.
- Built a FastAPI and SQLAlchemy crop-planning backend with seven API paths, idempotent confirmations and read-only comparisons of up to 10 alternatives; verified 128 tests plus 5 subtests and 94.04% combined application coverage.

Use these as engineering contributions. Do not substitute claims of improved farmer income, validated market demand, production-scale throughput or percentage forecasting gains.
