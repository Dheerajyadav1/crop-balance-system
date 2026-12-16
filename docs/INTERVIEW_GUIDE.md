# Interview guide

These answers describe the implemented repository. Quantitative evidence and measurement caveats are in [RESUME_METRICS.md](RESUME_METRICS.md); request behavior is in [README](../README.md) and [architecture](ARCHITECTURE.md).

## 1. What problem does this project address?

It previews how planting area changes estimated production and a registered-supply comparison. It is a college decision-support demonstration within KisanMitra, not a validated market-shortage detector.

## 2. Why separate training from the API?

Training runs explicitly offline. FastAPI startup loads persisted pipelines, so requests do not unexpectedly retrain or depend on training duration. Readiness reports unavailable models or storage.

## 3. Where did the datasets come from?

The repository contains 50,000 requirement rows and 100,000 yield rows. Original authorship, collection method and licensing are unverified. The requirement target is strongly correlated with production; I would not call it observed demand.

## 4. How did you handle missing data and duplicates?

Profiling found no missing cells or exact duplicates. Preparation validates predictors and removes full-record duplicates and invalid targets within chronological partitions; actual removal counts are zero. No invented imputation improvement is claimed.

## 5. Which features are available at inference?

Requirement uses crop/year; yield uses crop/season/year. One-hot encoding produces 13 and 15 columns respectively. Environmental and fabricated economic inputs are excluded because the current request cannot supply defensible values.

## 6. How did you reduce data leakage?

Preprocessing is fitted only on training partitions. Future years are kept separate; tuning uses forward validation, with 2023-2024 held out until selection. Source provenance could still conceal target construction issues, so temporal separation does not prove valid real-world labels.

## 7. Why chronological rather than random splitting?

The intended use involves later years. Random splitting mixes periods and can overstate future performance. The final training partition ends in 2020, validation covers 2021-2022 and test covers 2023-2024.

## 8. What baseline did you implement?

CropMedianRegressor learns one median target per crop from training rows. It is robust to target extremes and provides a meaningful simple comparator. Although pipeline inputs include year and season, the selected estimator uses only crop identity.

## 9. Why compare Random Forest?

It can represent nonlinear relationships and interactions without scaling. Here its extra flexibility did not beat the crop-median baseline on the selection criterion, so it remains a comparison candidate rather than the serving estimator.

## 10. Why compare XGBoost?

Boosted trees offer another nonlinear tabular approach. I benchmarked it under the same chronological folds and input constraints. A tiny yield test-MAE advantage did not justify changing the model selected before test evaluation.

## 11. How was the final model selected?

Five configurations per task were evaluated over two forward folds. Row-weighted validation MAE selects configurations; families within 1% of the best favor crop median, then Random Forest, then XGBoost. Crop median actually achieved the best validation MAE for both tasks.

## 12. What do the reported errors mean?

MAE is average absolute error in target units; RMSE emphasizes larger errors; R^2 compares squared error with a pooled mean predictor. Held-out requirement MAE/RMSE are 2.619498/6.587069 million tonnes; yield values are 0.843105/2.468644 tonnes per hectare.

## 13. Does yield R^2 of 0.984138 prove excellent farm predictions?

No. Large differences between crop types inflate pooled explanatory power. All selected within-crop test R^2 values are negative. There is no demonstrated farm-level personalization, future accuracy or selected-model error reduction over the baseline.

## 14. How do training and serving remain consistent?

The complete fitted scikit-learn Pipeline persists its encoder and estimator. Both stages use the same feature contract and unknown-category handling. Artifact reload prediction checks verify agreement rather than reconstructing encodings in API code.

## 15. How are model artifacts managed?

Joblib files have JSON sidecars with source hashes, features, versions, parameters and metrics. Loading checks compatibility and integrity. Only trusted artifacts should be loaded: pickle can execute code and a checksum is not an authenticity signature.

## 16. Why FastAPI?

Pydantic validation and generated OpenAPI make the crop/season, area and year contracts explicit. Liveness and readiness are separate. Seven application paths cover description, health, readiness, demand, prediction, confirmation and simulation.

## 17. How is PostgreSQL used?

SQLAlchemy accepts a PostgreSQL DATABASE_URL and defaults locally to SQLite. Tests and the HTTP benchmark use isolated SQLite, not remote PostgreSQL. Legacy PostgreSQL enum types need an owner-run annual-season migration; startup is not a migration framework.

## 18. How do confirmations avoid duplicate registrations?

Clients supply an optional Idempotency-Key. A hashed key and normalized payload identify the stored confirmation; identical retries reuse its result and conflicting inputs return 409. A database uniqueness constraint plus one transaction handles races. Without a key each call creates a row.

## 19. What are the limits of idempotency?

Keys are global and retained indefinitely; they are not user authentication. Different keys permit duplicate-looking registrations. Explicit years avoid year-boundary ambiguity, and a production design needs user-scoped keys and a retention policy.

## 20. How is supply-demand balance calculated?

Yield in tonnes/hectare times hectares gives proposed tonnes. Add registered supply for the same crop/season/year, convert tonnes to million tonnes, then divide by requirement. Seven positive-demand bands drive illustrative recommendations; zero demand has two explicit cases and a null ratio.

## 21. What does scenario analysis actually compare?

One to ten independent alternatives each use the entire available area and their own crop/season. Responses preserve order and expose estimates, ratio, classification and limits. It does not allocate land, rank profit or sum alternatives into one harvest.

## 22. How is simulation kept read-only?

Routes fetch all matching supplies with one grouped SELECT and pass values to a pure shared calculator. Simulation never confirms or commits. Tests forbid writes and compare table snapshots, including failure paths. Startup table creation is separate from the request guarantee.

## 23. What did the tests establish?

Phase 5 passed 128 tests plus 5 subtests with zero failures and 94.04% combined application coverage. They cover validation, balance boundaries, failure handling, pipeline contracts, retry concurrency and read-only behavior. Real-artifact smoke checks supplement small synthetic fixtures; coverage is not model accuracy.

## 24. How was API performance measured?

A private one-worker Uvicorn process served real artifacts and temporary SQLite with 1,000 synthetic records. Four workloads at concurrency 1/4/8 each ran 100 measured requests after five warmups: 1,200 requests, zero failures. Predict at concurrency 1 measured 47.80 requests/s and 25.63 ms P95; this is one local run, not production capacity.

## 25. What would you improve next?

First establish traceable, licensed data and comparable supply/requirement populations. Then collect regional and farm predictors and validate within-crop future performance. Add authentication, user-scoped retries, managed migrations, monitoring and PostgreSQL integration/load tests before considering public deployment.

