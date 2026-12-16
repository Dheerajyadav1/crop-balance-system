# Phase 5: Testing, coverage and local API benchmarking

Completed on 2026-12-16. Phase 6 has not started.

## Phase summary

Measured application statement/branch coverage, added meaningful reliability and benchmark-accounting
tests, and built a reproducible live-HTTP benchmark for single-crop prediction and multi-crop simulation.
The final benchmark completed normally, stopped its owned server process tree, removed temporary storage,
and verified that read-only requests left all seeded records unchanged. No application behavior, model
artifacts or original agricultural datasets were changed in this phase.

## Files changed

| Files | Purpose |
|---|---|
| `.coveragerc` | Measure all application Python modules, including unused namespace helpers; enforce 80% combined coverage. |
| `.gitignore` | Ignore temporary coverage databases and generated HTML coverage directories. |
| `requirements-dev.txt` | Add pytest-cov; installed pytest-cov 7.1.0 and coverage 7.18.0. |
| `tests/test_reliability.py` | Failure-path tests, benchmark statistics/response accounting, and Windows SQLite file-release regression. |
| `scripts/benchmark_api.py` | Managed loopback Uvicorn benchmark, synthetic local storage, concurrency, timings, error counts, hardware metadata and cleanup. |
| `reports/test_results.json`, `phase5_tests.xml` | Exact test execution results and package versions. |
| `reports/coverage.xml`, `coverage.json` | Full coverage evidence, totals and uncovered lines. |
| `reports/api_benchmark.json` | Final successful 1,200-request HTTP benchmark with all payloads and configuration. |
| `reports/benchmark_cleanup_check.json` | Successful eight-request cleanup probe, not performance evidence. |
| `reports/phase5_results.json` | Consolidated verification and limitations. |
| `docs/TESTING_AND_BENCHMARKING.md`, this report, `README.md` | Reproduction commands, methodology, results and limits. |

No files were deleted. No production database, credential, schema, model or application source changes
were made. Dataset hashes match Phase 0, and application/model files have no diff from Phase 4.

## Technical decisions

Coverage includes all `app/**/*.py` modules and has no application exclusions. The unused preprocessing
helper remains measured at 0%; tests were not added simply to inflate that number. Coverage excludes
training/benchmark scripts, test code and dependency/estimator internals. The useful new cases cover
orphaned idempotency records, hidden inference error details, embedded artifact metadata mismatch,
numeric guards, HTTP 200 responses with invalid bodies, percentile/failure accounting, and Windows
file-handle release. Existing pipeline, concurrency, balance and API tests still pass.

A lightweight Python/HTTPX client is sufficient; no load-testing platform or new infrastructure was
introduced. The script creates a temporary SQLite database with 1,000 explicitly synthetic load rows,
starts one Uvicorn worker on loopback, and overrides any inherited remote DATABASE_URL. The client and
server share this machine. Only `/predict` and `/simulate` are measured. No confirmation endpoint is
called, and farmer/confirmation snapshots must match before and after the run.

Workloads use 10 hectares and year 2026: Rice prediction; Rice-only simulation; Wheat/Rabi + Maize/Kharif
+ Rice/Kharif simulation; and all 10 supported crop/season pairs. Every workload runs at 1, 4 and 8
concurrent clients, 100 requests per case. Five sequential warm-ups per case and startup probes are
excluded. There are no retries or think time. Latency covers dispatch through complete response and
shape validation; server queueing is included, waiting for a free client worker is not. Percentiles use
NumPy linear interpolation on all attempted requests. This is a fixed-count closed-loop test.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-branch --cov-report=term-missing --cov-report=xml:reports/coverage.xml --cov-report=json:reports/coverage.json --junitxml=reports/phase5_tests.xml -q
.\.venv\Scripts\python.exe -m coverage report --fail-under=80
.\.venv\Scripts\python.exe scripts/benchmark_api.py --requests 100 --concurrency 1 4 8 --warmup 5
git diff --check
```

Final test run: **128 passed plus 5 subtests, zero failed**, in **21.03 seconds**. JUnit counts 133 cases
including subtests. One existing upstream Starlette/httpx TestClient deprecation warning remains.
Coverage passed the configured 80% combined gate. No application lines are explicitly excluded.

- Statement coverage: **548 / 573 = 95.64%**.
- Branch coverage: **130 / 148 = 87.84%**.
- Combined coverage: **678 / 721 = 94.04%**.

Two preliminary full workload runs returned all 1,200 requests successfully but failed in Windows
cleanup. Snapshot connections now close explicitly, and Windows shutdown targets the owned process
tree because the virtual-environment launcher can retain a separate interpreter child. A restricted
cleanup probe was blocked by sandbox process-control permissions; after authorization to stop only
owned benchmark processes, the short probe and the final full run completed normally. Known orphaned
temporary files were removed. Preliminary timings are not mixed into the final performance report.

## Final measured API results

All **1,200 measured requests succeeded**, with **zero failures and 0% error rate**. Sixty warm-up
requests were excluded. Each row below contains 100 measured requests. These are final-run results,
not best values selected from the preliminary runs.

| Workload | Clients | Mean ms | P50 ms | P95 ms | P99 ms | Requests/s | Duration s |
|---|---:|---:|---:|---:|---:|---:|---:|

| predict | 1 | 20.92 | 19.52 | 25.63 | 29.34 | 47.80 | 2.09 |
| predict | 4 | 53.59 | 52.60 | 68.93 | 78.51 | 73.81 | 1.35 |
| predict | 8 | 114.97 | 110.13 | 171.41 | 186.55 | 67.91 | 1.47 |
| simulate_1 | 1 | 21.63 | 21.30 | 26.88 | 29.40 | 46.22 | 2.16 |
| simulate_1 | 4 | 70.38 | 68.47 | 100.95 | 169.87 | 56.34 | 1.77 |
| simulate_1 | 8 | 132.78 | 137.75 | 193.47 | 205.41 | 59.08 | 1.69 |
| simulate_3 | 1 | 46.83 | 45.91 | 59.97 | 64.68 | 21.35 | 4.68 |
| simulate_3 | 4 | 160.93 | 170.86 | 234.26 | 246.09 | 24.59 | 4.07 |
| simulate_3 | 8 | 293.01 | 313.42 | 422.36 | 440.23 | 26.91 | 3.72 |
| simulate_10 | 1 | 121.65 | 119.16 | 154.71 | 164.46 | 8.22 | 12.17 |
| simulate_10 | 4 | 464.46 | 461.01 | 650.55 | 785.86 | 8.52 | 11.74 |
| simulate_10 | 8 | 970.68 | 973.83 | 1389.32 | 1538.30 | 8.04 | 12.44 |

Hardware: AMD Ryzen 9 8945H w/ Radeon 780M Graphics; 16 logical CPUs; 16,421,949,440 physical-memory bytes (15.29 GiB). OS reported by Python: `Windows-10-10.0.26300-SP0`. Python 3.11.9.

Server: one Uvicorn worker, ordinary FastAPI synchronous-route thread pool, no access logs or coverage instrumentation. Database: indexed temporary file-backed SQLite, 1,000 synthetic records across ten crops and 2024-2026. Selected models: unchanged historical crop-median pipelines. Exact package versions, payloads, model hashes, warm-ups, readiness probes and per-case errors are in `reports/api_benchmark.json`.

## Interpretation and outstanding issues

Ten-crop simulation performs substantially more inference work than a single prediction. Increasing clients raises queueing and does not consistently improve throughput: the final 10-crop cases remain around eight requests/second, with P95 rising from about 155 ms at one client to about 1.39 seconds at eight. Results support reporting a workload/concurrency matrix, not one universal performance number.

These are short local measurements: only 100 observations per case, one successful final run, fixed ordering and no confidence intervals. P99 is sensitive to individual requests. Client/server CPU contention, cache state and OS scheduling matter. SQLite results cannot establish PostgreSQL or production scalability. Test/coverage results do not establish forecasting accuracy. Remote PostgreSQL remains untested, and prior model-provenance, scope and security limitations remain.

All required Phase 5 evidence is saved, including test JSON, coverage XML and API benchmark JSON. Source parsing, whitespace, source-data hashes, unchanged models, read-only storage snapshots and successful benchmark teardown were verified. No additional model training or application-code optimization was performed.

## Next phase

Phase 6 should consolidate final architecture/setup documentation, source-backed resume metrics, three truthful resume bullets and the interview guide. It must distinguish implemented features from future work and preserve model/performance limitations. **Phase 6 has not started and requires approval under the supplied plan.**
