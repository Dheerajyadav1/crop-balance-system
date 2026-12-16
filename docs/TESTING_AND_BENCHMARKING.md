# Phase 5 testing and API benchmark methodology

## Test and coverage procedure

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-models.txt
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-branch --cov-report=term-missing --cov-report=xml:reports/coverage.xml --cov-report=json:reports/coverage.json --junitxml=reports/phase5_tests.xml -q
```

`.coveragerc` measures application statements and branches, includes unimported namespace modules,
and enforces an 80% combined threshold. No application files or lines are omitted. The unused
`app/utils/preprocessing.py` helper remains in the denominator at 0% coverage. Training/benchmark
scripts, test code, third-party libraries and serialized estimator internals are outside the `app`
coverage scope. Some helper-script behavior is tested, but those scripts are not part of this coverage
percentage. Coverage is a measure of exercised code, not proof of prediction accuracy or correctness.

The final run passes 128 pytest cases plus 5 unittest subtests. JUnit counts 133 total cases. Statements:
548/573 = 95.64%. Branches: 130/148 = 87.84%. Combined: (548+130)/(573+148) = 94.04%. The suite takes
21.03 seconds in this run; this is not API latency. An upstream Starlette/httpx TestClient deprecation
warning remains. `reports/test_results.json`, `coverage.xml`, `coverage.json` and `phase5_tests.xml`
contain execution evidence, exact totals and uncovered lines.

New reliability tests cover inconsistent saved confirmation records, sanitized inference exceptions,
corrupted embedded artifact metadata, direct numerical guards, HTTP-success response validation,
benchmark error/percentile accounting, and release of SQLite file handles on Windows. Existing tests
cover all balance bands, input validation, models/pipelines, idempotency, concurrency, readiness,
simulation consistency and read-only storage behavior. Tests use isolated SQLite and explicitly
synthetic fixtures, never the remote database.

## Live HTTP benchmark procedure

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_api.py --requests 100 --concurrency 1 4 8 --warmup 5
```

The script manages its own hidden local Uvicorn process bound only to `127.0.0.1` on a free port.
It does not accept an external server URL. The child receives an explicit temporary SQLite URL,
overriding any inherited remote database configuration. The selected local model artifacts are loaded
with their existing version/checksum checks. Coverage instrumentation and access logging are disabled
for the benchmark server; one Uvicorn worker serves normal synchronous routes through FastAPI's thread
pool. The HTTP client and server share the same machine and CPU.

Storage is a temporary file-backed SQLite database with 1,000 deterministic **synthetic load records**:
100 per supported crop, spanning 2024-2026, using the corresponding supported season. Crop, season,
year and id indexes match application indexes. Seed records exercise aggregation but are not agricultural
training data, actual farmer records, or accuracy evidence. Both farmer and confirmation tables are
snapshotted before/after the workload and must remain identical.

There are four workloads: `/predict` for Rice; `/simulate` with Rice alone; `/simulate` with Wheat/Rabi,
Maize/Kharif and Rice/Kharif; and `/simulate` with all ten supported crop/season pairs. Every request uses
10 hectares and year 2026. Exact payloads are stored per case in `reports/api_benchmark.json`.

Each workload runs at 1, 4 and 8 concurrent clients in that order, with 100 measured requests per case:
12 cases, 1,200 measured requests. Five sequential warm-up requests per case (60 total) are excluded;
startup readiness probes are also excluded and counted separately. Warm-up exercises server models
and storage but does not pre-open every concurrent client connection. Connections are reused through
an HTTPX pool sized to the concurrency level, proxy environment settings are ignored, timeout is
30 seconds, and there are no retries or think time.

This is a fixed-count, closed-loop test, not a fixed-arrival-rate load test. Up to the configured
number of requests remain in flight; a worker starts another request after its previous response.
Latency measures client dispatch through full response-body receipt and response-shape validation,
including serialization, local HTTP and server queueing. Time awaiting an available worker before
dispatch is excluded. All attempted requests, including errors, enter the reported latency percentiles.
HTTP errors, transport exceptions and malformed successful responses count as failures.

Throughput is attempted requests divided by measured wall time for the case. Successful throughput is
also recorded separately. Mean/P50/P95/P99/max latency are calculated from all measured request times,
using NumPy linear-interpolated percentiles. Hardware, Python/OS/package versions, model hashes and
configuration, startup details, durations and response/error counts are recorded in the JSON report.
The script stops its owned server and removes temporary storage after completion.

## Interpretation limits

The results are a local diagnostic with 100 observations per case, so P99 is unstable and there are
no confidence intervals. Fixed ordering, OS scheduling, shared client/server CPU, connection setup,
cache state and background activity affect results. This is one successful final run, not a randomized
multi-run capacity study. SQLite behavior is not evidence of PostgreSQL production performance. No
remote database was accessed. Compare like-for-like concurrency levels and report latency together
with throughput; more clients can increase queueing without improving completed requests per second.

Two preliminary 1,200-request runs completed every request but failed during Windows cleanup.
SQLite snapshot connections now close explicitly, and the server shutdown targets the owned process
tree because a virtual-environment launcher can leave an interpreter child running. A regression test
verifies database file release. The managed sandbox initially blocked process-tree shutdown; the
short cleanup probe succeeded after authorization for stopping only the benchmark-owned process tree.
Normal execution requires permission to stop processes it starts. Final reported metrics come only
from the subsequent successful full run, not a mixture or selection of the preliminary timings.

The tables generated in `docs/PHASE_5_REPORT.md` summarize the final recorded run. These measurements
do not establish production scalability, user capacity, forecasting accuracy or model generalization.
