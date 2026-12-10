# Development, correctness and performance

Use the existing checkout. Install `requirements-dev.txt` in a Python 3.11-3.12
virtual environment. PostgreSQL with pgvector is required. Redis is required for
running the server; most tests use a controlled cache and still exercise real
PostgreSQL. GPU/CUDA and a camera are optional edge-device prerequisites.

## Run the checks

Use a **dedicated** database: test fixtures create and drop application tables.
The suite refuses database names except `test_*`, `*_test`, or `*_tests`.
Do not point it at a development or production database.

```sh
export DATABASE_URL=postgresql+asyncpg://user@127.0.0.1:5432/test_db
pytest --cov=src --cov-branch --cov-report=term-missing
python scripts/mutation_check.py --output mutation-results.json
ruff check . --extend-select I
ruff format --check .
mypy . --ignore-missing-imports
python scripts/check_deps_sync.py
```

Coverage measures every Python module under `src`, including edge helpers,
without module exclusions. The branch-inclusive gate is **95.1%**. SQLAlchemy
switches greenlets during database operations, so coverage explicitly traces
both greenlets and threads. Hardware CLI orchestration under `scripts` is not
part of this percentage; its tracking, capture, backpressure, color convention,
and model-selection contracts also have synthetic-frame tests.

The mutation checker makes disposable copies of the code and tests, applies one
production mutation per run, and executes the suite against the test database.
It never edits the original checkout. It tests 36 named regression scenarios;
this is a targeted audit, not an exhaustive mutation score. A syntax/collection
error or a timeout does **not** count as killing a mutation. CI runs this check
on Python 3.12 and the coverage gate on all supported test matrix versions.

When adding a regression test, assert the external result or durable database
state. Include both sides of thresholds and bounds, concurrent requests on
separate sessions, and failure/recovery sequences. Use mocks at hardware/network
boundaries rather than replacing the business rules under test. Query-budget
tests also detect unnecessary round trips and biometric-vector overfetching.

## Verified result

The completed local suite has **258 passing tests**, **99.80% statement
coverage**, **100% branch coverage**, and **99.83% combined coverage** across
`src`. The targeted mutation run kills all **36/36** selected mutations. These
percentages do not include hardware CLI orchestration. Ruff, mypy, Bandit, the
high-confidence dead-code scan and dependency-list consistency checks pass.
Migration upgrade/rollback and a live HTTP registration -> identification ->
duplicate suppression -> history smoke check also pass. There is one upstream
Starlette warning about its TestClient's httpx adapter.

## Code ownership boundaries

- `schemas/embedding.py` owns the shared, finite, nonzero, 512-dimensional input
  contract. Unit normalization protects pgvector's float32 storage from overflow
  and underflow while preserving cosine similarity.
- `services/recognition.py` owns nearest-active-face matching. The pool sets
  `hnsw.ef_search` once per connection; recognition issues one SELECT and does
  not load the stored face vector. `config.py` bounds the HNSW setting.
- `services/attendance.py` owns daily uniqueness. PostgreSQL's named unique
  constraint is authoritative. `ON CONFLICT DO NOTHING RETURNING` only suppresses
  that conflict; foreign-key failures and unrelated integrity errors propagate.
  Cache entries are written only after commit, expire after 12 hours, and include
  the calendar day. The day currently follows the server's local date, preserving
  the existing application convention; deployments should set their timezone
  consistently rather than mix per-device calendars.
- Registration takes a transaction-scoped PostgreSQL advisory lock around the
  similarity check and insertion, preventing concurrent enrollment of the same
  active face. This intentionally serializes low-volume enrollment across API
  workers; it does not serialize recognition/check-in traffic.
- `redis_config.py` owns transport selection, startup, and the cache protocol.
  TCP/REST operations have 0.5-second timeouts. A failed cache operation opens a
  five-second retry window to avoid one timeout per camera request. During that
  window, attendance still relies on the database. Local Redis startup remains
  guarded by a lock; an unavailable remote service is never started locally.
- `routers` own HTTP/WebSocket contracts. History uses one bounded joined query,
  omits stored vectors, and orders ties by ID. Stream sends have a timeout and
  oversized frames are rejected. Remote sockets honor the configured API key;
  loopback viewers remain usable by the local dashboard.
- `utils/network.py` owns peer-address classification. Forwarded headers cannot
  grant local access. The dashboard and script controls always remain local,
  including when the API is configured for remote use.
- `services/script_runner.py` owns child-process state and bounded logs. Slow
  process starts/stops run outside the API event loop. The application stops its
  owned children and closes cache/database resources at shutdown.
- `edge/vision.py` owns model/provider selection and the shared blur helper.
  Model loading is lazy: importing a CLI module does not download models, open a
  camera, or start a WebSocket thread. Both enrollment and recognition pass BGR
  images to InsightFace.

Keep business behavior in these modules and route code small. Avoid introducing
another configuration parser, embedding validator, model selector, or local
address helper in a new client or route. Public schema exports are retained for
compatibility; an unused internal helper should be removed after checking callers
and tests. `vulture src scripts --min-confidence 80` currently has no findings.

## Upgrading an existing deployment

Run `alembic upgrade head` before serving requests. The application's startup
hook also runs migrations safely in a worker thread. Migration
`b02d5c91f410` adds ordered-history indexes and replaces the HNSW index with an
active-person partial index, preventing inactive nearest neighbors from exhausting
the candidate budget. This rebuild can take time and lock writes on a large
installation; schedule a maintenance window. Downgrade restores the previous
HNSW index and removes the history indexes without dropping application tables.

Both clients now default to **buffalo_l** regardless of CPU/GPU availability.
Previously CPU clients defaulted to buffalo_s and GPU clients to buffalo_l,
which silently mixed incompatible embedding spaces. For an existing deployment
using buffalo_s, explicitly set `FACE_MODEL_NAME=buffalo_s` on **every** device.
If models were mixed, re-enroll affected people using one consistent model.
Hardware selection changes providers/detector resolution, never the model space.

`SQL_ECHO` now controls SQL logging independently of DEBUG and defaults to false;
turning it on can log biometric values. The unused `SECRET_KEY` setting and its
unrelated startup requirement were removed; API authentication still requires
`API_KEY` when DEBUG is false. Explicit wildcard CORS origins are also rejected
in production, matching the documented policy. The redundant logger factory and import-time log
file handler were removed; the host (for example Uvicorn) owns logging handlers.

If the server sits behind a proxy on loopback, that proxy must not route public
traffic to the local dashboard/script endpoints. Peer-address checks deliberately
do not trust forwarded headers. WebSocket clients on remote devices send the
API key in `X-API-Key`; the camera client does this automatically.

## Performance evidence

A local comparison used the original Git HEAD and the changed code, separate
fresh databases, 1,000 deterministic synthetic 512-dimensional face vectors,
five recognition warmups, and 80 measured calls per path. SQL logging was disabled
in **both** runs; this isolates query/transaction changes from logging overhead.
The measured calls include database session acquisition/cleanup. History fetches
30 records and their person details; it does not include browser rendering.

| Path | Original median / p95 | Changed median / p95 | SQL statements |
| --- | --- | --- | --- |
| Recognition | 6.223 / 7.684 ms | 3.867 / 4.861 ms | 2 -> 1 |
| First check-in | 5.695 / 7.773 ms | 4.057 / 6.925 ms | 2 -> 1 |
| History (30 records) | 7.687 / 9.551 ms | 3.034 / 4.316 ms | 2 -> 1 |

To repeat on a fresh, disposable `attendance_benchmark_*` database:

```sh
DATABASE_URL=postgresql+asyncpg://user@127.0.0.1:5432/attendance_benchmark_run \
  python scripts/benchmark_hot_paths.py --output benchmark.json
```

The benchmark refuses other database naming patterns and expects an empty
application schema. Use `--checkout /path/to/original-source` to compare a
baseline with the same interpreter and dependencies. These measurements show
local improvements, not production throughput or a guarantee of global optimality.
HNSW is approximate; recall/latency tradeoffs still depend on the dataset and
`HNSW_EF_SEARCH`. Measure real camera load and database size before retuning it.

On the camera side, each captured frame is consumed once, inference waits for a
fresh frame, per-track requests cannot overlap, and at most two recognition jobs
are admitted at once. Worker HTTP connections are reused. WebSocket queue updates
run on their owner event loop and retain only the latest pending frame. These
resource bounds are covered by synthetic tests; physical camera/GPU throughput
has not been measured in this cloud environment.


## Container development

Compose waits for Redis health before starting the app. For API requests through
a published container port, set `LOCAL_ONLY=false` in `.env`; the default for
Compose is false when unset. A copied `.env.example` may explicitly set it true,
so review that setting. The local dashboard and child-process controls remain
restricted to loopback peers and are intended for the native local workflow,
not access through a Docker-published port. Redis is only published on host
loopback. Container CI also checks database health, not just API liveness.
