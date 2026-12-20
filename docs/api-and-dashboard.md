# API and dashboard

The FastAPI service runs at `127.0.0.1:8000`, with interactive API docs at
`/api/v1/docs`. The React dashboard runs at `127.0.0.1:8501` by default. It calls the
API for data and actions; it does not open the database or model files.

After configuring `.env`, run `uv run python scripts/start-local.py` to migrate
and start the API, worker and dashboard together. Alternatively, apply migrations
and start the three processes in separate terminals:

```bash
uv run mindtrace db upgrade
uv run mindtrace serve
uv run mindtrace worker start
uv run mindtrace dashboard
```

The dashboard uses the same origin for its API requests. The dashboard supports model discovery,
dataset JSONL validation/import, experiment planning and approval, idempotent
submission, lifecycle controls, result/statistics inspection and JSON, CSV or
Markdown downloads.

## Endpoint groups

- `GET /health/live` and `GET /health/ready`: process liveness and dependency
  readiness.
- `/api/v1/system`: version, migration, runtime, worker and available hardware
  status.
- `/api/v1/models`: paginated registry, configured-directory discovery and
  model runtime validation.
- `/api/v1/datasets`: list and inspect snapshots; validate or import JSONL.
- `/api/v1/experiments`: plan, idempotently submit, list, inspect, pause,
  resume, cancel and fingerprint- and methodology-checked replay.
- `/api/v1/experiments/{id}/results`, `/statistics`, `/manifest` and `/export`:
  inspect outputs, report statistics, retrieve the immutable manifest and
  download JSON/CSV/Markdown exports limited to 10,000 task rows.

Experiment creation requires an `Idempotency-Key` header. Repeating the same
key and request returns the existing experiment; using that key for a different
request returns HTTP 409. API request and dataset body limits are documented in
the [security guide](security.md). A successful submission only queues work;
the worker performs inference outside the HTTP request and the experiment
remains durable across API and worker restarts.

The API is a single-user local service without authentication. Keep the
loopback bind; Host validation rejects non-loopback names. See
[worker lifecycle](worker-lifecycle.md) for lease and recovery guarantees.

## Dashboard workflow

Use New test to select models and questions, adjust run settings and review the submission. Results lists saved runs and shows progress, individual answers, model scores and the run timeline.
