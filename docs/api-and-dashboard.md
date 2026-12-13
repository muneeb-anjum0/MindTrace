# API and dashboard

MindTrace exposes the application through a local FastAPI service. By default
it binds to `127.0.0.1:8000`; OpenAPI documentation is available at
`/api/v1/docs`. The Streamlit dashboard binds to `127.0.0.1:8501` and uses the
API rather than opening the database or model files directly.

After configuring `.env`, run `uv run python scripts/start-local.py` to migrate
and start the API, worker and dashboard together. Alternatively, apply migrations
and start the three processes in separate terminals:

```bash
uv run mindtrace db upgrade
uv run mindtrace serve
uv run mindtrace worker start
uv run mindtrace dashboard
```

The dashboard API base URL defaults to `http://127.0.0.1:8000` and can be
overridden with `MINDTRACE_API_URL`. The dashboard supports model discovery,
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

## Research desk navigation and appearance

The dashboard has eight workspaces: Overview, Model Lab, Dataset Explorer,
Experiment Studio, Live Runs, Analysis, Response Explorer, and Exports & Replay.
Registry and dataset summaries appear only where they support the task.
Analysis uses light Plotly charts, with raw statistics retained in an advanced
expander. Response Explorer shows full prompts and responses in text panels.
Refresh is explicit, and lifecycle controls reflect the current API state.

Streamlit's native light theme is configured in `.streamlit/config.toml`.
The `mindtrace dashboard` launcher passes the same theme settings explicitly
so installed wheels and launches from another directory also default to light,
including when the operating system prefers dark appearance. Native widgets
own their surfaces and interaction states. Editorial CSS controls the masthead,
halftone ornament and rules; two narrow contrast adjustments keep multiselect
chips and disabled buttons readable. Plotly uses an explicit light template.

Visual acceptance on 2026-12-13 used an isolated synthetic experiment, the real
API and dashboard on dedicated ports, and browser captures of all eight pages.
The browser reported a dark system preference while computed app colors stayed
at `#FAF9F6` and `#171717`. Desktop checks used 1280×720 and 1440×900 viewports.
Dropdowns, multiselects, disabled lifecycle controls, tables, charts, code/JSON,
expanders, validation errors and export controls were inspected. This is a
focused acceptance check, not a formal accessibility certification. Streamlit
still supplies native widget spacing, toolbar, menus and canvas-based tables.
The [screenshot gallery](dashboard-screenshots.md) records which captures are
historical. Current light-theme capture export to repository files remains
outstanding; the old dark images are not the current dashboard design.
