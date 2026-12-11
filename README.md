# MindTrace

MindTrace is a local-first LLM behavioral experimentation platform. It discovers local GGUF models and provides a foundation for controlled, reproducible behavioral experiments.

## Current capabilities

MindTrace provides a local-first API and Streamlit dashboard around its
reproducible experiment engine. It includes versioned JSONL datasets,
deterministic experiment planning, durable task execution, local inference,
evaluation, statistical analysis, manifests, replay and JSON/CSV/Markdown
exports. See [the Phase 2 guide](docs/phases/phase-02.md) for the preserved
experiment methodology and [the Phase 3 report](docs/phases/phase-03.md) for
the application workflow. See the current [release-readiness checklist](docs/release-readiness.md)
and [known limitations](docs/known-limitations.md); earlier phase reports are historical.

## Requirements

- Fedora Linux or another supported Linux environment
- Python 3.12
- `uv`
- Optional llama.cpp server for real local inference
- NVIDIA CUDA runtime and compatible llama.cpp build for GPU inference

## Quick start

Copy `.env.example` to `.env` and edit the model directory and runtime binary
paths for your machine before running discovery.

```bash
./scripts/bootstrap.sh
uv run mindtrace doctor
uv run mindtrace db upgrade
uv run mindtrace models discover
uv run mindtrace models list
uv run mindtrace runtime status
```

After configuring `.env`, start all three local processes with:

```bash
uv run python scripts/start-local.py
```

The launcher upgrades the database, starts the API, worker and dashboard, and
stops the processes it owns on Ctrl-C. Alternatively, start them in separate terminals:

```bash
uv run mindtrace serve
uv run mindtrace worker start
uv run mindtrace dashboard
```

By default, the API is available at `http://127.0.0.1:8000`, the dashboard at
`http://127.0.0.1:8501`, and API documentation at
`http://127.0.0.1:8000/api/v1/docs`. Keep both services bound to loopback; the
API does not provide user authentication. See the
[API and dashboard guide](docs/api-and-dashboard.md).

## Plan and run an experiment

First register a local GGUF model with `mindtrace models discover` and
`mindtrace models list`. Copy
[`configs/examples/phase2-smoke.yaml`](configs/examples/phase2-smoke.yaml),
replace its placeholder with a registered model ID, then plan and create the
experiment:

```bash
uv run mindtrace experiment plan configs/examples/phase2-smoke.yaml
uv run mindtrace experiment create configs/examples/phase2-smoke.yaml
uv run mindtrace experiment list
```

Run the created experiment by ID, then inspect its statistics and immutable
manifest or export its results:

```bash
uv run mindtrace experiment run <EXPERIMENT_ID>
uv run mindtrace experiment stats <EXPERIMENT_ID>
uv run mindtrace experiment manifest <EXPERIMENT_ID>
uv run mindtrace experiment export <EXPERIMENT_ID> results.json --format json
```

The bundled dataset is `core@1.0.0` and is available without an import step.
Imported datasets are validated and snapshotted before experiment creation.
Experiments default to one sequential worker and enforce workload limits.

## Environment

Copy `.env.example` to `.env` and configure model directories, the llama.cpp server URL or binary path, GPU offloading and context limits.
The checked-in defaults do not assume any machine-specific model directory;
replace the `/path/to/models` placeholder in the example. For the models on
this machine, configure the `MINDTRACE_MODEL_DIRS` list to include the desired
local model directory.

For CUDA-enabled llama.cpp binaries that require CUDA 12 libraries, install the
optional runtime dependencies with `uv sync --locked --extra cuda`.

## Persistence

MindTrace uses SQLite with foreign-key enforcement and WAL mode. Alembic is the
authoritative schema mechanism; use `mindtrace db upgrade` to apply migrations
before persistence commands. The command is also available in built packages.
Generated databases are stored under `data/` and are ignored by Git.

```bash
uv run alembic upgrade head
```

## Interpretation and reproducibility

See [statistical methodology](docs/statistical-methodology.md) for matching,
coverage and uncertainty, and [benchmark observations](docs/benchmarks.md)
for measured, small-sample CPU and CUDA results. Historical experiments without
verified methodology versions are retained but cannot be resumed or replayed
as methodologically equivalent. Small smoke tests do not establish model superiority.
