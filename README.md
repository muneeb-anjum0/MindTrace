# MindTrace

MindTrace is a local-first platform for studying how language-model answers change under controlled prompt interventions. It records the inputs, execution history and evaluation methodology needed to inspect and repeat an experiment. It is intended for a single researcher using trusted local GGUF models; it is not a chatbot or a general-purpose model leaderboard.

The engineering problem is to compare model behavior without losing track of which dataset, prompt, model file, generation settings and evaluation rules produced a result. MindTrace combines a deterministic planner, a durable SQLite task queue, a local llama.cpp adapter and conservative task-specific evaluators. The API and dashboard expose those components without performing inference inside HTTP requests.

## What it does

- Discovers configured local GGUF files and records model metadata and fingerprints.
- Validates versioned JSONL datasets and snapshots cases for experiments; a 48-case seed dataset is bundled.
- Plans baseline and supported prompt interventions with workload limits, paired seeds and reproducible task identities.
- Executes tasks sequentially with a lease-protected worker, bounded retries and recovery after interruptions.
- Evaluates answers using curated criteria and distinguishes correct, incorrect, ambiguous, unparseable and unsupported outcomes from execution failures.
- Provides a local API, CLI and Streamlit dashboard for planning, monitoring, lifecycle control, results, statistics, replay and exports.
- Generates immutable experiment manifests and JSON, CSV and Markdown exports. API exports are limited to 10,000 task rows.

See [API and dashboard](docs/api-and-dashboard.md) for the available controls and endpoints. The dashboard is an API client, not a database client.

## Dashboard

![MindTrace dashboard showing system status, registered models, dataset and experiment builder](docs/screenshots/dashboard-overview.png)

The overview shows a historical local registry and the bundled dataset. The
historical `verified-gpu` label shown here was inferred from requested settings;
it is not evidence of device offload. Current direct inference records generic
model compatibility instead.

![Experiment builder with selected models, cases and generation settings](docs/screenshots/experiment-builder.png)

The builder prepares a controlled experiment. [More screenshots](docs/dashboard-screenshots.md)
show a completed historical run, response inspection, statistics and exports.
These screenshots illustrate the interface; their small samples are not a model ranking.

## Architecture and execution

```mermaid
flowchart LR
    User --> CLI
    User --> Dashboard
    Dashboard --> API[Local API]
    CLI --> Service[Experiment service]
    API --> Service
    Service --> Planner[Dataset and task planner]
    Planner --> SQLite[(SQLite queue and snapshots)]
    Worker[Sequential worker] --> SQLite
    Worker --> Runtime[llama.cpp server]
    Runtime --> Model[Trusted local GGUF]
    Worker --> Evaluation[Task-specific evaluation]
    Evaluation --> SQLite
    SQLite --> Reports[Statistics, manifest and exports]
```

An experiment snapshots its dataset, selected model fingerprints, settings, prompts and seed schedule before work starts. The worker claims tasks transactionally under a singleton lease and verifies model and dataset identity before inference. It stores an inference response before evaluating it, so an evaluation retry can reuse that response. Expired leases and stale owners are fenced; interrupted inference may run again, so execution is not exactly once. See [worker lifecycle](docs/worker-lifecycle.md) and [architecture](docs/architecture.md).

The modular monolith uses Python, FastAPI, Streamlit, SQLAlchemy, Alembic,
SQLite, NumPy and SciPy, with llama.cpp as a separately installed inference
runtime. SQLite keeps the single-user deployment self-contained; the API and
durable worker keep long-running inference outside request handlers.

## Evaluation and reproducibility

Evaluators use case-specific ground truth rather than treating answer substrings as sufficient evidence. Accuracy excludes ambiguous, unparseable, unsupported and failed tasks; coverage and exclusions are reported separately. Paired comparisons use matched cases, generation settings and seeds, aggregate repetitions by case, and report case-cluster intervals and adjusted sign-test p-values where applicable. Small samples may be uninformative.

Paraphrase interventions require researcher-curated replacement text; the researcher must verify that meaning and the answer are preserved. Model files and methodology versions are checked on execution and replay. Historical runs with unknown or incompatible methodology cannot be resumed or replayed as equivalent. Common seeds support matching but do not guarantee identical output across devices or runtime versions. See [statistical methodology](docs/statistical-methodology.md).

## Install and start

Requirements are Python 3.12, [uv](https://docs.astral.sh/uv/) and a separately installed llama.cpp server for real inference. GPU use additionally requires a compatible CUDA build and libraries. Linux is the supported local environment.

```bash
cp .env.example .env
# Edit .env: set model directories and the local llama-server binary or URL.
./scripts/bootstrap.sh
uv run mindtrace doctor
uv run mindtrace models discover
uv run mindtrace models list
uv run mindtrace runtime status
uv run python scripts/start-local.py
```

The launcher applies migrations and starts the API, worker and dashboard; Ctrl-C stops its owned processes. The default dashboard is `http://127.0.0.1:8501`, API `http://127.0.0.1:8000`, and API reference `http://127.0.0.1:8000/api/v1/docs`. Alternatively run `uv run mindtrace db upgrade`, then `uv run mindtrace serve`, `uv run mindtrace worker start`, and `uv run mindtrace dashboard` in separate terminals. The optional CUDA Python dependencies can be installed with `uv sync --locked --extra cuda` when required by the chosen native build.

## CLI and API example

Copy [the example specification](configs/examples/phase2-smoke.yaml), replace its model ID with one from `mindtrace models list`, and use the copy:

```bash
uv run mindtrace experiment plan experiment.yaml
uv run mindtrace experiment create experiment.yaml
uv run mindtrace experiment list
EXPERIMENT_ID=replace-with-created-experiment-id
uv run mindtrace experiment run "$EXPERIMENT_ID"
uv run mindtrace experiment stats "$EXPERIMENT_ID"
uv run mindtrace experiment manifest "$EXPERIMENT_ID"
uv run mindtrace experiment export "$EXPERIMENT_ID" results.json --format json
```

For a running local API, `curl http://127.0.0.1:8000/health/live` checks liveness and `curl http://127.0.0.1:8000/api/v1/models` lists registered models. API experiment submission requires an `Idempotency-Key`; see the [API guide](docs/api-and-dashboard.md) for lifecycle and replay endpoints.

## Measurements and checks

On one documented local machine with Qwen3VL-4B Q4, three warm requests had median latencies of **1.650 s on CPU** and **0.211 s on CUDA**. The native builds differed and the sample is too small for a general speedup claim. See [benchmarks](docs/benchmarks.md) for hardware, startup, throughput, persistence measurements and limitations.

Portable checks run with `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy` and `uv run pytest --cov=mindtrace --cov-report=term`. Real-model tests are opt-in. GitHub Actions also checks migrations, schema drift, wheel building and isolated installation. See the [release record](docs/release-readiness.md) for current verification and decision.

## Security and scope

This is an unauthenticated, single-user local service: keep the API, dashboard and runtime on loopback. Use trusted local GGUF files and trusted native runtime binaries; untrusted GGUF parsing and RPC use are outside the supported security boundary. The locally reviewed runtime source revisions contain fixes for two published GGUF advisories, but installed binary provenance and the CUDA RPC build configuration were not fully established. See [security](docs/security.md) and [known limitations](docs/known-limitations.md). No cloud inference, multi-user access or managed service deployment is provided.
