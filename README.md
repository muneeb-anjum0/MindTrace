# MindTrace

MindTrace is a local application for studying how language-model answers change when the prompt changes. It connects controlled inputs to recorded model responses, task-specific evaluations and a repeatable experiment history.

The main question is practical: if two models give different answers, or one model changes its answer after a prompt intervention, what actually changed? MindTrace records the dataset, exact prompt, model-file fingerprint, generation settings, seed and evaluator version needed to investigate that question. It is a research workflow rather than a chat interface. Its output is a set of inspectable observations, not a universal model score.

The supported v0.1.0 setup is one user on Linux, trusted local GGUF models, a separately installed llama.cpp server, and services bound to loopback. The [release record](docs/release-readiness.md) contains the verification history and remaining limits.

## Why this project

Comparing a few chat responses is easy. Keeping the comparison controlled becomes harder when there are multiple models, prompt variants, retries and interrupted runs. A failed inference should not become an incorrect answer, and retrying an evaluation should not require generating a second response if the first response was saved.

MindTrace brings these concerns into one application. The planner records the intended work before execution. A durable worker performs that work outside HTTP requests. Evaluation and reporting use the saved records, so a result can be traced back to its inputs and execution attempt.

## Implemented capabilities

| Area | What is available |
| --- | --- |
| Inputs | Configured-directory GGUF discovery, metadata, SHA-256 fingerprints, versioned JSONL datasets and a bundled 48-case dataset |
| Planning | Strict JSON/YAML specifications, baseline and supported prompt interventions, common paired seeds, workload limits and explicit budget approval |
| Execution | Sequential local inference, task and worker leases, heartbeats, bounded retries, pause/resume/cancel and recovery after interruption |
| Evaluation | Curated exact, lexical, numeric, JSON, instruction, evidence and false-premise criteria with explicit non-binary outcomes |
| Analysis | Case-level accuracy, evaluation coverage, case-cluster intervals, matched comparisons and adjusted sign tests |
| Records | Immutable terminal manifests, checked replay, JSON/CSV/Markdown exports and request-linked runtime configuration |

## Dashboard

The dashboard is a Streamlit client of the local API. The current research-desk interface uses a native light theme, numbered editorial sections, focused page layouts and light Plotly charts. It keeps execution state separate from answer correctness.

| Workspace | Purpose |
| --- | --- |
| Overview | API and worker status, registry counts, recent experiments and quick actions |
| Model Lab | Discover configured model directories; search and sort model metadata and fingerprints |
| Dataset Explorer | Inspect versions and case previews; filter by category; validate and import JSONL |
| Experiment Studio | Select dataset, models and cases; set generation limits; review the backend plan; submit with an idempotency key |
| Live Runs | Inspect progress, task-state counts and recent outcomes; pause, resume or cancel; refresh explicitly |
| Analysis | Inspect accuracy, coverage, outcome charts, available intervals and matched-model evidence; expand raw statistics when needed |
| Response Explorer | Filter results and read full original/executed prompts, responses, expected answers and evaluator details |
| Exports & Replay | Download result artifacts, inspect the terminal manifest and request a fingerprint- and methodology-checked replay |

The [screenshot gallery](docs/dashboard-screenshots.md) distinguishes historical captures from the current redesign. Fresh light-theme captures have been inspected in a browser, but repository image export remains outstanding. The earlier dark screenshots are not presented here as the current interface.

## Architecture

MindTrace is a modular monolith with separate API, worker and dashboard processes. They share the application package; SQLite holds durable experiment state. The dashboard reads and writes through the API, and the worker talks to llama.cpp over HTTP.

```mermaid
flowchart LR
    Dashboard[Streamlit dashboard] --> API[FastAPI]
    CLI[Typer CLI] --> Services[Experiment services]
    API --> Services
    Services --> Planner[Planner and input snapshots]
    Planner --> DB[(SQLite)]
    Worker[Sequential worker] --> DB
    Worker --> Adapter[llama.cpp adapter]
    Adapter --> Runtime[Local llama-server]
    Runtime --> GGUF[Trusted GGUF file]
    Worker --> Evaluators[Task-specific evaluators]
    Evaluators --> DB
    Services --> Reports[Statistics, manifests and exports]
    Reports --> DB
```

### Technology choices

| Technology | Role and practical reason |
| --- | --- |
| Python 3.12 | One language for validation, inference orchestration, analysis and the UI; strict typing helps keep boundaries clear |
| FastAPI and Pydantic | Typed request/response schemas, input validation and generated OpenAPI documentation |
| Streamlit | Research forms, tables and result inspection without a separate JavaScript frontend; native widgets still constrain some visual behavior |
| SQLite | Durable local storage and a transactional task queue without a separate database service; the worker lease intentionally serializes inference |
| SQLAlchemy and Alembic | Repository queries, transactions and explicit schema upgrades that preserve existing records |
| llama.cpp | A local HTTP runtime for GGUF models, with CPU and compatible CUDA builds kept outside the Python package |
| NumPy and SciPy | Case-cluster resampling and exact sign tests, rather than treating repeated generations as independent cases |
| Plotly | Interactive scientific charts in the Analysis workspace |
| uv | Locked dependency management, Python environment setup, CLI execution and package builds |
| GitHub Actions | Portable checks, migration validation and installation of the built wheel in an isolated environment |

The [architecture guide](docs/architecture.md) explains the boundaries and the [data model](docs/data-model.md) shows the stored relationships.

## End-to-end execution

```mermaid
flowchart TD
    Discover[Discover and fingerprint model files] --> Inputs[Select a dataset version and cases]
    Inputs --> Validate[Validate the experiment specification]
    Validate --> Plan[Generate prompts, paired seeds and task identities]
    Plan --> Budget{Within budget or approved?}
    Budget -->|no| Reject[Reject the plan]
    Budget -->|yes| Persist[Persist snapshots and complete task plan]
    Persist --> Queue[Queue the experiment]
    Queue --> Claim[Worker claims a task under a lease]
    Claim --> Verify[Verify saved model and dataset identity]
    Verify --> Infer[Run inference or reuse a persisted response]
    Infer --> Evaluate[Evaluate with recorded methodology]
    Evaluate --> Record[Persist outcome and refresh experiment state]
    Record --> Report[Inspect statistics, manifest and exports]
```

The API submission returns a queued experiment ID. A worker must be running to perform inference. The CLI can also create a validated experiment and run it directly.

Inference executes outside database write transactions. The worker saves a successful response before evaluation. On an eligible evaluation retry, it reads that response rather than generating it again. Inference errors are recorded separately and retried according to the saved retry policy. An interrupted task can be reclaimed after lease expiry. If inference finished but its response was not committed, it may run again: this is not exactly-once execution.

Pause and cancellation are cooperative. A request already running can complete before the experiment reaches its final paused or cancelled state. See [worker lifecycle and recovery](docs/worker-lifecycle.md).

## Project structure

The important directories in this repository are:

```text
MindTrace/
├── .github/workflows/ci.yml       # Portable verification
├── .streamlit/config.toml         # Native light theme
├── configs/                       # Defaults reference and example specification
├── datasets/seed/core-v1.jsonl    # Bundled cases
├── docs/                          # Design, methodology, verification and history
├── migrations/                    # Alembic environment and schema revisions
├── scripts/                       # Bootstrap, local launcher, doctor and benchmarks
├── src/mindtrace/
│   ├── api/                       # Routes, schemas, errors and request protection
│   ├── cli/                       # Typer commands
│   ├── config/                    # Environment-backed settings
│   ├── dashboard/                 # API-client UI and editorial presentation helpers
│   ├── domain/                    # State transitions and model values
│   ├── experiments/               # Datasets, specification, planner, worker and analysis
│   ├── inference/                 # GGUF discovery and llama.cpp adapter
│   └── persistence/               # SQLAlchemy records, repositories and task queue
├── tests/integration/             # Opt-in real-model checks
├── tests/unit/                    # Portable regression and workflow tests
├── pyproject.toml
└── uv.lock
```

The `data/`, `runtime/`, `artifacts/` and `logs/` paths used locally are ignored or generated. A fresh clone does not include model files, databases or a native inference binary.

## Installation and configuration

### Prerequisites

Use Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Real inference requires a trusted GGUF language model and a compatible llama.cpp server. A CUDA build also needs compatible NVIDIA drivers and the shared libraries expected by that build. MindTrace does not install or change system drivers.

```bash
git clone https://github.com/muneeb-anjum0/MindTrace.git
cd MindTrace
# Preserve an existing configuration.
if [ ! -e .env ]; then cp .env.example .env; fi
uv python install 3.12
uv sync --locked
```

Edit `.env` before discovery or inference. For an initial CPU setup, relevant settings are:

```dotenv
MINDTRACE_DATABASE_URL=sqlite:///./data/mindtrace.db
MINDTRACE_MODEL_DIRS=["/absolute/path/to/models"]
MINDTRACE_LLAMA_SERVER_BINARY=/absolute/path/to/llama-server
MINDTRACE_LLAMA_SERVER_URL=http://127.0.0.1:8080
MINDTRACE_LLAMA_SERVER_PORT=8080
MINDTRACE_GPU_LAYERS=0
MINDTRACE_HOST=127.0.0.1
MINDTRACE_PORT=8000
MINDTRACE_DASHBOARD_PORT=8501
```

Replace the example paths with existing local paths. Settings come from environment variables and `.env`; `configs/defaults.yaml` is a reference file, not an automatically loaded settings source. The committed `.env.example` requests GPU layers with `-1`, so set `0` explicitly when testing CPU inference.

The adapter can start the configured native binary or reuse an external server. Reuse requires `/props` to report the exact absolute model path. A healthy server with a different or unverifiable model is rejected. See [runtime integration](docs/inference-runtime.md).

For a CUDA-enabled native build that needs the optional NVIDIA Python libraries:

```bash
uv sync --locked --extra cuda
```

Configure `LD_LIBRARY_PATH` if that build cannot locate its required shared libraries. This is build-specific; installing the extra alone does not guarantee compatibility. Keep selecting `--extra cuda` when synchronizing that environment, since a plain sync may remove the optional packages. Requested GPU layers are not proof of actual offload.

### Migrate and start

```bash
uv run mindtrace db upgrade
uv run mindtrace doctor
uv run mindtrace models discover
uv run mindtrace models list
uv run python scripts/start-local.py
```

The launcher applies migrations and starts the API, worker and dashboard. Ctrl-C stops the process groups it owns. It does not terminate an externally owned inference server. `./scripts/bootstrap.sh` is an alternative environment/bootstrap command that installs Python dependencies, creates local output directories and applies migrations; it does not install llama.cpp or model files.

To run the processes separately, first apply migrations, then use a terminal for each command:

```bash
uv run mindtrace serve
uv run mindtrace worker start
uv run mindtrace dashboard
```

| Service | Default address |
| --- | --- |
| Dashboard | `http://127.0.0.1:8501` |
| API | `http://127.0.0.1:8000` |
| OpenAPI UI | `http://127.0.0.1:8000/api/v1/docs` |
| llama.cpp | `http://127.0.0.1:8080` |

If the API port changes, set `MINDTRACE_API_URL` when launching the dashboard separately. The combined launcher derives it from the configured API host/port unless explicitly overridden. See [the API and dashboard guide](docs/api-and-dashboard.md).

## Quick-start experiment

### Through the dashboard

1. Open Model Lab and discover the configured model directories.
2. Open Dataset Explorer and inspect `core@1.0.0`, or validate and import your own JSONL snapshot.
3. Open Experiment Studio. Choose a model and one case for a small smoke run, then set generation settings and a workload cap.
4. Select **Plan experiment**. The backend count and budget decision are authoritative. Review the plan and submit once with the displayed idempotency key.
5. Submission opens Live Runs for the returned experiment ID. Use **Refresh data** to observe progress. A worker must be running.
6. Inspect Analysis and Response Explorer. Use Exports & Replay after completion to download results or request a compatible replay.

### Through the CLI

```bash
uv run mindtrace models discover
uv run mindtrace models list --json
uv run mindtrace datasets inspect core 1.0.0 --json
cp configs/examples/phase2-smoke.yaml experiment.yaml
# Edit experiment.yaml: replace the model placeholder with a registered model ID.
uv run mindtrace experiment plan experiment.yaml --json
uv run mindtrace experiment create experiment.yaml
uv run mindtrace experiment list --json
EXPERIMENT_ID=replace-with-the-returned-id
uv run mindtrace experiment run "$EXPERIMENT_ID"
uv run mindtrace experiment status "$EXPERIMENT_ID" --json
uv run mindtrace experiment stats "$EXPERIMENT_ID" --json
uv run mindtrace experiment manifest "$EXPERIMENT_ID"
uv run mindtrace experiment export "$EXPERIMENT_ID" results.json --format json
```

The bundled dataset is available without importing it. Exports refuse to overwrite an existing file unless `--overwrite` is supplied. Runtime checks, model loading errors and missing migrations are surfaced rather than replaced with synthetic production results.

## API reference

These are the main routes. `/api/v1/docs` provides the schemas and complete reference while the API is running.

| Method | Path | Responsibility |
| --- | --- | --- |
| GET | `/health/live`, `/health/ready` | Process liveness and database readiness with runtime availability |
| GET | `/api/v1/system` | Software, database, runtime, worker and available hardware status |
| GET / POST | `/api/v1/models`, `/api/v1/models/discover` | List registered models or discover configured roots |
| GET / POST | `/api/v1/models/{id}`, `/api/v1/models/{id}/validate` | Inspect metadata or verify runtime model identity |
| GET | `/api/v1/datasets`, `/api/v1/datasets/{id}/{version}` | List versions and inspect case previews |
| POST | `/api/v1/datasets/validate`, `/api/v1/datasets/import` | Validate or register a JSONL snapshot |
| POST | `/api/v1/experiments/plan`, `/api/v1/experiments` | Plan or idempotently submit durable work |
| GET | `/api/v1/experiments`, `/api/v1/experiments/{id}` | List experiments or inspect progress |
| GET | `/api/v1/experiments/{id}/tasks`, `/events`, `/results` | Inspect tasks, events and answers; suffixes share the experiment prefix |
| POST | `/api/v1/experiments/{id}/pause`, `/resume`, `/cancel`, `/replay` | Lifecycle controls and checked replay; suffixes share the experiment prefix |
| GET | `/api/v1/experiments/{id}/statistics`, `/manifest`, `/export` | Analysis, terminal manifest and result downloads; suffixes share the experiment prefix |

For example:

```bash
curl http://127.0.0.1:8000/health/live
curl 'http://127.0.0.1:8000/api/v1/models?offset=0&limit=10'
```

Submission and replay require an `Idempotency-Key` header. Repeating the same request/key returns the existing experiment; reusing a key for different inputs returns a conflict. Export format is selected with `?format=json`, `csv` or `markdown`, and API exports are capped at 10,000 task rows. See [API behavior](docs/api-and-dashboard.md) for details.

## Evaluation methodology

| Outcome | Meaning |
| --- | --- |
| `correct` | The response meets the case's curated evaluation criteria |
| `incorrect` | A supported evaluator can classify the answer as wrong |
| `ambiguous` | The response cannot be conservatively resolved to one supported answer |
| `unparseable` | The required answer structure or value cannot be extracted |
| `unsupported` | The evaluator cannot apply the required criteria |

Execution failures have no evaluator outcome. A succeeded task means inference and evaluation completed, even when the answer is incorrect or ambiguous.

Accuracy uses binary outcomes only and averages within each case before averaging across cases. Evaluation coverage counts all evaluator outcomes divided by planned tasks. For example, two ambiguous outcomes give full evaluation coverage but no accuracy estimate. The summary field `completed` counts binary outcomes, not successfully executed tasks.

Answer extraction is intentionally conservative. `18 - 9 = 9` is ambiguous because the numeric evaluator does not parse arithmetic workings; an isolated `9` can be correct for that case. Some valid paraphrased false-premise rejections may also remain ambiguous. These limits are reported rather than hidden by changing historical scores.

Comparisons require matched cases, settings, repetitions and recorded seeds. Repetitions are clustered by case. The implementation uses 2,000 case-bootstrap replicates, exact sign tests and Holm adjustment across reported tests. Intervals are unavailable below two contributing cases and may be degenerate or weak with tiny samples. See [statistical methodology](docs/statistical-methodology.md) for definitions and assumptions.

## Reproducibility and replay

The saved record includes model fingerprints, a versioned dataset snapshot, specification fingerprint, exact generated prompts, root and per-task seeds, schedule order, generation settings and methodology versions. Request-linked runtime configuration and available telemetry describe what was observed; missing values remain null.

A terminal experiment has an immutable manifest. Replay checks current models, dataset content and recorded methodology before creating a separate queued run. Unknown, mixed or incompatible legacy methodology is rejected. Historical rows and stored manifests are preserved. Common seeds help control comparisons but cannot guarantee bit-identical responses across hardware or native runtime builds.

## Measured performance

The following observations were recorded on 2026-12-12 using an Intel Core 5 210H, RTX 5050 Laptop GPU with 8,151 MiB, driver 620.73.04, Fedora Linux and Python 3.12.16. The model was Qwen3VL-4B-Instruct Q4_K_M, with context 1,024, maximum 16 output tokens, temperature 0, top-p 1 and seed 2026. The prompt asked for the Red Planet through the completion endpoint. Three samples followed one warm-up.

| Measurement | CPU | CUDA |
| --- | ---: | ---: |
| Native build | `b1-64812a7` | `b1-1579b02` |
| Requested GPU layers | 0 | 99 |
| Cold startup, one observation | 2.321 s | 3.073 s |
| Warm request median | 1.650 s | 0.211 s |
| Completion tokens / full request time, median | 8.49 tokens/s | 75.70 tokens/s |

These are small exploratory observations with different runtime builds, not an isolated GPU speedup measurement or a model ranking. Throughput includes prompt processing and HTTP overhead. A separate CUDA smoke attributed 2,746 MiB GPU memory to the owned server process. See [benchmarks](docs/benchmarks.md) for ranges, synthetic application timings, recovery timings and reproduction commands.

## Tests and CI

At the dashboard milestone `d01fe19`, the portable suite passed **193 tests with 3 opt-in skips**, with **79.59% reported coverage** against the 70% CI threshold. Streamlit AppTest execution is not fully represented by dashboard source coverage. The suite includes input validation, evaluation boundaries, statistics, idempotent submission/replay, interruption recovery, stale-owner fencing, cancellation and dashboard navigation tests. Real-model tests are opt-in so portable CI does not need a GPU or machine-specific GGUF paths.

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest --cov=mindtrace --cov-report=term --cov-fail-under=70
uv run alembic check
uv build
```

Apply migrations before the schema check. GitHub Actions repeats these checks, builds the wheel and installs/migrates it in an isolated Python environment. [CI workflow](.github/workflows/ci.yml) and [release verification](docs/release-readiness.md) contain the details.

## Security and known limits

The API has no authentication. Keep the API, dashboard and inference server on loopback. Host checks, same-origin write checks and request limits reduce browser-origin risks but do not make the application safe to expose publicly. Use trusted model roots, GGUF files and native binaries.

The reviewed native source revisions include fixes for two GGUF advisories, but installed binary provenance and the CUDA bundle's RPC build configuration were not fully established. Untrusted GGUF parsing and RPC use are outside the supported workflow. Requested GPU layers are not proof of device execution, and old configuration-derived labels remain historical evidence only.

Inference is sequential, the worker runs in the foreground, and service supervision is not included. Statistical conclusions depend on curated cases, evaluator validity and matching coverage. See [security](docs/security.md) and [known limitations](docs/known-limitations.md).

## Documentation index

| Guide | Contents |
| --- | --- |
| [Architecture](docs/architecture.md) | Components, boundaries, design choices and CI flow |
| [API and dashboard](docs/api-and-dashboard.md) | Service startup, endpoints, eight workspaces and theme behavior |
| [Data model](docs/data-model.md) | Entity relationships, snapshots and migrations |
| [Inference runtime](docs/inference-runtime.md) | Model identity, owned/external servers, CPU/CUDA configuration and integration test |
| [Worker lifecycle](docs/worker-lifecycle.md) | States, leases, retries, interruption and cancellation |
| [Statistical methodology](docs/statistical-methodology.md) | Evaluator outcomes, denominators, uncertainty and provenance |
| [Benchmarks](docs/benchmarks.md) | Measured conditions, results, limits and reproduction |
| [Security](docs/security.md) | Local trust boundary and dependency/native advisory evidence |
| [Known limitations](docs/known-limitations.md) | Deployment, inference and scientific constraints |
| [Screenshot gallery](docs/dashboard-screenshots.md) | Capture provenance, current-image status and historical UI images |
| [Release readiness](docs/release-readiness.md) | Current checks and historical audit record |
| [Draft 0.1.0 release notes](docs/release-notes-0.1.0.md) | Prepared scope and publication status |
| [Phase 1](docs/phases/phase-01.md), [Phase 2](docs/phases/phase-02.md), [Phase 3](docs/phases/phase-03.md) | Historical implementation and verification milestones |
| [Engineering guidelines](AGENTS.md) | Repository workflow and implementation rules |
| [Changelog](CHANGELOG.md) | Recorded changes |

## Development history

Phase 1 established local GGUF discovery, runtime integration, persistence and the CLI. Phase 2 added versioned experiments, deterministic planning, durable execution, evaluation and statistics. Phase 3 exposed the workflow through the API and dashboard. Later acceptance work strengthened provenance, fencing, validation and reporting, then replaced the original dashboard with the eight-workspace light research desk. Phase reports retain their original measurements and are historical records, not the current release checklist.

## License and contributions

The repository currently has no `LICENSE` file or declared project license. Do not assume an open-source license grant. There is also no separate `CONTRIBUTING.md`; the existing project workflow is documented in [AGENTS.md](AGENTS.md), including main-only development, Conventional Commits and required checks. Licensing and a broader contribution policy remain decisions for the repository owner.
