# Architecture

MindTrace runs locally as an API, a worker and a React dashboard. They
share one Python package. The domain code defines the state rules without
importing FastAPI, SQLAlchemy, React or llama.cpp.

```mermaid
flowchart TD
  CLI[CLI] --> Application[Application services]
  Dashboard[React dashboard] --> API[FastAPI JSON API]
  API --> Application
  Application --> Discovery[Model discovery service]
  Application --> Experiments[Experiment service]
  Discovery --> Persistence[Persistence repositories]
  Experiments --> Planner[Deterministic planner]
  Planner --> Mutations[Versioned mutation strategies]
  Experiments --> Dataset[Versioned JSONL datasets]
  Experiments --> Queue[Transactional task queue]
  Queue --> DB[(SQLite)]
  Worker[Adaptive experiment worker] --> Queue
  CLI --> Worker
  Worker --> Evaluators[Evaluation registry]
  Worker --> Runtime[llama.cpp adapter]
  Worker --> RequestSnapshot[Exact prompt and runtime request snapshot]
  Runtime --> Server[llama-server]
  Server --> GGUF[Local GGUF]
  Runtime --> Identity[GET /props model identity]
  Persistence --> DB
  Evaluators --> Results[Evaluation results and statistics]
  Results --> CaseClusters[Case-cluster bootstrap and exact sign tests]
  CaseClusters --> ModelPairing[Matched cross-model comparisons]
  Results --> Manifest[Immutable experiment manifest]
  Results --> Export[Safe JSON and CSV exports]
  Results --> Markdown[Markdown report exports]
  Migration[Alembic migrations] --> DB
```

Before a run starts, the planner validates the specification and saves the dataset, model fingerprints, prompts, seeds and task schedule. It checks the inference and time budgets at this point. Task identities are deterministic within a plan; stored execution IDs also include the experiment identity so replay creates a separate run.

The worker claims tasks transactionally and runs them with a resource-limited number of inference slots. It closes the write transaction before inference, then saves the response before evaluation. If evaluation fails and can be retried, the worker uses that saved response. Exact prompts, execution order, generation settings and methodology versions stay attached to the run.

Startup checks the Alembic revision and asks for a migration if the database is missing or outdated. Reusing a llama.cpp server requires `/props` to confirm the requested model path.

Statistics keep missing measurements as null. Accuracy intervals resample cases, and paired comparisons combine repetitions within each case before running an exact sign test. Holm adjustment covers the reported test family. See [statistical methodology](statistical-methodology.md) for the definitions.

The API checks request sizes and origins, returns request IDs with errors and uses persistent idempotency keys to handle repeated submissions. Dataset content and model responses are stored as data and never executed. These checks are described in [security](security.md).

## Boundaries and tradeoffs

The domain package contains state-transition rules and plain values. The
experiments package prepares inputs, builds plans, orchestrates execution and
reports results. Persistence owns SQLAlchemy records and transactions. The
runtime adapter owns HTTP requests and processes it starts. API, CLI and
dashboard code translate these operations into user-facing workflows.

The API never performs experiment inference inline. It validates and persists
work; the worker claims it separately. SQLite is sufficient for this supported
single-user workload and avoids another local service. A worker holds the inference lease and can use multiple inference slots. Distributed execution is not supported.

React renders the guided workflow in the browser. Its API client
behavior and canvas-based tables limit layout customization. FastAPI gives the
UI a typed HTTP boundary. SQLAlchemy provides repository queries; Alembic is
the only schema-upgrade mechanism. NumPy/SciPy handle the implemented
case-level analysis, and Plotly presents the recorded values. The native
llama.cpp runtime remains a separate, trusted dependency.

## Verification pipeline

```mermaid
flowchart LR
    Push[Push or pull request] --> Checkout[Checkout and install uv]
    Checkout --> Python[Install Python 3.12]
    Python --> Sync[Sync locked dependencies]
    Sync --> Migration[Upgrade database and check schema drift]
    Migration --> Quality[Ruff format, Ruff lint and strict Mypy]
    Quality --> Tests[Portable tests and coverage threshold]
    Tests --> Wheel[Build wheel]
    Wheel --> Install[Install wheel in isolated environment]
    Install --> Smoke[Run installed migration and CLI help]
```

CI uses generated fixtures. Real-model tests require local model paths and are
opt-in, so a passing CI run does not verify the installed llama.cpp binary or
GPU performance. The steps are in the [workflow file](../.github/workflows/ci.yml).
