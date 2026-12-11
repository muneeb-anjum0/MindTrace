# Architecture

MindTrace is a local-first modular monolith. Phase 2 adds an experiment engine
while keeping domain logic independent of FastAPI, SQLAlchemy and llama.cpp.

```mermaid
flowchart TD
  CLI[CLI] --> Discovery[Model discovery service]
  CLI --> Experiments[Experiment service]
  API[FastAPI] --> Discovery
  Discovery --> Persistence[Persistence repositories]
  Experiments --> Planner[Deterministic planner]
  Planner --> Mutations[Versioned mutation strategies]
  Experiments --> Dataset[Versioned JSONL datasets]
  Experiments --> Queue[Transactional task queue]
  Queue --> DB[(SQLite)]
  Worker[Sequential experiment worker] --> Queue
  Worker --> Evaluators[Evaluation registry]
  Worker --> Runtime[llama.cpp adapter]
  Runtime --> Server[llama-server]
  Server --> GGUF[Local GGUF]
  Runtime --> Identity[GET /props model identity]
  Persistence --> DB
  Evaluators --> Results[Evaluation results and statistics]
  Results --> Manifest[Immutable experiment manifest]
  Results --> Export[Safe JSON and CSV exports]
  Migration[Alembic migrations] --> DB
```

Experiment specifications are strictly validated before planning. Plans
snapshot the dataset and full model fingerprints, derive task IDs and
per-inference seeds deterministically, enforce inference/time budgets, and
persist a complete task schedule before execution. The worker claims tasks
transactionally from SQLite, persists inference responses before evaluation,
and retries evaluation from the stored response without repeating inference.
Model loading remains sequential by default.

Persistence initialization verifies the current Alembic revision and fails with
an actionable migration command when the schema is missing or outdated.
Runtime reuse is allowed only after `/props` confirms the requested model path.
Statistics report measured durations separately from estimates; unknown
measurements remain null. Generated responses and imported dataset content are
treated as untrusted data and are never executed.
