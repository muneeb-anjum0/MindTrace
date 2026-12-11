# Architecture

MindTrace is a local-first modular monolith. API and Streamlit presentation
layers call application services; domain logic remains independent of FastAPI,
SQLAlchemy, Streamlit and llama.cpp.

```mermaid
flowchart TD
  CLI[CLI] --> Application[Application services]
  Dashboard[Streamlit dashboard] --> API[FastAPI JSON API]
  API --> Application
  Application --> Discovery[Model discovery service]
  Application --> Experiments[Experiment service]
  Discovery --> Persistence[Persistence repositories]
  Experiments --> Planner[Deterministic planner]
  Planner --> Mutations[Versioned mutation strategies]
  Experiments --> Dataset[Versioned JSONL datasets]
  Experiments --> Queue[Transactional task queue]
  Queue --> DB[(SQLite)]
  Worker[Sequential experiment worker] --> Queue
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

Experiment specifications are strictly validated before planning. Plans
snapshot the dataset and full model fingerprints, derive model-specific task
IDs and common paired inference seeds deterministically, enforce inference/time
budgets, and persist a complete task schedule before execution. The worker claims tasks
transactionally from SQLite, persists inference responses before evaluation,
and retries evaluation from the stored response without repeating inference.
Model loading remains sequential by default. Exact prompts, generation
settings, evaluator and mutation versions, execution order, and per-request
runtime configuration are captured for reproducibility.
Planner task identities are deterministic; persisted execution IDs are
cryptographically namespaced by experiment so replay creates a distinct run
without duplicating globally shared, content-addressed prompt variants.

Persistence initialization verifies the current Alembic revision and fails with
an actionable migration command when the schema is missing or outdated.
Runtime reuse is allowed only after `/props` confirms the requested model path.
Statistics report measured durations separately from estimates; unknown
measurements remain null. Accuracy intervals resample independent case
clusters, and paired comparisons aggregate repetitions within cases before
case-level exact sign tests. Holm adjustment covers the reported test family.
Generated responses and imported dataset content are treated as untrusted data
and are never executed. API writes require same-origin requests when an Origin
header is present, enforce request-size limits, return structured errors with
request IDs, and rely on persistent idempotency keys for experiment submission.
