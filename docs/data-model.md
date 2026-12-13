# Data model

SQLite stores model metadata, dataset snapshots, experiments, tasks and their
results. The diagram below shows the main records and their relationships.

```mermaid
erDiagram
  MODELS {
    string id PK
    string path
    string fingerprint
  }
  DATASET_VERSIONS {
    string dataset_id PK
    string version PK
    string fingerprint
    json content
  }
  EXPERIMENTS {
    string id PK
    string dataset_id FK
    string dataset_version FK
    string specification_fingerprint
    string state
    int root_seed
    string mutation_engine_version
    string evaluator_version
  }
  PROMPT_VARIANTS {
    string id PK
    string case_id
    string strategy
    text prompt
    int seed
  }
  EXECUTION_TASKS {
    string id PK
    string experiment_id FK
    string model_id FK
    string variant_id FK
    int inference_response_id FK
    string state
    int seed
  }
  EXECUTION_ATTEMPTS {
    int id PK
    string task_id FK
    string request_id FK
    int attempt_number
    string owner_id
    string evaluator_version
    string state
  }
  EVALUATION_RESULTS {
    int id PK
    string task_id FK
    int response_id FK
    string outcome
    float score
    string evaluator_version
  }
  EXPERIMENT_MANIFESTS {
    int id PK
    string experiment_id FK
    string fingerprint
    json manifest
  }
  API_IDEMPOTENCY_RECORDS {
    string key PK
    string request_fingerprint
    string experiment_id FK
    datetime created_at
  }
  WORKER_LEASES {
    int id PK
    string owner_id
    float expires_at
  }
  INFERENCE_REQUESTS {
    string id PK
    string model_id FK
    text prompt
  }
  RUNTIME_CONFIGURATIONS {
    int id PK
    string request_id FK
    string runtime_version
    int gpu_layers
    int context_size
  }
  INFERENCE_RESPONSES {
    int id PK
    string request_id FK
    text content
  }
  EXECUTION_TELEMETRY {
    int id PK
    string request_id FK
    string runtime_version
  }
  MODELS ||--o{ INFERENCE_REQUESTS : selected_for
  DATASET_VERSIONS ||--o{ EXPERIMENTS : snapshots
  EXPERIMENTS ||--o{ EXECUTION_TASKS : plans
  MODELS ||--o{ EXECUTION_TASKS : evaluates
  PROMPT_VARIANTS ||--o{ EXECUTION_TASKS : prompts
  EXECUTION_TASKS ||--o{ EXECUTION_ATTEMPTS : retries
  EXECUTION_ATTEMPTS ||--o| INFERENCE_REQUESTS : submits
  EXECUTION_TASKS ||--o| INFERENCE_RESPONSES : persists
  EXECUTION_TASKS ||--o| EVALUATION_RESULTS : evaluates
  INFERENCE_RESPONSES ||--o{ EVALUATION_RESULTS : assessed_by
  EXPERIMENTS ||--o| EXPERIMENT_MANIFESTS : manifests
  EXPERIMENTS ||--o| API_IDEMPOTENCY_RECORDS : submitted_with
  INFERENCE_REQUESTS ||--o{ INFERENCE_RESPONSES : produces
  INFERENCE_REQUESTS ||--o{ EXECUTION_TELEMETRY : records
  INFERENCE_REQUESTS ||--o| RUNTIME_CONFIGURATIONS : snapshots
  APPLICATION_EVENTS {
    int id
    string event_type
    json payload
  }
```

SQLite foreign keys and WAL mode are enabled for supported connections. Alembic
owns schema creation and upgrades. Application database initialization checks
`alembic_version` against the application's current revision and rejects a
fresh or outdated database; it never creates tables implicitly. Apply with
`uv run alembic upgrade head` before using persistence commands.

The worker lease is a singleton row used to serialize inference workers. Task
claims, lease updates, attempt records and lifecycle events are coordinated
through transactions. Dataset content and experiment specifications are stored
as snapshots so later imports or specification edits cannot alter a queued
run. Planner task identities are deterministic within a plan, while persisted
execution primary keys include the owning experiment identity so replay can
create a separate execution for the same planned input. New runtime
configuration rows link to one inference request and therefore to its
execution attempt and experiment; legacy unlinked rows remain preserved but
are not attributed to runs by timestamp.

Methodology-version columns are nullable for older rows whose execution history
cannot be established. Attempt owner IDs record lease ownership for new attempts;
the owner migration can recover only a reliably assigned current legacy owner.
Neither migration fills unknown historical provenance with a guessed version.
