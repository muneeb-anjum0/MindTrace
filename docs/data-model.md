# Data model

Phase 1 persists models, runtime configurations, inference requests/responses,
execution telemetry and application events.

```mermaid
erDiagram
  MODELS {
    string id PK
    string path
    string fingerprint
  }
  INFERENCE_REQUESTS {
    string id PK
    string model_id FK
    text prompt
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
  INFERENCE_REQUESTS ||--o{ INFERENCE_RESPONSES : produces
  INFERENCE_REQUESTS ||--o{ EXECUTION_TELEMETRY : records
  RUNTIME_CONFIGURATIONS {
    int id
    string server_url
    string runtime_version
    int gpu_layers
  }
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
