# Architecture

Phase 1 establishes a modular monolith with separate domain, discovery, inference, persistence, API and CLI boundaries.

```mermaid
flowchart TD
  CLI[CLI] --> App[Application services]
  API[FastAPI] --> App
  App --> Discovery[GGUF discovery]
  App --> Runtime[llama.cpp adapter]
  App --> DB[(SQLite)]
  Runtime --> Server[llama-server]
  Server --> GGUF[Local GGUF]
  Runtime --> Identity[GET /props model identity]
  Migration[Alembic migrations] --> DB
```

The domain package must not depend on infrastructure frameworks.

Persistence initialization verifies the current Alembic revision and fails with
an actionable migration command when the schema is missing or outdated.
Runtime reuse is allowed only after `/props` confirms the requested model path.
