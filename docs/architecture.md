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
```

The domain package must not depend on infrastructure frameworks.
