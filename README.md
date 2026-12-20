# MindTrace

Compare local GGUF language models on the same questions and prompt variations. MindTrace saves settings, responses and scores for each run.

![MindTrace model and question selection](docs/screenshots/mindtrace-workspace.png)

## Quick start

Install [uv](https://docs.astral.sh/uv/) for Python dependency management, plus Node.js and npm for the dashboard. On Linux, from the repository root

```bash
uv sync --locked
npm ci --prefix frontend && npm run build --prefix frontend
cp -n .env.example .env
```

Set `MINDTRACE_MODEL_DIRS` in `.env` to your GGUF directory and configure `MINDTRACE_LLAMA_SERVER_BINARY` to your llama.cpp server executable. Then start everything

```bash
uv run python scripts/start-local.py
```

Open http://127.0.0.1:8501. Select models and questions, review the settings, and start a run. The launcher applies migrations and starts the API, worker and dashboard. Real inference requires a compatible llama.cpp runtime and local model files.

## What you get

| Example question | Expected answer |
| --- | --- |
| What is the chemical formula for water? | H2O |
| Which planet is called the Red Planet? | Mars |

The included `datasets/seed/core-v1.jsonl` provides starter questions. Compare results by model and inspect individual answers in Results. Accuracy excludes answers that cannot be scored clearly.

## How it works

```mermaid
flowchart LR
  UI[React dashboard / CLI] --> API[FastAPI / application]
  API --> DB[(SQLite queue and results)]
  Worker[Worker with adaptive concurrency] <--> DB
  Worker --> Runtime[llama.cpp]
```

Python handles planning, evaluation and durable execution. React and TypeScript provide the dashboard. SQLite stores runs and Alembic manages schema changes. Worker concurrency depends on available resources and runtime constraints.

## More

- [Setup and CLI](docs/README.md)
- [Scoring methodology](docs/statistical-methodology.md)
- [Benchmarks and hardware](docs/benchmarks.md)
- [Architecture and recovery](docs/architecture.md)
- [API and dashboard](docs/api-and-dashboard.md)

Keep services on loopback and use trusted model files. The local API has no authentication.

Licensed under [GPL-3.0-only](LICENSE).
