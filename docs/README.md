# Setup and CLI

Follow the [README quick start](../README.md#quick-start) to install and launch the dashboard.

## CLI and development

```bash
uv run mindtrace --help
uv run mindtrace db upgrade
uv run mindtrace worker start
```

Run the worker in a separate terminal when starting the API with `uv run mindtrace serve`. The dashboard command is `uv run mindtrace dashboard`. The launcher manages all three for normal use.

## Checks

```bash
uv run ruff check .
uv run mypy
uv run pytest
npm run check --prefix frontend
npm test --prefix frontend
```

See [API and dashboard](api-and-dashboard.md), [architecture](architecture.md) and [methodology](statistical-methodology.md).
