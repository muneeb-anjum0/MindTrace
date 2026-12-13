# MindTrace

A local application for comparing language-model behavior under controlled prompt changes. Plan experiments, run GGUF models through llama.cpp, inspect responses and evaluation outcomes, and export reproducible records.

Built with **Python · FastAPI · Streamlit · SQLite · llama.cpp · NumPy/SciPy · Plotly**. Supports CPU inference and compatible CUDA runtimes.

## What you can do

- Discover local models and inspect versioned datasets.
- Plan prompt interventions with recorded settings, fingerprints and paired seeds.
- Run durable experiments with retries, interruption recovery and lifecycle controls.
- Compare matched results with explicit evaluation coverage and uncertainty.
- Export responses, statistics and immutable manifests; replay compatible experiments.

## [Install and run](docs/README.md#installation-and-configuration)

Start with the prerequisites, CPU/CUDA configuration and service startup instructions. Then follow the [dashboard or CLI quick start](docs/README.md#quick-start-experiment).

## [Explore the dashboard](docs/api-and-dashboard.md#research-desk-navigation-and-appearance)

Eight focused pages: Overview, Model Lab, Dataset Explorer, Experiment Studio, Live Runs, Analysis, Response Explorer, and Exports & Replay. See the [screenshot gallery](docs/dashboard-screenshots.md) for capture provenance and current-image status.

## [Understand the architecture](docs/architecture.md)

See how the API, worker, SQLite queue and inference runtime fit together. Continue with the [execution pipeline](docs/README.md#end-to-end-execution), [data model](docs/data-model.md), [worker recovery](docs/worker-lifecycle.md) and [runtime integration](docs/inference-runtime.md).

## [Understand the results](docs/statistical-methodology.md)

Read the evaluation rules, accuracy denominators, matched comparisons and uncertainty limits. [Recorded benchmarks](docs/benchmarks.md) include hardware, runtime builds, configurations and measurement limitations.

## [Use the API](docs/api-and-dashboard.md#endpoint-groups)

Browse the endpoint groups or open `/api/v1/docs` on the running local API for interactive documentation.

## [Check verification and limitations](docs/release-readiness.md)

Portable verification: **193 passed, 3 opt-in skips; 79.59% coverage** against a 70% target. See [testing commands](docs/README.md#tests-and-ci), [security](docs/security.md), [known limitations](docs/known-limitations.md) and [draft release notes](docs/release-notes-0.1.0.md).

The supported setup is a single user on Linux with trusted local models and loopback-only services. The API has no authentication. Current light-theme screenshot files remain outstanding.

## [Full developer guide](docs/README.md)

Detailed setup, technology choices, project structure, CLI examples, reproducibility and [documentation index](docs/README.md#documentation-index). The [changelog](CHANGELOG.md) and historical [Phase 1](docs/phases/phase-01.md), [Phase 2](docs/phases/phase-02.md) and [Phase 3](docs/phases/phase-03.md) reports record development progress.

## License and contributions

No project license is currently declared. Contribution and verification rules are in [AGENTS.md](AGENTS.md).
