# MindTrace

MindTrace runs local language-model experiments. Give it a dataset, choose GGUF models and prompt variations, then compare the answers. It saves the prompts, settings and results so you can check what happened or run the experiment again.

It uses Python, FastAPI, Streamlit, SQLite and llama.cpp. Inference runs on CPU or a compatible CUDA setup.

## [Getting started](docs/README.md#installation-and-configuration)

Install the dependencies, configure your model directory and llama.cpp server, and start the app. The guide includes a [first experiment](docs/README.md#quick-start-experiment) using either the dashboard or CLI.

## [Dashboard](docs/api-and-dashboard.md#research-desk-navigation-and-appearance)

Discover models, browse datasets, build experiments and inspect responses across eight pages. The [gallery](docs/dashboard-screenshots.md) still shows the older dashboard; screenshots of the light theme have not been added yet.

## [How it works](docs/architecture.md)

The API saves the experiment plan in SQLite. A separate worker runs one task at a time, saves the model's response, then evaluates it. Saved responses can be reused if evaluation needs to be retried.

Read about the [execution pipeline](docs/README.md#end-to-end-execution), [database](docs/data-model.md), [worker recovery](docs/worker-lifecycle.md) or [llama.cpp adapter](docs/inference-runtime.md).

## [Results and evaluation](docs/statistical-methodology.md)

A completed task can still have a wrong or ambiguous answer. The methodology guide explains what counts toward accuracy, how comparisons are matched and where the statistics fall short. [Benchmarks](docs/benchmarks.md) record the CPU and CUDA measurements and the machine used.

## [Developer guide](docs/README.md)

Setup, CLI examples, project structure and tests. For HTTP endpoints, see the [API guide](docs/api-and-dashboard.md#endpoint-groups) or `/api/v1/docs` on the running API.

The portable suite passes 193 tests, with 3 optional model tests skipped and 79.59% coverage. [Release checks](docs/release-readiness.md), [security notes](docs/security.md), [known limitations](docs/known-limitations.md) and the [changelog](CHANGELOG.md) have the details.

## Project status

MindTrace is intended for one user on Linux, with trusted local models. Keep the services on localhost: the API has no login or authentication.

There is no declared project license yet. The repository's development rules are in [AGENTS.md](AGENTS.md).
