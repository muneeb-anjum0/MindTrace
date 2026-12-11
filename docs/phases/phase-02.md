# Phase 2 — Reproducible experiment engine

Phase 2 builds a deterministic experiment workflow on the Phase 1 local
inference foundation. The database, model files and inference runtime remain
local; generated model text is treated as data and is never executed.

## Capabilities

- Strict, versioned JSON/YAML experiment specifications and versioned JSONL
  datasets. `core@1.0.0` includes 48 manually authored cases in six categories.
- Deterministic task IDs, prompt mutations, generation fingerprints and
  per-inference seeds derived from the recorded root seed.
- Preflight validation of registered model fingerprints, requested cases,
  evaluator support, task counts, measured runtime estimates and time budgets.
- Alembic-backed persistence of dataset snapshots, plans, attempts, responses,
  evaluations, lifecycle events, worker leases and manifests.
- Transactional task claiming, one inference worker by default, bounded retries,
  lease recovery, pause/resume/cancel and evaluation retries that reuse a saved
  inference response.
- Exact-match, accepted-answer, numeric, JSON-schema, instruction,
  false-premise and evidence-grounded evaluators.
- Per-model/category/strategy statistics, Wilson intervals, paired comparisons
  and exact McNemar tests.
- Immutable run manifests and atomic JSON/CSV exports. CSV text cells are
  escaped against spreadsheet formula interpretation.

## Local workflow

Apply the current Alembic migrations and discover local GGUFs:

```bash
uv run mindtrace db upgrade
uv run mindtrace models discover
uv run mindtrace models list
```

Edit [`../../configs/examples/phase2-smoke.yaml`](../../configs/examples/phase2-smoke.yaml)
to replace `replace-with-registered-model-id` with the selected model ID.
The bundled `core@1.0.0` dataset needs no import step. Validate and plan before
creating the experiment:

```bash
uv run mindtrace datasets inspect core 1.0.0
uv run mindtrace experiment plan configs/examples/phase2-smoke.yaml
uv run mindtrace experiment create configs/examples/phase2-smoke.yaml
uv run mindtrace experiment list
```

Run the created experiment by its returned ID, then inspect its result:

```bash
uv run mindtrace experiment run <EXPERIMENT_ID>
uv run mindtrace experiment status <EXPERIMENT_ID>
uv run mindtrace experiment stats <EXPERIMENT_ID>
uv run mindtrace experiment manifest <EXPERIMENT_ID>
uv run mindtrace experiment export <EXPERIMENT_ID> results.json --format json
```

The sample is intentionally one case and one model for a small local smoke run.
Model IDs must already exist in MindTrace's model registry and their on-disk
fingerprints must still match. Use `--json` on planning, status, statistics and
listing commands for machine-readable output. `pause`, `resume` and `cancel`
change the persisted experiment lifecycle; they do not terminate external
llama.cpp processes.

Imported JSONL datasets can be checked and registered under explicit IDs and
versions:

```bash
uv run mindtrace datasets validate path/to/cases.jsonl --id my-dataset --version 1.0.0
uv run mindtrace datasets import path/to/cases.jsonl --id my-dataset --version 1.0.0
```

## Reproducibility and measurements

The persisted plan snapshots the dataset, specification and full model
fingerprints. Every task records its selected variant, generation settings,
repetition and derived seed. Runtime versions are captured from inference
telemetry when reported by the runtime. Missing runtime or hardware information
is represented as `null`; estimates are labeled separately from measured
inference and wall-clock durations.

Each terminal experiment can have one immutable manifest, fingerprinted over
its content and including the Alembic revision, software/platform information,
dataset snapshot, model identity, task seed schedule, outcomes, runtime
configuration and available hardware diagnostics. JSON and CSV result exports
are written atomically and refuse to overwrite existing files unless
`--overwrite` is passed.

## Verification record

Verified with Python 3.12.16 and uv 0.13.14. The local runtime binary reported
`version: 1.1.1-dev (build 1, commit 64812a7)`; persisted `/props` build identity
was `b1-64812a7`.

- `uv run ruff check .`: passed.
- `uv run ruff format --check .`: passed.
- `uv run mypy`: passed (strict mode, 23 source files).
- `uv run pytest -q`: 46 passed, 2 skipped. The skips are the two opt-in
  real-model integration tests when `MINDTRACE_TEST_MODEL` is unset.
- Fresh temporary SQLite database: Alembic upgrade to
  `8a32e9d4c671 (head)`, `alembic check` reported no new operations, current
  head and `Database` migration validation passed.
- `uv build --out-dir <temporary-directory>`: wheel and source distribution
  built; both contain the seed dataset and Phase 2 migration.
- Runtime and experiment-engine integration tests with the existing
  `Qwen3VL-4B-Instruct-Q4_K_M.gguf`:
  - CPU: `MINDTRACE_TEST_GPU_LAYERS=0`, one test passed; persisted runtime
    identity `b1-64812a7`, `cpu_fallback=true`.
  - CUDA: `MINDTRACE_TEST_GPU_LAYERS=99`, one test passed; persisted runtime
    identity `b1-64812a7`, `cpu_fallback=false`.
- Hardware: NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB; driver 620.73.04.

The only test-suite warning observed was Python 3.12's upstream sqlite3
deprecated default datetime adapter warning from SQLAlchemy; it did not fail
tests. The real-inference checks used the existing local model and did not
modify, move, or re-download it. GitHub CI has not yet been run for this
unpublished branch.
