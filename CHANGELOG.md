# Changelog

## Unreleased

- Refresh the README and dashboard screenshot for the React interface.
- Simplify model scores and run timelines, and update live progress styling.
- Document adaptive inference concurrency and update repository topics.

## 0.1.0 — release preparation (unpublished)

- Prepare release documentation and integrate seven existing dashboard captures.
- Add regression checks for arithmetic ambiguity, false-premise ambiguity and replay idempotency; evaluation rules and historical results are unchanged.

- Allow cancellation from the paused dashboard state.
- Link direct-inference runtime configuration to its request without claiming unverified device use.
- Clean temporary API exports after unexpected failures and distinguish missing experiments from internal statistics errors.
- Require case-specific curated text for paraphrase interventions and version mutation methodology 1.2.0.
- Mark conflicting explicit answers ambiguous and version evaluator methodology 1.2.0.
- Clear prior task-level errors after successful retries while retaining attempt history.
- Bound task planning before materializing the task product and avoid repeated dataset fingerprinting.
- Verify model and dataset content against planned fingerprints before execution.
- Serialize lifecycle state transitions with task claims and reject duplicate generation settings.

- Record planned and observed methodology versions; reject incompatible recovery and replay, and mark legacy provenance unknown.
- Correct ambiguous evidence-grounded results that retained a numeric score.
- Leave unverified CPU fallback telemetry unknown instead of inferring it from requested GPU layers.
- Added a loopback launcher, dashboard replay controls and local benchmark documentation.
- Made dataset and prompt-variant registration safe under concurrent idempotent submissions.
- Reused the persisted plan and model fingerprints for same-key retries after local model files change.
- Reject expired worker leases during heartbeat and task completion; use unique worker-instance identities and verify recovery after interruption.
- Restrict API Host headers and write Origins to loopback to mitigate DNS rebinding.
- Add dashboard replay controls and preserve API errors instead of showing failed collection loads as empty data.
- Return 404 for manifests requested for unknown experiments and cover result/export failure cleanup.
- Correct numeric tolerance evaluation when a decimal answer contains the expected integer as a substring; increment evaluator version to 1.1.0.

## Unreleased — application API and dashboard

- Added a versioned FastAPI application for system status, model and dataset
  discovery, experiment planning/submission, lifecycle controls, results,
  statistics, manifests, replay and bounded exports.
- Persist API idempotency keys and request fingerprints through an Alembic
  migration so retried submissions return the existing experiment.
- Added a Streamlit dashboard for dataset import, experiment planning, lifecycle
  monitoring, replay, result inspection and exports.
- Added a continuous `mindtrace worker start` command that polls the durable
  task queue while preserving singleton worker leasing and sequential inference.
- Added API request-size, same-origin-write and request-ID middleware and
  standardized structured error responses.

## Unreleased — Phase 2 experiment engine

- Added versioned datasets, strict experiment specifications and deterministic
  mutation/task planning
- Added Alembic-backed experiment, evaluation and durable queue persistence
- Added sequential worker execution, retries, lease recovery and lifecycle
  controls
- Added evaluation statistics, immutable manifests and safe JSON/CSV exports
- Added CLI workflows and documented the local smoke-test configuration
- Hardened answer extraction, numeric/JSON validation and evidence grounding
- Added case-cluster uncertainty estimates, case-level paired tests and matched
  cross-model comparisons with multiplicity adjustment
- Persisted common paired seeds, exact prompt schedules and per-request runtime
  configuration snapshots

## Phase 1 hardening

- Made unit tests independent of machine-local model files and added a marked real-model integration test
- Verified existing llama.cpp model identity through `/props` before runtime reuse
- Added path-specific fingerprint caches with file-change invalidation
- Made Alembic the authoritative schema mechanism and reject pending migrations
- Captured bounded runtime startup logs and persisted detected runtime versions
- Removed machine-specific model paths from application defaults

## 0.1.0 - Phase 1

- Initial project foundation
- GGUF discovery and model registration
- llama.cpp HTTP runtime adapter
- SQLite persistence and migrations
- CLI and FastAPI foundations
- Real CPU and CUDA inference smoke verification

## Unreleased — dashboard visual acceptance

- Configure the native light theme for repository and installed dashboard launches.
- Replace the failed dashboard draft with eight focused research workspaces, editorial composition, light scientific charts and full response panels.
- Remove repeated global model and dataset sections from task pages, and preserve backend planning, idempotency and lifecycle behavior.
- Cover workspace rendering and theme configuration with dashboard regression tests.

## Unreleased: documentation polish

- Expand the README with setup, architecture choices, all eight workspaces, the experiment pipeline, API routes, methodology, benchmarks and a documentation index.
- Add lifecycle, recovery, analysis, replay and verification diagrams to the relevant guides.
- Mark old dashboard captures and phase reports as historical, remove old dark captures from the README's main presentation, and record the blocked export of current light-theme screenshots.
- Clarify that the repository currently has no declared license or separate contribution policy.

## Unreleased: license

- Add the GNU GPL v3.0 license (GPL-3.0-only) and package license metadata.
- Stop tracking the local agent instructions and remove their documentation links.
