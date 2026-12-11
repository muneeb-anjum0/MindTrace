# Changelog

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
