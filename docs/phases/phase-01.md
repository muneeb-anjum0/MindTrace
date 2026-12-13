# Phase 1 implementation report

> Historical implementation record. Commands, measurements, versions and release
> statements below describe their original checkpoints. See the current
> [README](../../README.md) and [release record](../release-readiness.md) for usage
> and supported scope.

Status: complete for the implemented Phase 1 acceptance scope.

## Implemented

- Clean Python 3.12 `src` project and locked uv environment
- GGUF discovery, metadata parsing, SHA-256 caching and SQLite registration
- llama.cpp process and existing-server adapter
- Sequential model lifecycle and loopback runtime management
- Inference request/response, telemetry and runtime configuration persistence
- Alembic persistence migrations with SQLite foreign keys and WAL mode
- CLI doctor, model discovery/list/inspect/validate, infer and runtime status
- FastAPI health, model list and discovery endpoints

## Verified versions and environment

- Python: 3.12.16
- uv: 0.13.14
- llama.cpp official CPU build: source build from `ggerganov/llama.cpp`
- llama.cpp CUDA package: v1.1.1 CUDA 12.8 amd64
- CUDA shared libraries: NVIDIA cuBLAS/cuDNN-compatible 12.x Python packages
- Fedora: 45
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB
- NVIDIA driver: 620.73.04

## Real-model smoke tests

Both a CPU server and a CUDA server completed real inference with:

- Model: `66358cb18bb6b3b1`
- Filename: `Qwen3-VL-4B-Instruct-Q4_K_M.gguf`
- Architecture: `qwen3vl`
- Prompt: `Explain gravity in one sentence.`
- Context: 2048 tokens
- Output limit: 64 tokens

The CUDA server loaded successfully and returned an answer through MindTrace.
The server was stopped after verification.

## Validation results

- Ruff format/check: passed
- Mypy strict: passed
- Pytest: 6 passed
- Alembic upgrade/current: passed
- Package build: wheel and source distribution created
- Persistence: models, requests and responses verified

## Known limitations

- The 1.2B BF16 model path contains no regular GGUF file and was not registered.
- Telemetry counts available measurements only; unavailable TTFT remains null.
- Real GPU verification used CUDA 12.8-compatible packaged binaries and CUDA 12
  shared libraries. System nvcc/CUDA toolkit headers are not installed.

## Phase 1 hardening addendum — 2026-12-11

The original Phase 1 verification record above is preserved. This addendum
records a separate focused hardening pass before Phase 2.

### Changes

- Replaced the host-path-dependent discovery test with a programmatically
  generated GGUF fixture. Real inference now lives in a separately marked
  `integration` test configured through `MINDTRACE_TEST_MODEL`.
- Existing llama.cpp servers are reused only when `GET /props` reports the
  requested canonical model path. Missing or unverifiable identity fails
  closed. MindTrace terminates only the subprocess it started.
- Fingerprint cache keys now include the canonical model path; cache validity
  includes size, mtime, ctime and inode.
- Removed schema creation from `Database`. Startup checks Alembic's schema
  revision and reports pending or outdated migrations. Run
  `mindtrace db upgrade` or `uv run alembic upgrade head` explicitly.
- Packaged Alembic assets and added an explicit migration CLI command for
  wheel installations. Bootstrap applies migrations after dependency sync.
- Managed llama.cpp output is continuously drained into a 64 KiB bounded log
  tail; startup failures include the captured diagnostic tail.
- Runtime versions are captured from `/props` build information or the
  executable's `--version` output; unavailable versions remain null.
- CUDA 12 runtime libraries are a locked optional `cuda` dependency extra;
  install them with `uv sync --locked --extra cuda`.
- Removed the model-directory machine path from defaults. It remains in
  `.env.example`; `.env` is ignored.

### Verification

- Ruff format and lint: passed.
- Strict Mypy: passed.
- Pytest: 19 passed, 1 skipped (the opt-in real-model integration case).
- CPU real-model integration: passed, using
  `MINDTRACE_TEST_GPU_LAYERS=0`.
- CUDA real-model integration: passed, using
  `MINDTRACE_TEST_GPU_LAYERS=99`.
- Both integration runs used `Qwen3VL-4B-Instruct-Q4_K_M.gguf` with a
  1024-token context and 32-token output limit on the NVIDIA RTX 5050 Laptop
  GPU (8151 MiB; driver 620.73.04).
- The CLI-to-runtime CPU and CUDA inference smoke tests also passed and
  persisted responses plus runtime build identifiers.
- CPU llama.cpp version: `1.1.1-dev (build 1, commit 64812a7)`.
- CUDA llama.cpp version: `1.1.1-dev (build 1, commit 1579b02)`.
- Optional CUDA Python libraries installed from the locked `cuda` extra:
  cuBLAS 12.9.3.13, CUDA runtime 12.9.79, NVRTC 12.9.86 and NCCL 2.32.7.
- Runtime `/props` build identifiers were persisted as `b1-64812a7` (CPU)
  and `b1-1579b02` (CUDA), rather than the previous generic label.
- Fresh-database migration and persistence commands passed; Alembic reported
  revision `1d76c3d761ff` current and `alembic check` found no schema drift.
- Built wheel and source distribution. Installed the wheel into an isolated
  Python 3.12 environment, applied migrations with `mindtrace db upgrade`,
  then verified model listing.

### Remaining limitations

- Real-model integration remains opt-in and is skipped in model-free CI by
  design. Set the documented environment variables to run it locally.
- Runtime identity verification requires the llama.cpp `/props` endpoint to
  expose an absolute `model_path`; runtimes that cannot establish this identity
  are intentionally rejected.
- Previously stored telemetry using the generic `llama.cpp` label is retained
  unchanged because its actual runtime version cannot be reconstructed.

The Phase 1 verification record above remains historical and unchanged. The
follow-on experiment engine and its separate verification record are documented
in [Phase 2](./phase-02.md).
