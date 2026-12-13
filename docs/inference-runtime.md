# Inference runtime

MindTrace uses llama.cpp's HTTP server. Existing servers are reused only when
`GET /props` reports the exact requested model path. Missing, relative or
mismatched paths fail closed. An external server is never terminated by
MindTrace.

Managed servers are started with loopback binding. Runtime output is drained
asynchronously into a bounded 64 KiB tail and attached to startup errors.
Managed processes receive graceful termination first, followed by a bounded
wait and forced termination only as a last resort.

```mermaid
sequenceDiagram
  participant App as MindTrace
  participant Runtime as llama.cpp server
  App->>Runtime: GET /health
  Runtime-->>App: ready
  App->>Runtime: GET /props
  Runtime-->>App: model_path, build_info
  alt requested path matches
    App->>Runtime: inference request
    Runtime-->>App: response and telemetry
  else identity missing or different
    App-->>App: fail closed and leave external server running
  end
```

Phase 1 supports chat-completion and completion endpoints, generation limits,
sequential model lifecycle, timeouts and bounded readiness checks. Runtime
version is recorded from `/props` build information, or from the executable's
`--version` output when the adapter owns a live server process. It remains
null if neither source is verified; an external server is never attributed the
version of an unrelated local executable.

Runtime verification findings are recorded in `docs/phases/phase-01.md`. CUDA 12.8
prebuilt binaries are acceptable for NVIDIA Blackwell-class GPUs only when the
CUDA 12 shared libraries and driver are compatible.

Run the opt-in real-model integration check with a local GGUF and runtime:

```bash
MINDTRACE_TEST_MODEL=/path/to/model.gguf \
MINDTRACE_LLAMA_SERVER_BINARY=/path/to/llama-server \
MINDTRACE_TEST_GPU_LAYERS=0 \
uv run pytest -m integration tests/integration/test_local_model.py
```

Set `MINDTRACE_TEST_GPU_LAYERS` to a positive layer count (or `-1`) for GPU
verification; provide the runtime's required shared libraries through
`LD_LIBRARY_PATH` when needed. Install the project CUDA libraries with
`uv sync --locked --extra cuda` when they are not already provided by the system.
