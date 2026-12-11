# Inference runtime

MindTrace uses llama.cpp's HTTP server. Existing servers are reused. Managed servers are started with loopback binding and stopped by the application.

Phase 1 supports chat-completion and completion endpoints, generation limits, sequential model lifecycle, timeouts and bounded readiness checks.

Runtime verification findings are recorded in `docs/phases/phase-01.md`. CUDA 12.8
prebuilt binaries are acceptable for NVIDIA Blackwell-class GPUs only when the
CUDA 12 shared libraries and driver are compatible.
