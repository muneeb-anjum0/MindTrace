# MindTrace 0.1.0 — draft release notes

MindTrace is a local, single-user platform for reproducible model-behavior experiments with trusted GGUF files and a separately installed llama.cpp runtime. Version 0.1.0 provides versioned datasets, controlled task planning, a durable sequential worker, task-specific evaluation, case-cluster statistics, immutable manifests, replay, CLI, local API, dashboard and JSON/CSV/Markdown exports.

The application is unauthenticated and must remain on loopback. The local native runtime's binary provenance and CUDA RPC build configuration have not been fully established; untrusted models and RPC use are outside the supported workflow. Historical experiments with unknown or incompatible methodology cannot be resumed or replayed as equivalent. A successful request does not itself establish GPU offload. See [security](security.md), [known limitations](known-limitations.md) and [statistical methodology](statistical-methodology.md).

Validation and the current publication decision are recorded in [release readiness](release-readiness.md). These notes are prepared for review; no release, tag or package publication is implied.
