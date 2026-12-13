# MindTrace 0.1.0: draft release notes

Version 0.1.0 runs local experiments with GGUF models through llama.cpp. It includes a CLI, FastAPI service and eight-page Streamlit dashboard. Experiments save their dataset, prompts, model fingerprints and generation settings before a sequential worker runs them. Results include task-specific evaluations, case-level statistics and JSON, CSV or Markdown exports. Terminal runs have a saved manifest and can be replayed after compatibility checks.

The application is unauthenticated and must remain on loopback. The local native runtime's binary provenance and CUDA RPC build configuration have not been fully established; untrusted models and RPC use are outside the supported workflow. Historical experiments with unknown or incompatible methodology cannot be resumed or replayed as equivalent. A successful request does not itself establish GPU offload. See [security](security.md), [known limitations](known-limitations.md) and [statistical methodology](statistical-methodology.md).

These are draft notes. No release, tag or package has been published. See [release readiness](release-readiness.md) for the checks and remaining work.

## Current dashboard

The light-themed dashboard has eight pages: Overview, Model Lab, Dataset
Explorer, Experiment Studio, Live Runs, Analysis, Response Explorer, and
Exports & Replay. Analysis uses recorded statistics in light Plotly charts,
and Response Explorer shows full prompts and responses. The dashboard remains
an API client. Submission and replay retain idempotency protection; the
redesign does not change evaluation rules or historical experiments.

## Verification and documentation status

The dashboard implementation milestone `d01fe19` passed 193 portable tests with
three opt-in skips and 79.59% reported coverage against a 70% target. Ruff,
strict Mypy, builds, isolated theme packaging and
[remote CI](https://github.com/muneeb-anjum0/MindTrace/actions/runs/49096879724)
passed. A real-browser check inspected all eight pages with synthetic local
fixtures. Those fixture responses are not model benchmark results.

The README and detailed guides describe the current interface. Saving fresh
light-theme screenshots into the repository is still outstanding, and the
repository currently has no declared license. These notes do not change the publication status.
