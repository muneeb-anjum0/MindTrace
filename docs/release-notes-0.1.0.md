# MindTrace 0.1.0: draft release notes

Version 0.1.0 runs local experiments with GGUF models through llama.cpp. It includes a CLI, FastAPI service and React dashboard. Experiments save their dataset, prompts, model fingerprints and generation settings before the resource-limited worker runs them. Results include task-specific evaluations, case-level statistics and JSON, CSV or Markdown exports. Terminal runs have a saved manifest and can be replayed after compatibility checks.

The application is unauthenticated and must remain on loopback. The local native runtime's binary provenance and CUDA RPC build configuration have not been fully established; untrusted models and RPC use are outside the supported workflow. Historical experiments with unknown or incompatible methodology cannot be resumed or replayed as equivalent. A successful request does not itself establish GPU offload. See [security](security.md), [known limitations](known-limitations.md) and [statistical methodology](statistical-methodology.md).

These are draft notes. No release, tag or package has been published. See [release readiness](release-readiness.md) for the checks and remaining work.

## Current dashboard

The pixel-themed React dashboard provides a guided New test workflow and Results for saved runs, answers, model scores and timeline events. The dashboard calls the API and preserves submission and replay idempotency.

## Historical verification and documentation status

The dashboard implementation milestone `d01fe19` passed 193 portable tests with
three opt-in skips and 79.59% reported coverage against a 70% target. Ruff,
strict Mypy, builds, isolated theme packaging and
[remote CI](https://github.com/muneeb-anjum0/MindTrace/actions/runs/49096879724)
passed. A real-browser check inspected all eight pages with synthetic local
fixtures. Those fixture responses are not model benchmark results.

The README and detailed guides describe the current interface. Light-theme
screenshots still need to be added to the repository. MindTrace is licensed
under [GNU GPL v3.0](../LICENSE) (GPL-3.0-only). The publication status is unchanged.
