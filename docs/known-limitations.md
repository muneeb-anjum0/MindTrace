# Known limitations

- MindTrace is a single-user local application. The API has no authentication;
  keep API, dashboard and runtime bound to loopback. Network exposure and
  untrusted GGUF files are outside the supported workflow.
- The default SQLite worker lease serializes inference. Parallel inference
  workers are not supported by the current resource-management design.
- The worker is a foreground process. Process supervision, automatic service
  installation and remote deployment orchestration are not included.
- Runtime readiness and model identity are distinct: a healthy llama.cpp
  endpoint does not imply that it has the desired model loaded. Model validation
  uses the identity endpoint and fails closed when it cannot verify that model.
- Local model availability varies by machine. Portable CI uses generated
  fixtures; real CPU/GPU model checks are opt-in and depend on installed GGUFs,
  runtime binaries, drivers and device memory.
- Seeds establish controlled task pairing, but do not guarantee bit-identical
  generation across runtime versions, hardware or GPU kernels.
- The real two-model comparison is a small integration smoke test, not a
  benchmark or a claim about general model quality. Statistical results should
  be interpreted using the documented case-level methods and sample sizes.

- Requested GPU layers do not establish actual device offload. New CPU fallback
  telemetry is null until a verified observation is available; older stored
  fallback flags were inferred from configuration and are not reliable evidence.
- Historical methodology versions may be unknown; those experiments cannot be
  resumed or replayed as equivalent under the current methodology.

- The dashboard uses explicit refresh rather than continuous automatic polling.
  Streamlit still supplies widget spacing, toolbar menus and canvas-based tables.
- Conservative evaluators can exclude correct arithmetic workings or paraphrased
  false-premise rejections as ambiguous. Coverage and exclusions must accompany
  accuracy; very small case samples do not support broad model-quality claims.
- There is currently no repository LICENSE file or declared package license.
  Do not infer an open-source license grant from the public source repository.
