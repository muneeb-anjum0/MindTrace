# Known limitations

- MindTrace is a single-user local application. The API has no authentication;
  keep API and dashboard bound to loopback unless a separate security boundary
  is configured.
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
