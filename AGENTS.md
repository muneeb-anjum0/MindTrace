# MindTrace permanent engineering constraints

- Execute the specification phases strictly in order. Do not mark a phase complete until all acceptance criteria are verified.
- Keep domain code independent of FastAPI, SQLAlchemy, Streamlit and llama.cpp.
- Use strict public typing, explicit errors, UTC timestamps and structured application events.
- SQLite is the durable queue and experiment store. Preserve foreign keys, WAL mode and transactional task claiming.
- Use Alembic as the only schema creation and migration mechanism. Persistence initialization must reject missing or outdated migrations.
- Bind loopback services to `127.0.0.1` by default.
- Treat model output and imported data as untrusted. Never execute generated text.
- Never modify, delete or re-download existing GGUF models.
- Use real local inference for smoke tests. Do not silently replace it with mocks in production paths.
- Deterministic experiment planning and mutation logic must record seeds and versions.
- Separate measured telemetry from estimates and use `null` for unavailable values.
- Sequential model loading and bounded inference concurrency are required defaults.
- Preserve existing user changes. No force resets, destructive branch operations or publishing.
- Do not add AI-tool branding, authorship markers, co-author trailers or generated-by attribution to repository content or Git commits; use the repository owner's configured Git identity.
- Run Ruff, Mypy and Pytest before completing a phase.
- Keep CI tests portable; tests requiring local models or inference runtimes must be marked integration tests and gated by explicit configuration.
- Document actual commands, versions, hardware findings and blockers.

## Phase 2 experiment engine

- Keep experiment specifications strict and versioned; reject unknown fields,
  unsupported evaluators and invalid mutation parameters before planning.
- Persist complete dataset snapshots, model fingerprints, deterministic task
  identities, root/per-task seeds and generation settings before execution.
- Use Alembic for every schema change. Never create or repair schema from normal
  database initialization.
- Preserve transactional SQLite task claiming, singleton worker leasing,
  sequential model loading, bounded retries and safe lease recovery.
- Persist inference output before evaluation so an evaluation retry never
  repeats successful inference. Treat imported JSONL and generated responses
  as untrusted data.
- Keep unavailable telemetry null and distinguish measured durations from
  estimates. Runtime identity/version information must be reported only when
  verified by supported runtime sources.
- Keep test suites independent of local model paths. Use fake providers for
  isolated unit tests and run real CPU/CUDA inference only as explicit local
  integration checks.
- Before marking Phase 2 complete, run and record Ruff, strict Mypy, Pytest,
  fresh-database migration and drift checks, package builds, and real local
  inference where available. See `docs/phases/phase-02.md` for the workflow.

