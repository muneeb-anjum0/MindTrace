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

