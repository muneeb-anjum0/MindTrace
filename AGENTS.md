# MindTrace Engineering Guidelines

## 1. Engineering principles

- Prioritize correctness, security, maintainability, reproducibility and performance over implementation speed or code volume.
- Execute specification phases in order. Do not mark a phase complete until its acceptance criteria are verified.
- Maintain a modular monolith with explicit domain, application, infrastructure and presentation boundaries.
- Keep domain code independent of FastAPI, SQLAlchemy, Streamlit and llama.cpp.
- Keep HTTP handlers bounded and non-blocking with respect to inference; submit durable work to the SQLite queue and execute it through the worker.
- Keep the dashboard as an API client; do not make it access persistence or model files directly.
- Prefer simple, cohesive implementations over unnecessary abstractions.
- Reuse existing functionality instead of introducing duplicate implementations.
- Use strict typing, explicit error handling, UTC timestamps and structured application events.
- Never silently swallow errors, fabricate results or present incomplete implementations as finished.
- Preserve existing user changes.

## 2. Repository and Git workflow

- Use `main` as the sole development branch.
- Do not create feature, phase, hardening or temporary branches.
- Implement all changes directly on `main`.
- Inspect repository status and synchronize with `origin/main` before starting development.
- Use fast-forward-only pulls.
- Create atomic, logically scoped commits at meaningful implementation milestones.
- Do not combine unrelated changes into a single commit.
- Run relevant quality checks before committing.
- Ordinary pushes to `origin/main` are authorized after successful local verification.
- If an authorized ordinary push is unavailable, report the exact terminal command the user can run.
- Fix confirmed CI failures before declaring a phase complete.
- Never force-push, rewrite Git history, amend or modify existing commits, create branches, perform destructive resets or delete repository history.
- Preserve the repository owner's configured Git identity.
- Do not automatically add tool branding, generated-by trailers or co-author metadata.
- Maintain a clean working tree after completing each phase.

## 3. Commit message standards

Use Conventional Commits:

`type(scope): describe the technical change`

Supported types:

- `feat`: new functionality.
- `fix`: correctness or reliability fixes.
- `refactor`: internal restructuring without intended behavior changes.
- `perf`: measurable performance improvements.
- `test`: automated testing changes.
- `docs`: documentation changes.
- `build`: dependencies, packaging or build configuration.
- `ci`: continuous integration changes.
- `chore`: repository maintenance.

Use meaningful scopes such as:

- `runtime`
- `inference`
- `models`
- `experiments`
- `planner`
- `worker`
- `evaluation`
- `statistics`
- `persistence`
- `api`
- `dashboard`
- `reporting`
- `security`

Commit subjects must describe what changed, not merely which development phase was completed.

Avoid vague subjects such as:

- Update code.
- Implement Phase 3.
- Improve functionality.
- Fix issues.
- Complete implementation.

Prefer descriptive subjects such as:

- `fix(worker): reject stale execution attempts after lease expiration`
- `feat(evaluation): add conservative answer extraction and numeric validation`
- `feat(api): expose experiment lifecycle and result inspection endpoints`
- `perf(runtime): reduce redundant model loading between experiment tasks`
- `test(recovery): verify worker restart preserves completed inference results`

Keep subjects concise, preferably within 72 characters.

For substantial changes, include a commit body explaining:

- What changed.
- Why the change was necessary.
- Important architectural or behavioral consequences.
- Relevant verification performed.

Do not claim performance improvements or successful verification without evidence.

## 4. Architecture and persistence

- SQLite is the durable experiment store and task queue.
- Preserve foreign-key enforcement, WAL mode and transactional task claiming.
- Use Alembic as the sole schema creation and migration mechanism.
- Reject missing or outdated database migrations during normal initialization.
- Never automatically create or repair database schemas during ordinary application startup.
- Preserve existing records through additive migrations.
- Never hold database write transactions open during model inference.
- Maintain explicit state-transition rules.
- Preserve singleton worker leasing, attempt ownership, bounded retries and safe lease recovery.
- Reject stale execution attempts.
- Persist successful inference output before evaluation.
- Evaluation retries must not unnecessarily repeat successful inference.
- Document execution guarantees accurately. Do not claim exactly-once inference execution.

## 5. Local inference and resource management

- Never modify, delete, relocate or re-download existing GGUF models without authorization.
- Discover models through configurable directories.
- Verify actual model architecture, quantization and runtime compatibility.
- Verify model identity before runtime reuse or model switching.
- Report runtime identity and version only when verified.
- Use sequential model loading and bounded inference concurrency by default.
- Never silently substitute another model or change generation settings.
- Use real local inference for smoke tests.
- Never substitute mocked inference in production execution paths.
- Separate measured telemetry from estimates.
- Represent unavailable telemetry as null.
- Distinguish model-loading duration, request latency and generation throughput.
- Ensure managed runtime processes are cleaned up safely.
- Never terminate externally owned inference servers.

## 6. Experimentation and reproducibility

- Keep experiment specifications strict and versioned.
- Reject unknown fields, unsupported evaluators and invalid mutation parameters before planning.
- Persist complete dataset snapshots, model fingerprints, deterministic task identities, generation settings and root/per-task seeds before execution.
- Use common inference seeds across matched models, variants and generation conditions where a paired comparison is intended; retain model-specific task identities.
- Record mutation strategy and evaluator versions.
- Increment evaluator or mutation-engine versions whenever their behavior changes.
- Preserve exact generated prompts and actual execution order.
- Use stable cryptographic identifiers for persistent identities.
- Do not use Python's process-randomized hash function for persistent identifiers.
- Preserve immutable historical experiment inputs and manifests.
- Publish new dataset versions when experimental content changes.
- Detect modified model files and incompatible inputs during replay.
- Do not claim that identical seeds guarantee identical GPU-generated responses.

## 7. Evaluation and statistical integrity

- Keep correctness, consistency and instruction compliance separate.
- Never treat substring matching as sufficient evidence of answer correctness.
- Use conservative, task-specific answer extraction.
- Distinguish incorrect, ambiguous, unparseable and unsupported outcomes.
- Distinguish inference failures from incorrect answers.
- Verify ground truth independently of model-generated responses.
- Distinguish meaning-preserving mutations from meaning-changing interventions.
- Ensure every intervention has appropriate evaluation criteria.
- Preserve explicit baseline and variant pairing.
- Report cross-model comparisons only on matched cases, variants, repetitions, generation settings and seeds.
- Use case-cluster uncertainty estimates and case-level tests when a dataset case has repeated observations; adjust families of significance tests for multiplicity.
- Document metric definitions, denominators, exclusions and sample sizes.
- Do not treat repeated observations from the same case as independent samples.
- Use statistical tests only when their assumptions are satisfied.
- Report uncertainty and evaluation coverage.
- Never fabricate statistical significance, benchmark results or universal intelligence scores.
- Do not introduce mandatory LLM-based judges.

## 8. Security

- Bind local services to `127.0.0.1` by default.
- Treat model output, imported datasets and external inputs as untrusted.
- Never execute generated model text as code.
- Use safe configuration parsing and strict input validation.
- Enforce bounded workloads, timeouts and resource limits.
- Protect spreadsheet-oriented exports against formula injection.
- Never commit credentials, private configuration, GGUF files or generated databases.
- Avoid unnecessary privileged operations.
- Do not modify system drivers or CUDA installations without authorization.

## 9. Testing and verification

Run the relevant checks before completing any implementation milestone:

- Ruff formatting verification.
- Ruff linting.
- Strict Mypy.
- Pytest.
- Alembic migration and schema drift checks.
- Package build verification.

Additional phase-level verification must include, where applicable:

- Fresh and existing-database migration tests.
- Isolated package installation.
- Real CPU and CUDA inference.
- Worker interruption and recovery.
- Concurrent execution and stale-attempt protection.
- Manifest replay.
- End-to-end application workflows.
- Reproducible performance measurements.

Keep normal CI independent of local model paths and GPU availability.

Use deterministic fake inference providers for isolated tests. Real-model integration tests must be explicitly marked and opt-in.

Write meaningful regression tests for confirmed defects. Do not inflate test counts or coverage through trivial assertions.

## 10. Documentation

Keep documentation synchronized with implementation.

Maintain:

- README.md
- AGENTS.md
- CHANGELOG.md
- Architecture documentation.
- Database schema documentation.
- Inference runtime documentation.
- Experiment pipeline documentation.
- Evaluation and statistical methodology.
- Worker lifecycle documentation.
- Reproducibility documentation.
- Security documentation.
- Known limitations.
- Benchmark results.
- Architecture decision records.
- Individual phase completion reports.

Use valid Mermaid diagrams for relevant architecture, pipelines, state machines, database relationships, execution sequences and recovery workflows.

Diagrams must describe implemented behavior, not hypothetical functionality presented as complete.

Document actual commands, dependency versions, hardware findings, measured results and outstanding blockers.

Preserve historical verification records. Document subsequent corrections separately.

## 11. Phase completion protocol

Before declaring a phase complete:

1. Verify every acceptance criterion.
2. Review implementation correctness, security and maintainability.
3. Run all relevant automated checks.
4. Perform applicable real-world verification.
5. Update documentation and Mermaid diagrams.
6. Record actual results and remaining limitations.
7. Create descriptive, logically scoped commits.
8. Confirm the local commit is on `main`; use only an ordinary push after successful local verification.
9. Verify remote CI, repository synchronization and branch state. If pushing is unavailable, report the exact terminal command.

Report implemented functionality, architecture decisions, verification results, known limitations, blockers and commit identifiers.

Do not begin a new development phase until the user explicitly authorizes it. Do not advance to another phase until the current phase is verified and the user authorizes continuation.
