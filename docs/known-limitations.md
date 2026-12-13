# Known limitations

## Local use

MindTrace is built for one user on one machine. The API has no authentication, so keep it, the dashboard and llama.cpp on localhost. Only use trusted GGUF files and native binaries.

SQLite's worker lease allows one inference task at a time. The worker runs in the foreground; there is no service installer or process supervisor. The dashboard needs an explicit refresh to show new results, and Streamlit controls the native widgets, toolbar and canvas-based tables.

## Models and hardware

A healthy llama.cpp server may have the wrong model loaded. MindTrace checks the model path through `/props` and rejects it if the path cannot be verified.

Real-model tests need local GGUF files, a compatible runtime and enough device memory. Portable CI uses fixtures instead. Requesting GPU layers does not prove GPU use. New CPU-fallback telemetry stays null without a verified observation; older flags inferred from configuration are not reliable evidence.

## Experiments and statistics

Seeds help match tasks, but cannot guarantee identical responses across hardware, GPU kernels or runtime builds. Experiments with unknown or incompatible methodology versions cannot be resumed or replayed as equivalent to current runs.

The evaluators are conservative. Correct arithmetic workings and some paraphrased false-premise rejections can be marked ambiguous and excluded from accuracy. Read coverage and outcome counts alongside the score. The two-model integration check is a small smoke test; neither it nor a very small case sample supports a broad claim about model quality. See [statistical methodology](statistical-methodology.md).

## License

The repository has no `LICENSE` file or declared package license. Public access to the source does not include an open-source license grant.
