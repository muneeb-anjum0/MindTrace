# Security

Application and runtime services bind to `127.0.0.1` by default. Prompt text and model output are treated as untrusted data and are not executed.

Before inference, MindTrace verifies the loaded model path through llama.cpp's
`/props` endpoint. A missing or mismatched identity is rejected. External
runtime processes are never terminated; only a server subprocess started by
MindTrace is shut down by the adapter. Startup output is retained only in a
bounded in-memory log tail.

Machine-specific paths belong in the ignored `.env` file. The committed
`.env.example` is illustrative configuration, not an application default.
